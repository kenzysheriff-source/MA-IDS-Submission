"""
Fit-on-train-only preprocessing (Section 8/18): missing-value imputation,
categorical encoding and numerical scaling are all fit exclusively on the
training split and then applied unchanged to validation/test, so no
distributional information from val/test ever influences how a value gets
transformed for training.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder, OrdinalEncoder, StandardScaler

from ma_ids.config.settings import Settings
from ma_ids.core.logging_setup import get_logger

log = get_logger("datasets.preprocessing")


@dataclass
class FittedPreprocessor:
    transformer: ColumnTransformer
    output_feature_names: list[str]

    def transform(self, df: pd.DataFrame):
        """Apply the fitted transform.

        Returns a dense ``np.ndarray`` for small/low-cardinality data, or a
        scipy sparse matrix for large/high-cardinality data — whichever
        `sklearn.compose.ColumnTransformer` decides based on its
        `sparse_threshold` (see `_categorical_encoder` decision log below).
        Either way the result is downcast to float32: at UNSW-NB15 real
        scale (~1.44M train rows) float64 output alone is ~2.5GB per split;
        float32 halves that with no meaningful precision loss for
        normalized/scaled IDS features.
        """
        result = self.transformer.transform(df)
        return result.astype(np.float32)


def _numerical_scaler(strategy: str):
    if strategy == "standard":
        return StandardScaler()
    if strategy == "minmax":
        return MinMaxScaler()
    if strategy == "none":
        return "passthrough"
    raise ValueError(f"Unknown preprocessing.numerical_scaling strategy: {strategy!r}")


def _categorical_encoder(strategy: str, max_cardinality: int, df: pd.DataFrame, cat_cols: list[str]):
    if strategy == "onehot":
        # Guard against pathological high-cardinality columns silently
        # exploding the feature space (Section 5: don't fabricate/force
        # features — flag instead).
        high_card = [c for c in cat_cols if df[c].nunique(dropna=True) > max_cardinality]
        if high_card:
            log.error(
                "high_cardinality_categorical_column",
                event="preprocessing_compatibility_issue",
                data={"columns": high_card, "max_allowed": max_cardinality},
            )
            raise ValueError(
                f"Categorical column(s) {high_card} exceed "
                f"preprocessing.max_onehot_cardinality={max_cardinality}. "
                f"Raise the config limit deliberately or switch "
                f"preprocessing.categorical_encoding to 'ordinal' — do not "
                f"silently truncate categories."
            )
        # sparse_output=True (Section 5 / OOM fix, see decision log below):
        # `ColumnTransformer` automatically hstacks the numeric (dense) and
        # categorical (sparse) blocks into a sparse matrix whenever the
        # *combined* density falls below its default sparse_threshold=0.3 —
        # exactly the case for a one-hot block where each row has exactly
        # one nonzero per categorical column (e.g. UNSW-NB15: ~3 nonzeros
        # out of ~164 one-hot columns per row). For small/low-cardinality
        # mock/test data, the same automatic rule returns a plain dense
        # array, so this does not change behavior for the existing test
        # suite — only for genuinely sparse, large real data where it
        # avoids materializing a dense float64 array that does not fit in
        # memory (empirically: 1.44M-row UNSW-NB15 training split with a
        # dense one-hot block caused an OOM kill, exit 137).
        return OneHotEncoder(handle_unknown="ignore", sparse_output=True)
    if strategy == "ordinal":
        return OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
    raise ValueError(f"Unknown preprocessing.categorical_encoding strategy: {strategy!r}")


def fit_preprocessor(
    train_df: pd.DataFrame,
    numerical_columns: list[str],
    categorical_columns: list[str],
    settings: Settings,
) -> FittedPreprocessor:
    cfg = settings.preprocessing

    numeric_pipeline = Pipeline(steps=[
        ("impute", SimpleImputer(strategy=cfg.missing_value_strategy
                                  if cfg.missing_value_strategy != "drop" else "median")),
        ("scale", _numerical_scaler(cfg.numerical_scaling)),
    ])

    cat_encoder = _categorical_encoder(cfg.categorical_encoding, cfg.max_onehot_cardinality,
                                        train_df, categorical_columns)
    categorical_pipeline = Pipeline(steps=[
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("encode", cat_encoder),
    ])

    transformer = ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, numerical_columns),
            ("cat", categorical_pipeline, categorical_columns),
        ],
        remainder="drop",
    )
    transformer.fit(train_df)

    feature_names: list[str] = list(numerical_columns)
    if categorical_columns:
        encoder = transformer.named_transformers_["cat"].named_steps["encode"]
        if isinstance(encoder, OneHotEncoder):
            feature_names += list(encoder.get_feature_names_out(categorical_columns))
        else:
            feature_names += list(categorical_columns)

    log.info(
        "preprocessor_fit",
        event="preprocessor_fit",
        data={
            "numerical_columns": len(numerical_columns),
            "categorical_columns": len(categorical_columns),
            "output_features": len(feature_names),
            "scaling": cfg.numerical_scaling,
            "encoding": cfg.categorical_encoding,
        },
    )
    return FittedPreprocessor(transformer=transformer, output_feature_names=feature_names)
