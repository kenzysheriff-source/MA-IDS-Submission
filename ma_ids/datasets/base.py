"""
DatasetAdapter — the abstract base for the three formal benchmark dataset
adapters (NSL-KDD, CICIDS-2018, UNSW-NB15).

Pipeline implemented here (Section 8 / Section 18):

    Raw Dataset
        -> validation
        -> cleaning (duplicate handling, missing values)
        -> train / validation / test split          <-- moved earlier, see note
        -> encoding + scaling (fit on TRAIN only)
        -> feature harmonisation
        -> label mapping
        -> non-IID partition (of the TRAIN split only)

Decision log
------------
Decision: fit preprocessing (imputation statistics, categorical encoders,
          numerical scalers) on the TRAIN split only, and split the data
          BEFORE fitting those transforms, even though the master prompt's
          diagram lists "Encoding -> Scaling -> ... -> Train/Val/Test" in
          that literal order.
Reason:   Fitting a scaler/encoder on the full dataset and then splitting
          leaks test-set statistics into the training-time transform
          (train/test leakage — explicitly prohibited in Section 8/18).
Methodology section: Part F / Section 18 ("Prevent train/test leakage,
          fitting preprocessing on test data").
Affected component: DatasetAdapter.build()
Alternatives considered: Fit on the full dataset (rejected: leakage).
          Fit separately per split (rejected: validation/test would be
          transformed with different statistics than training, which is
          not how the trained models would see data downstream).
Impact:   The documented pipeline diagram's ordering is a description of
          which *steps* occur, not a strict sequencing constraint; the
          leakage-prevention requirement in the same document takes
          precedence, so this stage implements the safe ordering.

This is exactly the kind of methodology tension Section 26/64 asks to be
surfaced rather than silently resolved — flagged here in the code and
should be called out to the user in the Stage 2 write-up.

Decision: replace +/-inf with NaN (so it flows through the same
          missing-value imputer as any other gap) as part of `clean()`,
          BEFORE the train/val/test split.
Reason:   Real CICIDS-2018/UNSW-NB15 exports are documented to contain
          literal Infinity/-Infinity artifacts (e.g. a flow-rate column
          divided by a zero flow duration). Left alone, these silently
          poison StandardScaler/MinMaxScaler (inf * finite = inf/NaN)
          with no clear error.
Methodology section: Part S (errors must be explicit, not silently
          continued past) and Section 18 (missing-value handling is part
          of the documented cleaning stage).
Affected component: DatasetAdapter.clean() / _replace_infinite_with_nan();
          CICIDS2018Adapter.load_raw() / _coerce_numeric_like_columns()
          (handles the case where inf arrives as the literal string
          "Infinity" and pandas has inferred the whole column as `object`).
Alternatives considered: Drop rows containing inf (rejected: silently
          discards data and shifts the label distribution without
          recording it). Raise on any inf found (rejected: a known,
          benign artifact of the CICFlowMeter export process, not a sign
          of a corrupted file — being loud about it via a log line meets
          Part S without treating routine dataset noise as fatal).
Impact:   None on leakage: this replacement is a deterministic per-value
          operation that reads no dataset-wide statistic, so doing it
          before the split does not violate the fit-on-train-only rule
          above.
"""
from __future__ import annotations

import gc
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Optional

import numpy as np
import pandas as pd
from pydantic import BaseModel
from sklearn.model_selection import train_test_split

from ma_ids.config.settings import Settings
from ma_ids.core.logging_setup import get_logger
from ma_ids.datasets.partitioning import partition_indices
from ma_ids.datasets.preprocessing import FittedPreprocessor, fit_preprocessor

log = get_logger("datasets.base")


def _replace_infinite_with_nan(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    """Replace +/-inf with NaN in numeric columns so the missing-value
    imputer (fit on train only, see preprocessing.py) handles them like any
    other missing value, instead of a scaler blowing up on inf/-inf.

    This is a deterministic, elementwise, per-row transform — it does not
    compute or depend on any dataset-wide statistic (mean, min/max, etc.),
    so it is safe to run on the full cleaned dataset *before* the
    train/val/test split without reintroducing the leakage this module's
    decision log otherwise guards against.

    Real CICIDS-2018 exports are documented to contain literal "Infinity"/
    "-Infinity" strings and NaN in flow-rate columns (e.g. Flow Byts/s when
    Flow Duration is 0); UNSW-NB15 exports have occasionally shipped
    similar artifacts. Silently leaving inf in the data would make
    StandardScaler/MinMaxScaler produce NaN or garbage-scaled columns
    downstream without any clear error — this makes the handling explicit
    and logged instead (Part S — Safe Failure requires errors be explicit,
    not that every anomaly raises; a per-value data-quality artifact like
    this is handled and reported, not fatal).
    """
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    inf_counts: dict[str, int] = {}
    if len(numeric_cols) == 0:
        return df, inf_counts

    df = df.copy()
    numeric_values = df[numeric_cols].astype("float64").to_numpy()
    is_inf = np.isinf(numeric_values)
    if is_inf.any():
        counts = is_inf.sum(axis=0)
        for col, count in zip(numeric_cols, counts):
            if count > 0:
                inf_counts[col] = int(count)
        df[numeric_cols] = df[numeric_cols].replace([np.inf, -np.inf], np.nan)
    return df, inf_counts


class DatasetSchema(BaseModel):
    """Declares what a dataset adapter actually found, for the Section 5
    compatibility matrix (agent required features vs. dataset available
    fields)."""
    dataset_name: str
    numerical_columns: list[str]
    categorical_columns: list[str]
    label_column: str
    n_rows_raw: int
    n_rows_after_cleaning: int


@dataclass
class DatasetBundle:
    """Everything downstream training code needs, with leakage-safety
    baked into how it was produced."""
    dataset_name: str
    feature_names: list[str]
    # np.ndarray for small/low-cardinality data, or a scipy sparse matrix
    # for large/high-cardinality data (see FittedPreprocessor.transform's
    # docstring in preprocessing.py — this is an OOM-avoidance decision,
    # not an API that callers can assume is always dense).
    X_train: Any
    y_train: np.ndarray
    X_val: Any
    y_val: np.ndarray
    X_test: Any
    y_test: np.ndarray
    client_partitions: dict[int, np.ndarray]  # client_id -> row indices into X_train/y_train
    schema: DatasetSchema
    preprocessor: FittedPreprocessor
    label_names: dict[int, str] = field(default_factory=dict)
    multiclass_labels_train: Optional[np.ndarray] = None
    multiclass_labels_val: Optional[np.ndarray] = None
    multiclass_labels_test: Optional[np.ndarray] = None


class DatasetAdapter(ABC):
    """Base class every benchmark dataset adapter must implement."""

    dataset_name: str

    def __init__(self, settings: Settings):
        self.settings = settings

    # ---- Required per-dataset behaviour -----------------------------
    @abstractmethod
    def load_raw(self) -> pd.DataFrame:
        """Read the configured raw file(s) into a single DataFrame.

        Must raise a clear, explicit exception (Part S — Safe Failure) if
        the configured path is empty or the file cannot be read. Never
        silently fall back to a bundled sample as if it were the real
        benchmark dataset.
        """

    @abstractmethod
    def label_column(self) -> str:
        ...

    @abstractmethod
    def map_binary_label(self, raw_labels: pd.Series) -> pd.Series:
        """Map the dataset's native label representation to {0: benign/normal, 1: attack}."""

    @abstractmethod
    def categorical_columns(self, df: pd.DataFrame) -> list[str]:
        ...

    @abstractmethod
    def numerical_columns(self, df: pd.DataFrame) -> list[str]:
        ...

    def multiclass_label_column(self) -> Optional[str]:
        """Optional attack-category column, if the dataset provides one."""
        return None

    def has_external_test_set(self) -> bool:
        """Override + return True when the dataset ships its own canonical,
        pre-defined test file that must be used as-is rather than carved
        out of the training file by a random split.

        NSL-KDD is the motivating case: `KDDTest+.txt` deliberately
        contains attack subtypes absent from `KDDTrain+.txt`, specifically
        to measure generalisation to unseen attacks. Treating it as just
        more rows to fold into an internal random split would silently
        discard that property and inflate measured performance relative to
        the published NSL-KDD benchmark convention (train/validate on
        Train+, report final metrics on the official Test+).
        """
        return False

    def load_raw_test(self) -> pd.DataFrame:
        """Read the dataset's canonical external test file. Only called
        when `has_external_test_set()` is True; must raise explicitly
        (Part S) if the configured test path is missing."""
        raise NotImplementedError(
            f"{type(self).__name__} declares has_external_test_set()=True "
            f"but does not implement load_raw_test()."
        )

    # ---- Shared pipeline ----------------------------------------------
    def validate(self, df: pd.DataFrame) -> None:
        if df.empty:
            raise ValueError(f"[{self.dataset_name}] loaded dataset is empty")
        if self.label_column() not in df.columns:
            raise ValueError(
                f"[{self.dataset_name}] expected label column "
                f"'{self.label_column()}' not found; columns present: "
                f"{list(df.columns)[:15]}..."
            )
        log.info(
            "dataset_validated",
            event="dataset_validated",
            data={"dataset": self.dataset_name, "rows": len(df), "cols": len(df.columns)},
        )

    def clean(self, df: pd.DataFrame) -> pd.DataFrame:
        n_before = len(df)
        cfg = self.settings.preprocessing
        if cfg.drop_duplicates:
            df = df.drop_duplicates()

        df, inf_counts = _replace_infinite_with_nan(df)
        if inf_counts:
            log.info(
                "infinite_values_replaced",
                event="infinite_values_replaced",
                data={"dataset": self.dataset_name, "columns": inf_counts},
            )

        # Memory (OOM fix): downcast known feature-categorical columns from
        # `object` (a Python string per cell — expensive at multi-million-
        # row scale, e.g. UNSW-NB15's 4 concatenated files) to pandas
        # `category` dtype, which stores each column as a small integer
        # code plus one shared dictionary of the distinct strings. This is
        # a representation change only — the actual values, and everything
        # downstream that reads them (map_binary_label, the categorical
        # encoder in preprocessing.py), are unaffected. Restricted to
        # `categorical_columns()` (not every object column) so it never
        # touches the label or a not-yet-declared column by accident.
        for col in self.categorical_columns(df):
            if col in df.columns and df[col].dtype == object:
                df[col] = df[col].astype("category")

        log.info(
            "dataset_cleaned",
            event="dataset_cleaned",
            data={
                "dataset": self.dataset_name,
                "rows_before": n_before,
                "rows_after": len(df),
                "duplicates_removed": n_before - len(df),
            },
        )
        return df.reset_index(drop=True)

    def split(self, df: pd.DataFrame, y_binary: pd.Series):
        """Stratified train/validation/test split — done BEFORE any
        fit-dependent transform (see module decision log)."""
        cfg = self.settings.split
        train_df, temp_df, y_train, y_temp = train_test_split(
            df,
            y_binary,
            train_size=cfg.train_fraction,
            random_state=cfg.random_seed,
            stratify=y_binary if cfg.stratify else None,
        )
        relative_val = cfg.validation_fraction / (cfg.validation_fraction + cfg.test_fraction)
        val_df, test_df, y_val, y_test = train_test_split(
            temp_df,
            y_temp,
            train_size=relative_val,
            random_state=cfg.random_seed,
            stratify=y_temp if cfg.stratify else None,
        )

        # Explicit leakage guard: no row index may appear in more than one split.
        train_idx, val_idx, test_idx = set(train_df.index), set(val_df.index), set(test_df.index)
        assert not (train_idx & val_idx), "train/validation split overlap detected"
        assert not (train_idx & test_idx), "train/test split overlap detected"
        assert not (val_idx & test_idx), "validation/test split overlap detected"

        log.info(
            "dataset_split",
            event="dataset_split",
            data={
                "dataset": self.dataset_name,
                "train_rows": len(train_df),
                "val_rows": len(val_df),
                "test_rows": len(test_df),
                "seed": cfg.random_seed,
            },
        )
        return (train_df.reset_index(drop=True), y_train.reset_index(drop=True),
                val_df.reset_index(drop=True), y_val.reset_index(drop=True),
                test_df.reset_index(drop=True), y_test.reset_index(drop=True))

    def two_way_split(self, df: pd.DataFrame, y_binary: pd.Series):
        """Train/validation-only split, used when an external, canonical
        test file exists (see `has_external_test_set`) and must not be
        touched by our own random splitting."""
        cfg = self.settings.split
        relative_train = cfg.train_fraction / (cfg.train_fraction + cfg.validation_fraction)
        train_df, val_df, y_train, y_val = train_test_split(
            df,
            y_binary,
            train_size=relative_train,
            random_state=cfg.random_seed,
            stratify=y_binary if cfg.stratify else None,
        )

        train_idx, val_idx = set(train_df.index), set(val_df.index)
        assert not (train_idx & val_idx), "train/validation split overlap detected"

        log.info(
            "dataset_split_train_val_only",
            event="dataset_split",
            data={
                "dataset": self.dataset_name,
                "train_rows": len(train_df),
                "val_rows": len(val_df),
                "seed": cfg.random_seed,
                "test_source": "external_canonical_file",
            },
        )
        return (train_df.reset_index(drop=True), y_train.reset_index(drop=True),
                val_df.reset_index(drop=True), y_val.reset_index(drop=True))

    def _strip_label_columns(self, df: pd.DataFrame, label_col: str, mc_col: Optional[str]):
        """Split a cleaned frame into (feature_df, y_binary, multiclass_or_None)."""
        y_binary = self.map_binary_label(df[label_col])
        multiclass = df[mc_col] if mc_col and mc_col in df.columns else None
        feature_df = df.drop(columns=[c for c in [label_col, mc_col] if c and c in df.columns])
        if multiclass is not None:
            feature_df = feature_df.copy()
            feature_df["__mc__"] = multiclass.values
        return feature_df, y_binary

    def build(self) -> DatasetBundle:
        """Run the full Stage 2 pipeline and return a leakage-safe bundle.

        Two modes:
          * Standard (CICIDS-2018, UNSW-NB15): one raw file -> stratified
            train/validation/test split (`split()`).
          * External test set (NSL-KDD): the primary file is split
            train/validation only (`two_way_split()`); the dataset's own
            canonical test file is loaded, cleaned and label-mapped the
            same way, then transformed with the preprocessor fit on
            train — never split further, never merged with the training
            pool. See `has_external_test_set()` docstring for why.
        """
        raw = self.load_raw()
        self.validate(raw)
        n_rows_raw = len(raw)
        cleaned = self.clean(raw)
        n_rows_after_cleaning = len(cleaned)
        del raw  # Memory (OOM fix): the raw frame is fully superseded by
        gc.collect()  # `cleaned`; nothing below needs it. See build()'s
        # decision-log note above the OOM section for why this matters at
        # UNSW-NB15 real scale (multi-million-row frames with several
        # copies alive at once is what exhausted a 7.8GB host).

        label_col = self.label_column()
        mc_col = self.multiclass_label_column()

        feature_df_full, y_binary_full = self._strip_label_columns(cleaned, label_col, mc_col)
        del cleaned  # superseded by feature_df_full
        gc.collect()

        cat_cols = self.categorical_columns(feature_df_full.drop(columns=["__mc__"], errors="ignore"))
        num_cols = self.numerical_columns(feature_df_full.drop(columns=["__mc__"], errors="ignore"))

        # Memory (OOM fix): drop columns that are neither a declared
        # numerical nor categorical feature (identifiers/timestamps such as
        # UNSW-NB15's srcip/dstip/sport/dsport/Stime/Ltime — see
        # unsw_nb15.py's decision log for why they're excluded from
        # features at all) BEFORE the train/val/test split, not after.
        # `ColumnTransformer(remainder="drop")` would have ignored them at
        # transform time regardless, but leaving them in train_df/val_df/
        # test_df meant three separate multi-million-row copies of several
        # expensive string/object columns that were never going to be used.
        keep_cols = list(dict.fromkeys(num_cols + cat_cols))
        if "__mc__" in feature_df_full.columns:
            keep_cols = keep_cols + ["__mc__"]
        feature_df_full = feature_df_full[keep_cols]

        schema = DatasetSchema(
            dataset_name=self.dataset_name,
            numerical_columns=num_cols,
            categorical_columns=cat_cols,
            label_column=label_col,
            n_rows_raw=n_rows_raw,
            n_rows_after_cleaning=n_rows_after_cleaning,
        )

        if self.has_external_test_set():
            train_df, y_train, val_df, y_val = self.two_way_split(feature_df_full, y_binary_full)

            raw_test = self.load_raw_test()
            self.validate(raw_test)
            cleaned_test = self.clean(raw_test)
            test_df, y_test = self._strip_label_columns(cleaned_test, label_col, mc_col)
            test_keep = [c for c in keep_cols if c in test_df.columns]
            test_df = test_df[test_keep]
            del raw_test, cleaned_test
            gc.collect()
        else:
            train_df, y_train, val_df, y_val, test_df, y_test = self.split(
                feature_df_full, y_binary_full
            )

        mc_train = mc_val = mc_test = None
        if "__mc__" in train_df.columns:
            mc_train = train_df.pop("__mc__").to_numpy()
            mc_val = val_df.pop("__mc__").to_numpy()
            mc_test = test_df.pop("__mc__").to_numpy()

        preprocessor = fit_preprocessor(
            train_df,
            numerical_columns=num_cols,
            categorical_columns=cat_cols,
            settings=self.settings,
        )
        X_train = preprocessor.transform(train_df)
        X_val = preprocessor.transform(val_df)
        X_test = preprocessor.transform(test_df)
        del train_df, val_df, test_df  # superseded by X_train/X_val/X_test
        gc.collect()

        partitions = partition_indices(
            y_train.to_numpy(),
            settings=self.settings,
        )

        log.info(
            "dataset_pipeline_complete",
            event="dataset_pipeline_complete",
            data={
                "dataset": self.dataset_name,
                "n_features": X_train.shape[1],
                "n_clients": len(partitions),
                "test_source": "external_canonical_file" if self.has_external_test_set()
                                else "internal_random_split",
            },
        )

        return DatasetBundle(
            dataset_name=self.dataset_name,
            feature_names=preprocessor.output_feature_names,
            X_train=X_train, y_train=y_train.to_numpy(),
            X_val=X_val, y_val=y_val.to_numpy(),
            X_test=X_test, y_test=y_test.to_numpy(),
            client_partitions=partitions,
            schema=schema,
            preprocessor=preprocessor,
            label_names={0: "normal", 1: "attack"},
            multiclass_labels_train=mc_train,
            multiclass_labels_val=mc_val,
            multiclass_labels_test=mc_test,
        )
