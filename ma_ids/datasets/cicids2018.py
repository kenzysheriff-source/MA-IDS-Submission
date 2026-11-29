"""
CICIDS-2018 adapter.

CICIDS-2018 is distributed as ~10 separate daily CSVs (one per attack
scenario day) produced by CICFlowMeter, with ~80 flow-level columns. The
exact column set/order has known inconsistencies across the official
release (e.g. a duplicated/renamed "Timestamp" or "Dst Port" column
depending on which day's file and which mirror). Rather than hardcoding a
fixed 80-column list that would silently break (or silently drop data) on
a slightly different file, this adapter discovers numerical/categorical
columns dynamically from whatever file is actually loaded, and only
hardcodes the columns that are structurally required (the label column and
known non-feature identifier columns).

Compatibility note (Section 5): CICIDS-2018 is flow telemetry (CICFlowMeter
output) — it has no file-integrity, kernel, or syscall telemetry, and no
authentication-graph data suitable for Lateral Movement's host/account
relationship graph beyond IP/port flow relationships. See
`datasets/compatibility.py` (Stage 3).
"""
from __future__ import annotations

import pandas as pd

from ma_ids.datasets.base import DatasetAdapter
from ma_ids.core.logging_setup import get_logger

log = get_logger("datasets.cicids2018")

# CICIDS-2018's official CICFlowMeter export is documented to contain
# literal "Infinity"/"-Infinity" strings (e.g. in "Flow Byts/s" when
# "Flow Duration" is 0) and stray "NaN" strings. When such values are mixed
# into an otherwise-numeric column, pandas infers the whole column as
# `object` dtype, which would make this adapter misclassify it as
# categorical and then fail (or explode into useless one-hot columns) at
# encoding time. `_NUMERIC_LIKE_THRESHOLD` is how strict we are before
# deciding a column is "really" numeric with a few bad tokens in it, vs.
# genuinely categorical text.
_NUMERIC_LIKE_THRESHOLD = 0.98

# Columns known to be identifiers/timestamps rather than model features,
# when present. CICIDS-2018 files vary in exactly which of these exist.
CICIDS2018_NON_FEATURE_COLUMNS = [
    "Flow ID", "Src IP", "Source IP", "Dst IP", "Destination IP",
    "Timestamp", "Src Port", "Source Port",
]

_BENIGN_LABEL = "benign"


class CICIDS2018Adapter(DatasetAdapter):
    dataset_name = "cicids2018"

    def load_raw(self) -> pd.DataFrame:
        cfg = self.settings.datasets.cicids2018
        if not cfg.data_path:
            raise FileNotFoundError(
                "datasets.cicids2018.data_path is not configured. Set the "
                "CICIDS2018_PATH environment variable to a daily CSV (or a "
                "pre-concatenated file) — no path is hardcoded in code."
            )
        df = pd.read_csv(cfg.data_path, low_memory=False)
        df.columns = [c.strip() for c in df.columns]
        label_col = self.label_column()
        if label_col not in df.columns:
            # Some releases use "Label", others "label" — normalize once,
            # explicitly, rather than silently guessing per-row.
            for candidate in df.columns:
                if candidate.strip().lower() == label_col.lower():
                    df = df.rename(columns={candidate: label_col})
                    break

        df, coerced = _coerce_numeric_like_columns(
            df, exclude={label_col, *CICIDS2018_NON_FEATURE_COLUMNS}
        )
        if coerced:
            log.info(
                "columns_coerced_to_numeric",
                event="columns_coerced_to_numeric",
                data={"dataset": self.dataset_name, "columns": coerced},
            )

        log.info("dataset_loading", event="dataset_loading",
                  data={"dataset": self.dataset_name, "path": cfg.data_path,
                        "rows": len(df), "columns": len(df.columns)})
        return df

    def label_column(self) -> str:
        return self.settings.datasets.cicids2018.label_column

    def map_binary_label(self, raw_labels: pd.Series) -> pd.Series:
        normalized = raw_labels.astype(str).str.strip().str.lower()
        return (normalized != _BENIGN_LABEL).astype(int)

    def categorical_columns(self, df: pd.DataFrame) -> list[str]:
        # CICFlowMeter's "Protocol" column is numeric-coded (6=TCP, 17=UDP,
        # 0=other) in most releases; treat only genuinely non-numeric
        # columns as categorical rather than hardcoding a name list that
        # may not match this file's schema.
        candidates = [c for c in df.columns if c not in CICIDS2018_NON_FEATURE_COLUMNS]
        return [c for c in candidates if not pd.api.types.is_numeric_dtype(df[c])]

    def numerical_columns(self, df: pd.DataFrame) -> list[str]:
        candidates = [c for c in df.columns if c not in CICIDS2018_NON_FEATURE_COLUMNS]
        return [c for c in candidates if pd.api.types.is_numeric_dtype(df[c])]


def _coerce_numeric_like_columns(df: pd.DataFrame, exclude: set[str]) -> tuple[pd.DataFrame, list[str]]:
    """Coerce object-dtype columns that are almost entirely numeric (e.g.
    contaminated only by literal "Infinity"/"-Infinity"/"NaN" tokens) into
    proper numeric dtype, so they are classified as numerical features and
    the inf/NaN tokens flow into the standard missing-value pipeline
    (`_replace_infinite_with_nan` in datasets/base.py) instead of being
    misclassified as categorical text.

    A column is left as-is (genuinely categorical, e.g. "Protocol" as a
    string label, or free text) if fewer than `_NUMERIC_LIKE_THRESHOLD` of
    its non-null values parse as numeric.
    """
    df = df.copy()
    coerced: list[str] = []
    for col in df.columns:
        if col in exclude or not (df[col].dtype == object):
            continue
        parsed = pd.to_numeric(df[col], errors="coerce")
        non_null = df[col].notna().sum()
        if non_null == 0:
            continue
        numeric_like_fraction = parsed.notna().sum() / non_null
        if numeric_like_fraction >= _NUMERIC_LIKE_THRESHOLD:
            df[col] = parsed
            coerced.append(col)
    return df, coerced
