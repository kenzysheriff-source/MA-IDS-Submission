"""
NSL-KDD adapter.

NSL-KDD is the historical intrusion-detection benchmark (an improved,
de-duplicated version of KDD Cup '99). Its 41 features + label (+ an
optional 42nd "difficulty" column found in some distributions) are a fixed,
well-documented schema, so — unlike CICIDS-2018 — it is reasonable to
enumerate the columns explicitly rather than infer them at load time.

Compatibility note (Section 5): NSL-KDD contains connection-level network
statistics only. It has NO file-integrity telemetry (no file hashes,
modification events, or file metadata) and NO host/process/syscall
telemetry for privilege escalation. See the Section-5 compatibility matrix
produced by `datasets/compatibility.py` (Stage 3) for how File Integrity
Monitor and Privilege Escalation agents are scoped against this dataset;
this adapter does not fabricate such features.

Decision log (parquet support)
-------------------------------
Decision: accept `.parquet` for train_path/test_path, in addition to the
          headerless/headered `.txt`/`.csv` NSL-KDD releases already
          supported, resolved by file extension.
Reason:   Parquet always carries its own column names (unlike the
          headerless .txt release), but public NSL-KDD-to-parquet
          conversions are not standardized — some preserve the canonical
          41 feature names plus a label column that may be named "label",
          "class", or "outcome" (and sometimes a "difficulty"/
          "difficulty_level" column); others carry no meaningful names at
          all (positional "0".."41"). `_normalize_nsl_kdd_columns()` below
          handles both: named-canonical-columns first (case-insensitive
          match, common label aliases), falling back to the same
          positional 41/42-column mapping already used for headerless CSV.
Methodology section: Part S (Safe Failure) — an unrecognized schema (e.g.
          neither the canonical names nor the expected column count)
          raises explicitly rather than guessing a column mapping that
          could silently misassign features to the wrong meaning.
Affected component: _load_nsl_kdd_file(), _normalize_nsl_kdd_columns().
Alternatives considered: require the user to convert parquet back to
          headerless .txt before use (rejected — pure format-conversion
          busywork with no methodological benefit, and it's what the user
          already has on their machine). Silently accept any N-column
          parquet file positionally regardless of its actual column names
          (rejected — if a parquet file's real column order differs from
          NSL-KDD's canonical order, that would silently corrupt feature
          meaning rather than fail loudly).
Impact:   None on leakage or on downstream behavior — the loaded DataFrame
          has the identical shape/dtypes/column names either way, so
          cleaning, splitting and preprocessing are unaffected by which
          source format was used.
"""
from __future__ import annotations

import pandas as pd

from ma_ids.datasets.base import DatasetAdapter
from ma_ids.core.logging_setup import get_logger

log = get_logger("datasets.nsl_kdd")

# The canonical 41 NSL-KDD feature names, in their standard order.
NSL_KDD_FEATURE_COLUMNS = [
    "duration", "protocol_type", "service", "flag", "src_bytes", "dst_bytes",
    "land", "wrong_fragment", "urgent", "hot", "num_failed_logins", "logged_in",
    "num_compromised", "root_shell", "su_attempted", "num_root",
    "num_file_creations", "num_shells", "num_access_files", "num_outbound_cmds",
    "is_host_login", "is_guest_login", "count", "srv_count", "serror_rate",
    "srv_serror_rate", "rerror_rate", "srv_rerror_rate", "same_srv_rate",
    "diff_srv_rate", "srv_diff_host_rate", "dst_host_count", "dst_host_srv_count",
    "dst_host_same_srv_rate", "dst_host_diff_srv_rate",
    "dst_host_same_src_port_rate", "dst_host_srv_diff_host_rate",
    "dst_host_serror_rate", "dst_host_srv_serror_rate", "dst_host_rerror_rate",
    "dst_host_srv_rerror_rate",
]

NSL_KDD_CATEGORICAL = ["protocol_type", "service", "flag"]

# Column-name aliases seen in the wild across different NSL-KDD-to-parquet
# conversions (see module decision log). Not used for the .txt/.csv path,
# which relies on the fixed positional schema instead.
_LABEL_ALIASES = {"label", "class", "outcome", "attack_type"}
_DIFFICULTY_ALIASES = {"difficulty_level", "difficulty"}

# KDD-style intrusion classes collapse to these five NSL-KDD attack super-categories
# for optional multiclass analysis; binary mapping only needs normal-vs-not.
_NORMAL_LABELS = {"normal"}


class NSLKDDAdapter(DatasetAdapter):
    dataset_name = "nsl_kdd"

    def load_raw(self) -> pd.DataFrame:
        cfg = self.settings.datasets.nsl_kdd
        if not cfg.train_path:
            raise FileNotFoundError(
                "datasets.nsl_kdd.train_path is not configured. Set the "
                "NSL_KDD_TRAIN_PATH environment variable to the KDDTrain+.txt "
                "(or .csv) file — no path is hardcoded in code."
            )
        return _load_nsl_kdd_file(cfg.train_path, self.dataset_name)

    # ---- External canonical test set (see base.has_external_test_set) ----
    def has_external_test_set(self) -> bool:
        return bool(self.settings.datasets.nsl_kdd.test_path)

    def load_raw_test(self) -> pd.DataFrame:
        cfg = self.settings.datasets.nsl_kdd
        if not cfg.test_path:
            raise FileNotFoundError(
                "datasets.nsl_kdd.test_path is not configured but "
                "has_external_test_set() reported True — this should not "
                "happen; set NSL_KDD_TEST_PATH to KDDTest+.txt (or .csv)."
            )
        return _load_nsl_kdd_file(cfg.test_path, self.dataset_name)

    def label_column(self) -> str:
        return "label"

    def multiclass_label_column(self):
        return None  # raw NSL-KDD label IS the multiclass column; handled via map_binary_label

    def map_binary_label(self, raw_labels: pd.Series) -> pd.Series:
        normalized = raw_labels.astype(str).str.strip().str.lower()
        return (~normalized.isin(_NORMAL_LABELS)).astype(int)

    def categorical_columns(self, df: pd.DataFrame) -> list[str]:
        return [c for c in NSL_KDD_CATEGORICAL if c in df.columns]

    def numerical_columns(self, df: pd.DataFrame) -> list[str]:
        exclude = set(NSL_KDD_CATEGORICAL) | {"difficulty_level"}
        return [c for c in df.columns if c not in exclude]


def _looks_headerless(path: str) -> bool:
    try:
        with open(path, "r", encoding="utf-8", errors="ignore") as fh:
            first_line = fh.readline()
    except OSError:
        return True
    # Header rows contain the word "duration"/"protocol_type"; raw NSL-KDD
    # data rows start with a numeric duration value.
    return "duration" not in first_line.lower()


def _load_nsl_kdd_file(path: str, dataset_name: str) -> pd.DataFrame:
    """Shared parser for both KDDTrain+ and KDDTest+ — same schema applies
    to both, across three source formats: headerless .txt/.csv, headered
    .csv, and .parquet (see module decision log for the parquet case)."""
    if path.lower().endswith(".parquet"):
        df = pd.read_parquet(path)
        df = _normalize_nsl_kdd_columns(df, path)
    else:
        columns = NSL_KDD_FEATURE_COLUMNS + ["label"]
        df = pd.read_csv(path, header=None if _looks_headerless(path) else 0)
        if df.shape[1] == len(columns) + 1:
            df.columns = columns + ["difficulty_level"]
        elif df.shape[1] == len(columns):
            df.columns = columns
        else:
            missing = set(columns) - set(df.columns)
            if missing:
                raise ValueError(
                    f"[nsl_kdd] unexpected column count/layout in {path}: got "
                    f"{df.shape[1]} columns, missing expected columns: {sorted(missing)}"
                )
    log.info("dataset_loading", event="dataset_loading",
              data={"dataset": dataset_name, "path": path, "rows": len(df)})
    return df


def _normalize_nsl_kdd_columns(df: pd.DataFrame, path: str) -> pd.DataFrame:
    """Map a parquet file's columns onto the canonical NSL-KDD schema.

    Two recognized shapes (see decision log above); anything else raises
    explicitly rather than guessing (Part S — Safe Failure).
    """
    df = df.copy()
    df.columns = [str(c).strip() for c in df.columns]
    lower_map = {c.lower(): c for c in df.columns}
    have_lower = set(lower_map)

    if set(c.lower() for c in NSL_KDD_FEATURE_COLUMNS).issubset(have_lower):
        # Shape A: parquet already carries the canonical 41 feature names
        # (case-insensitive) plus a label column under one of the known
        # aliases, and optionally a difficulty column.
        rename = {
            lower_map[canon.lower()]: canon
            for canon in NSL_KDD_FEATURE_COLUMNS
            if lower_map.get(canon.lower()) != canon
        }
        label_actual = next((lower_map[a] for a in _LABEL_ALIASES if a in have_lower), None)
        if label_actual is None:
            raise ValueError(
                f"[nsl_kdd] {path}: parquet file has the canonical NSL-KDD "
                f"feature columns but no recognizable label column (looked "
                f"for one of {sorted(_LABEL_ALIASES)}); got columns: "
                f"{list(df.columns)}"
            )
        rename[label_actual] = "label"
        diff_actual = next((lower_map[a] for a in _DIFFICULTY_ALIASES if a in have_lower), None)
        if diff_actual:
            rename[diff_actual] = "difficulty_level"
        df = df.rename(columns=rename)
        keep = NSL_KDD_FEATURE_COLUMNS + ["label"] + (["difficulty_level"] if diff_actual else [])
        return df[keep]

    # Shape B: parquet carries no recognizable names (e.g. positional
    # "0".."41") — fall back to the same fixed-schema positional mapping
    # used for headerless .txt/.csv, since NSL-KDD's column order is a
    # documented, fixed convention.
    columns = NSL_KDD_FEATURE_COLUMNS + ["label"]
    if df.shape[1] == len(columns) + 1:
        df.columns = columns + ["difficulty_level"]
    elif df.shape[1] == len(columns):
        df.columns = columns
    else:
        raise ValueError(
            f"[nsl_kdd] {path}: parquet file has {df.shape[1]} columns and "
            f"none of the canonical NSL-KDD feature names — cannot infer "
            f"the schema positionally either (expected {len(columns)} or "
            f"{len(columns) + 1} columns). Got columns: {list(df.columns)}. "
            f"This file cannot be loaded without knowing its true column "
            f"order — do not force a positional guess that could silently "
            f"misassign feature meaning."
        )
    return df
