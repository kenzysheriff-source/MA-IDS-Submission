"""
UNSW-NB15 adapter.

Supports TWO real-world release formats, because researchers download
whichever one they find, and they are reported as two DISTINCT
experiments, never blended into one result:

1. **Raw canonical release** (`raw_parts` configured): the original
   `UNSW-NB15_1.csv`...`UNSW-NB15_4.csv`, each headerless, 49 columns,
   matching `NUSW-NB15_features.csv`'s documented order. This is what
   research.unsw.edu.au actually ships as the primary dataset — 2.54M rows,
   our own random 70/15/15 split, realistic (~95/5) class imbalance.
2. **Official pre-split convenience release** (`train_path`+`test_path`,
   `raw_parts` empty): the headered `UNSW_NB15_training-set.csv` /
   `testing-set.csv` files the dataset's authors publish alongside the raw
   capture — 175,341 + 82,332 rows, identifier columns already stripped,
   deliberately rebalanced (~45/55 normal/attack). This is the specific
   split most published UNSW-NB15 papers report results on, so it's
   treated as an external-test-set dataset exactly like NSL-KDD's
   `KDDTest+`: train/validate by splitting `training-set.csv`
   (`two_way_split()`), evaluate only on the untouched `testing-set.csv`
   (`load_raw_test()`). See `has_external_test_set()` below.

Decision log (format 2 / external test set)
---------------------------------------------
Decision: treat `train_path`+`test_path` as an external-test-set pair
          (like NSL-KDD) rather than folding both files into one pool and
          re-splitting internally.
Reason:   `training-set.csv` and `testing-set.csv` are NOT interchangeable
          samples of the same pool — they are the fixed, citable
          train/test partition the dataset's authors defined and that the
          literature reports against. Re-splitting them together would
          both violate that citable-split property and quietly produce a
          third, non-standard partition that matches neither the raw-4-
          part config nor the literature.
Methodology section: Section 5 (respect what a dataset can support / don't
          silently redefine a benchmark's structure) — the same reasoning
          already applied to NSL-KDD's `KDDTest+`.
Affected component: has_external_test_set(), load_raw_test().
Alternatives considered: merge both files and apply our own random split
          (rejected — discards literature comparability, the entire reason
          to support this release format). Only support raw_parts and drop
          this format (rejected — the user needs literature-comparable
          numbers for the thesis; see conversation record).
Impact:   Unlike NSL-KDD's `KDDTest+`, this is NOT a novel-attack
          generalization test — both files come from the same underlying
          capture (see conversation record: this only buys literature
          comparability, not a harder held-out evaluation). Do not
          describe results on this split as a generalization test.

Compatibility note (Section 5): like NSL-KDD, UNSW-NB15 is flow/connection
telemetry. It has no file-integrity or kernel/syscall data, so File
Integrity Monitor and Privilege Escalation training against this dataset
is scoped to the behavioural proxy features only (see
`datasets/compatibility.py`) — it does not contain the telemetry those
agents' full design assumes.

Decision log
------------
Decision: exclude srcip/sport/dstip/dsport/Stime/Ltime from model features
          even though they are legitimate columns in the raw release.
Reason:   IP addresses and ports are near-unique identifiers (millions of
          distinct values across the full dataset) — one-hot encoding them
          is exactly the runaway-cardinality failure
          `preprocessing.max_onehot_cardinality` exists to refuse, and
          ordinal-encoding an identifier would teach the model to key off
          an arbitrary integer standing in for an IP, not a generalizable
          pattern. Stime/Ltime are absolute UNIX timestamps of the capture
          window, not a security-relevant feature in isolation.
Methodology section: Section 5 (don't fabricate features / respect what a
          dataset can support) and Section 19 (no magic numbers — this is
          the same cardinality-guard reasoning already enforced generically
          in preprocessing.py, applied deliberately here rather than
          discovered by crash).
Affected component: UNSW_NB15_NON_FEATURE_COLUMNS, categorical_columns(),
          numerical_columns().
Alternatives considered: hashing-trick encode the IPs (rejected — adds
          complexity with no clear research justification here; the
          methodology doesn't call for IP-embedding features for these
          five agents). Keep raw IPs as strings and let the cardinality
          guard raise (rejected — that just turns a known, correctly-
          handled case into a crash for no benefit).
Impact:   `ct_srv_src`, `ct_srv_dst`, `ct_dst_ltm`, etc. (the "connections
          in the last N to the same src/dst" count features) already
          summarize IP-relationship information numerically — dropping
          the raw IPs does not remove that signal from the feature set,
          it removes only the unusable raw identifier.
"""
from __future__ import annotations

import pandas as pd

from ma_ids.datasets.base import DatasetAdapter
from ma_ids.core.logging_setup import get_logger

log = get_logger("datasets.unsw_nb15")

UNSW_NB15_CATEGORICAL = ["proto", "service", "state"]

# Columns that are identifiers, timestamps, or already-encoded label
# information and must never be treated as model input features.
UNSW_NB15_NON_FEATURE_COLUMNS = [
    "id", "label", "attack_cat",
    "srcip", "sport", "dstip", "dsport", "Stime", "Ltime",
]

_RAW_LABEL_COLUMN = "Label"  # capitalization in the raw release; normalized to "label" below


class UNSWNB15Adapter(DatasetAdapter):
    dataset_name = "unsw_nb15"

    def load_raw(self) -> pd.DataFrame:
        cfg = self.settings.datasets.unsw_nb15
        if cfg.raw_parts:
            return self._load_raw_parts(cfg)
        return self._load_single_file(cfg)

    def has_external_test_set(self) -> bool:
        # Official pre-split release only (see module decision log). Raw
        # 4-part config always takes precedence when both happen to be set,
        # matching load_raw()'s own precedence.
        cfg = self.settings.datasets.unsw_nb15
        return bool(cfg.test_path) and not cfg.raw_parts

    def load_raw_test(self) -> pd.DataFrame:
        cfg = self.settings.datasets.unsw_nb15
        if not cfg.test_path:
            raise FileNotFoundError(
                "has_external_test_set() is True but "
                "datasets.unsw_nb15.test_path is not configured."
            )
        return self._read_headered_file(cfg.test_path)

    # ---- Format 1: raw canonical 4-part headerless release -------------
    def _load_raw_parts(self, cfg) -> pd.DataFrame:
        if not cfg.features_path:
            raise FileNotFoundError(
                "datasets.unsw_nb15.raw_parts is set but "
                "datasets.unsw_nb15.features_path is not configured. Set "
                "UNSW_NB15_FEATURES_PATH to NUSW-NB15_features.csv (the "
                "column-name reference) — no column list is hardcoded."
            )
        column_names = _read_feature_names(cfg.features_path)

        frames = []
        for part_path in cfg.raw_parts:
            part = pd.read_csv(
                part_path, header=None, names=column_names,
                encoding="latin1", low_memory=False,
            )
            frames.append(part)
            log.info("dataset_loading", event="dataset_loading",
                      data={"dataset": self.dataset_name, "path": part_path, "rows": len(part)})

        df = pd.concat(frames, ignore_index=True)

        # attack_cat is blank for normal rows and inconsistently padded
        # with whitespace for attack rows across the 4 files (confirmed:
        # " Fuzzers ", "Fuzzers", "Fuzzers " all appear as the *same*
        # category with different whitespace) — normalize, don't leave it
        # for the model to treat as distinct categories.
        df["attack_cat"] = df["attack_cat"].astype(str).str.strip()
        df.loc[df["attack_cat"].isin(["", "nan"]), "attack_cat"] = "Normal"

        if _RAW_LABEL_COLUMN in df.columns:
            df = df.rename(columns={_RAW_LABEL_COLUMN: "label"})

        log.info(
            "dataset_parts_concatenated",
            event="dataset_parts_concatenated",
            data={"dataset": self.dataset_name, "n_parts": len(frames), "total_rows": len(df)},
        )
        return df

    # ---- Format 2: pre-split headered training-set/testing-set ---------
    def _load_single_file(self, cfg) -> pd.DataFrame:
        if not cfg.train_path:
            raise FileNotFoundError(
                "Neither datasets.unsw_nb15.train_path nor .raw_parts is "
                "configured. Set UNSW_NB15_TRAIN_PATH (single headered "
                "file) or raw_parts + features_path (raw 4-part release) "
                "— no path is hardcoded in code."
            )
        return self._read_headered_file(cfg.train_path)

    def _read_headered_file(self, path: str) -> pd.DataFrame:
        """Shared reader for the headered single-file format, used for both
        `train_path` (always) and `test_path` (only when
        `has_external_test_set()` is True — see module decision log)."""
        df = pd.read_csv(path, low_memory=False)
        df.columns = [c.strip() for c in df.columns]
        rename_map = {c: c.lower() for c in df.columns if c.lower() in
                      {"label", "attack_cat", "id"} and c != c.lower()}
        if rename_map:
            df = df.rename(columns=rename_map)
        log.info("dataset_loading", event="dataset_loading",
                  data={"dataset": self.dataset_name, "path": path, "rows": len(df)})
        return df

    def label_column(self) -> str:
        return self.settings.datasets.unsw_nb15.label_column

    def multiclass_label_column(self):
        return "attack_cat"

    def map_binary_label(self, raw_labels: pd.Series) -> pd.Series:
        # UNSW-NB15's native `label` column is already binary (0 = normal, 1 = attack).
        numeric = pd.to_numeric(raw_labels, errors="coerce")
        if numeric.isna().any():
            raise ValueError(
                "[unsw_nb15] label column contains non-numeric values; "
                "expected the native binary 0/1 UNSW-NB15 label."
            )
        return numeric.astype(int)

    def categorical_columns(self, df: pd.DataFrame) -> list[str]:
        return [c for c in UNSW_NB15_CATEGORICAL if c in df.columns]

    def numerical_columns(self, df: pd.DataFrame) -> list[str]:
        exclude = set(UNSW_NB15_CATEGORICAL) | set(UNSW_NB15_NON_FEATURE_COLUMNS)
        return [c for c in df.columns
                if c not in exclude and pd.api.types.is_numeric_dtype(df[c])]


def _read_feature_names(features_path: str) -> list[str]:
    feat = pd.read_csv(features_path, encoding="latin1")
    feat.columns = [c.strip() for c in feat.columns]
    if "Name" not in feat.columns:
        raise ValueError(
            f"[unsw_nb15] features file {features_path} has no 'Name' "
            f"column; got columns: {list(feat.columns)}"
        )
    # The official features CSV has a documented typo: "ct_src_ ltm" (an
    # internal space, i.e. "ct_src_" + " " + "ltm"). Strip all internal
    # whitespace rather than propagate the typo into a column name used
    # throughout the codebase — every other name already has none, so this
    # only changes the one typo'd entry, turning it into "ct_src_ltm".
    names = feat["Name"].astype(str).str.strip().str.replace(r"\s+", "", regex=True).tolist()
    return names
