#!/usr/bin/env python3
"""Resolve an EXISTING official UNSW-NB15 train/test pair, without downloads.

Only the official headered "UNSW_NB15_training-set.csv" and
"UNSW_NB15_testing-set.csv" pair is eligible for the saved UNSW DQN.
Directory discovery is conservative and makes no claim that a filename alone
proves original training encoder provenance. Never substitute NSL-KDD,
UNSW raw 4-part, synthetic scores, or the native smoke-test predictions.
"""
from __future__ import annotations

import csv
import hashlib
import os
from pathlib import Path

TRAIN = "unsw_nb15_training-set.csv"
TEST = "unsw_nb15_testing-set.csv"
REQUIRED = frozenset(("id", "dur", "proto", "service", "state", "label", "attack_cat"))


def file_sha256(path: Path):
    h = hashlib.sha256()
    with path.open("rb") as fd:
        for block in iter(lambda: fd.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def csv_schema(path: Path):
    if path.stat().st_size < 1024 * 1024:
        return False, "Too small for the public official benchmark release"
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        cols = [name.strip().lower() for name in (next(csv.reader(f), []))]
    missing = REQUIRED - set(cols)
    if missing:
        return False, "Official UNSW fields absent: " + ",".join(sorted(missing))
    return True, "Official UNSW header shape present; exact provenance remains unverified"


def roots(root: Path):
    root = Path(root).resolve()
    candidates = (
        root / "data",
        root / "datasets",
        root.parent / "data",
        root.parent / "datasets",
        Path.home() / "Downloads",
    )
    return list(dict.fromkeys(p for p in candidates if p.is_dir()))


def candidates(root: Path):
    found = set()
    # Do not traverse results/checkpoints, virtual environments or deep
    # ADFA trace trees. Never scan entire home, mounted Windows drives or web.
    skip = {".git", ".venv", "venv", "site-packages", "results", "checkpoints",
            "__pycache__", "node_modules", "adfa-ld", "attack_data_master",
            "training_data_master", "validation_data_master"}
    for base in roots(root):
        for dirname, directories, files in os.walk(base):
            depth = len(Path(dirname).relative_to(base).parts)
            if depth >= 5:
                directories[:] = []
            else:
                directories[:] = [d for d in directories if d.lower() not in skip]
            index = {f.lower(): f for f in files}
            if TRAIN not in index or TEST not in index:
                continue
            one = Path(dirname) / index[TRAIN]
            two = Path(dirname) / index[TEST]
            if (one.resolve(), two.resolve()) in found:
                continue
            found.add((one.resolve(), two.resolve()))
            yield one.resolve(), two.resolve()


def resolve(root: Path, environ=None):
    """Return status + valid pair, never silently override user configuration."""
    env = os.environ if environ is None else environ
    existing_train = env.get("UNSW_NB15_TRAIN_PATH", "")
    existing_test = env.get("UNSW_NB15_TEST_PATH", "")
    if existing_train or existing_test:
        if not (existing_train and existing_test):
            return {"status": "PARTIAL_EXPLICIT_CONFIG", "reason":
                    "Both official UNSW_NB15_TRAIN_PATH and UNSW_NB15_TEST_PATH are required"}
        pair = Path(existing_train).expanduser().resolve(), Path(existing_test).expanduser().resolve()
        reason = "Explicit UNSW source pair"
    else:
        found = []
        for one, two in candidates(root):
            try:
                valid_train, _ = csv_schema(one)
                valid_test, _ = csv_schema(two)
            except (OSError, ValueError, UnicodeError):
                continue
            if valid_train and valid_test:
                found.append((one,two))
        if len(found) == 0:
            return {"status": "SOURCE_NOT_FOUND",
                    "reason": "No official UNSW-NB15 pre-split CSV pair in limited project/data and Downloads folders",
                    "required_filenames": [TRAIN, TEST]}
        found = sorted(found, key=lambda pq: (str(pq[0]), str(pq[1])))
        if len(found) != 1:
            # Duplicate copies are common when datasets are extracted more
            # than once. Only collapse them if BOTH official split files are
            # byte-for-byte identical. Same filename or schema is insufficient.
            fingerprints = []
            for one, two in found:
                fingerprints.append({
                    "train": str(one), "test": str(two),
                    "train_sha256": file_sha256(one),
                    "test_sha256": file_sha256(two),
                })
            identities = {(p["train_sha256"], p["test_sha256"]) for p in fingerprints}
            if len(identities) != 1:
                return {"status": "AMBIGUOUS_MULTIPLE_SOURCE_PAIRS",
                        "reason": "Multiple source pairs have DIFFERENT file contents; explicitly select the pair matching original checkpoint training.",
                        "candidate_pairs": fingerprints}
            pair = found[0]
            reason = ("Multiple candidate pairs have identical training AND testing file SHA-256; "
                      "using the deterministic first path; training encoder identity remains unverified")
        else:
            pair = found[0]
            reason = "Single official-looking local pair; schema checked, provenance not attested"
    try:
        if not all(p.is_file() for p in pair):
            return {"status": "SOURCE_PATH_MISSING", "reason": "Configured UNSW CSV path is not a file"}
        valid = [csv_schema(p) for p in pair]
    except (OSError, ValueError, UnicodeError) as exc:
        return {"status": "SOURCE_INVALID", "reason": str(exc)}
    if not all(ok for ok, _ in valid):
        return {"status": "SOURCE_INVALID", "reason": "; ".join(msg for ok, msg in valid if not ok)}
    return {"status": "EXPLICIT_PAIR_VALIDATED" if (existing_train and existing_test) else "DISCOVERED_PAIR_VALIDATED",
            "train_path": str(pair[0]), "test_path": str(pair[1]),
            "validation": reason,
            "checkpoint_encoder_identity_verified": False}


def apply_if_discovered(result, environ=None):
    env = os.environ if environ is None else environ
    if result.get("status") == "DISCOVERED_PAIR_VALIDATED":
        env["UNSW_NB15_TRAIN_PATH"] = result["train_path"]
        env["UNSW_NB15_TEST_PATH"] = result["test_path"]
    return result
