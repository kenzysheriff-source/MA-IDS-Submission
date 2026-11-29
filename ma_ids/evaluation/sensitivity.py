"""Reward sensitivity: build reward variants that change ONLY the false-alarm penalty.

Pure functions, no training. Every variant keeps the true-positive, false-negative
and true-negative rewards of the base reward, and the missed-attack penalty must
stay strictly larger than the false-alarm penalty (methodology: a missed attack
costs more than a false alarm).
"""
from __future__ import annotations

import json
from pathlib import Path

from ma_ids.config.settings import RewardConfig
from ma_ids.evaluation.aggregate import summarise


def fp_tag(penalty: float) -> str:
    """Folder-safe name for a penalty magnitude: 0.75 -> 'fp0.75', 1.0 -> 'fp1'."""
    return f"fp{penalty:g}"


def reward_variants(base: RewardConfig, fp_penalties: list[float]) -> list[tuple[str, RewardConfig]]:
    """[(tag, reward)] with false_positive = -penalty and everything else as in `base`."""
    out: list[tuple[str, RewardConfig]] = []
    fn_penalty = abs(base.false_negative)
    for p in fp_penalties:
        if p <= 0:
            raise ValueError(f"false-alarm penalty must be positive, got {p}")
        if p >= fn_penalty:
            raise ValueError(
                f"false-alarm penalty {p} must be smaller than the missed-attack penalty "
                f"{fn_penalty}")
        out.append((fp_tag(p), RewardConfig(
            true_positive=base.true_positive, false_positive=-float(p),
            false_negative=base.false_negative, true_negative=base.true_negative)))
    return out


# ---------------------------------------------------------------------------
# Summary of finished sensitivity runs (reads result files only)
# ---------------------------------------------------------------------------
_SPLIT_METRICS = ("f1", "recall", "false_positive_rate", "precision")


def _load_runs(agent_dir: Path) -> list[dict]:
    return [json.loads(f.read_text()) for f in sorted(agent_dir.glob("seed*/metrics.json"))]


def summarise_setting(runs: list[dict]) -> dict:
    """One row: false-alarm penalty plus mean/std of validation and test metrics."""
    row = {"fp_penalty": abs(float(runs[0]["reward"]["false_positive"])),
           "seeds": [r["seed"] for r in runs]}
    for split in ("validation", "test"):
        for m in _SPLIT_METRICS:
            row[f"{split}_{m}"] = summarise([r[split][m] for r in runs])
    return row


def collect_sensitivity(results_root: str, subdir: str, base_label: str, agent: str) -> list[dict]:
    """Baseline (from the main results) plus every finished penalty, sorted by penalty."""
    root = Path(results_root)
    dirs = [root / base_label / agent] + sorted((root / subdir).glob(f"{base_label}_fp*/{agent}"))
    rows = [summarise_setting(_load_runs(d)) for d in dirs if any(d.glob("seed*/metrics.json"))]
    return sorted(rows, key=lambda r: r["fp_penalty"])


def pick_on_validation(rows: list[dict], rule: str = "max_val_f1", min_recall: float = 0.95) -> dict:
    """Choose a setting using VALIDATION means only (the test columns are never read).

    max_val_f1             : highest mean validation F1
    min_val_fpr_at_recall  : lowest mean validation FPR among settings whose mean
                             validation recall is at least `min_recall`
    Ties go to the smaller penalty (closest to the methodology's baseline).
    """
    if not rows:
        raise ValueError("no finished settings to choose from")
    if rule == "max_val_f1":
        return max(rows, key=lambda r: (r["validation_f1"]["mean"], -r["fp_penalty"]))
    if rule == "min_val_fpr_at_recall":
        ok = [r for r in rows if r["validation_recall"]["mean"] >= min_recall]
        if not ok:
            raise ValueError(f"no setting reaches validation recall {min_recall}")
        return min(ok, key=lambda r: (r["validation_false_positive_rate"]["mean"], r["fp_penalty"]))
    raise ValueError(f"unknown rule {rule!r}")
