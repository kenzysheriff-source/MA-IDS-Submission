"""Collect per-seed results into mean / std per setup.

Reads results/<dataset>/<agent>/seed<k>/metrics.json (actual results written by
train_agent.py) and summarises the TEST metrics across seeds. The std is the
sample standard deviation (n-1); with a single seed it is reported as None,
never as zero.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

METRICS = ["precision", "recall", "false_positive_rate", "f1", "pr_auc", "balanced_accuracy", "mcc"]


def summarise(values: list[float]) -> dict:
    v = np.asarray([x for x in values if x is not None], dtype=float)
    n = int(len(v))
    return {"n": n, "mean": float(v.mean()) if n else None,
            "std": float(v.std(ddof=1)) if n > 1 else None,
            "min": float(v.min()) if n else None, "max": float(v.max()) if n else None}


def collect(results_root: str) -> list[dict]:
    rows = []
    for agent_dir in sorted(Path(results_root).glob("*/*")):
        files = sorted(agent_dir.glob("seed*/metrics.json"))
        if not files:
            continue
        recs = [json.loads(f.read_text()) for f in files]
        row = {"dataset": agent_dir.parent.name, "agent": agent_dir.name,
               "seeds": [r["seed"] for r in recs]}
        for m in METRICS:
            row[m] = summarise([r["test"].get(m) for r in recs])
        row["val_f1"] = summarise([r["validation"]["f1"] for r in recs])
        rows.append(row)
    return rows