"""Validation-selected LANL same-host message filtering (frozen checkpoints).

Three genuinely paired inference policies:
  off: no received source messages
  naive_on: OR any previous-hour peer alert
  filtered_on: OR only validation-qualified peer-segment alerts

Policy selection and segment qualification are performed EXCLUSIVELY on
validation. Test labels are read only after the selected policy is frozen.
This is a two-view, SAME-HOST relay diagnostic, not full 5-agent EXP-5.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from ma_ids.integration.lanl_frozen_communication_ablation_v1 import (
    frozen_relay, evaluate_pair, sha256,
)
from ma_ids.lanl_shared.paired_window_analysis import score


def _filtered_predictions(paired: pd.DataFrame, accepted: list[int]) -> np.ndarray:
    return (
        paired["off"].to_numpy().astype(bool)
        | (paired["message_received"].to_numpy().astype(bool)
           & paired["segment"].isin(accepted).to_numpy())
    ).astype(np.int8)


def select_filter(validation: pd.DataFrame, *, min_added=5, min_ppv=.5, fpr_cap=.01):
    """Selection uses ONLY matched validation labels and frozen predictions."""
    if not 0 < min_ppv <= 1 or not 0 <= fpr_cap <= 1 or min_added < 1:
        raise ValueError("Invalid policy constraints")
    v = validation
    y = v["label"].to_numpy()
    if not (y == 1).any() or not (y == 0).any():
        raise ValueError("Need positive and benign validation target windows")
    groups = []
    audit = []
    for segment, part in v.groupby("segment", sort=True):
        added = part.loc[(part["off"] == 0) & (part["message_received"] == 1)]
        count = len(added)
        good = int((added["label"] == 1).sum())
        ppv = (good / count) if count else None
        passed = count >= min_added and ppv is not None and ppv >= min_ppv
        audit.append({"segment": int(segment), "added": int(count),
                      "true_additions": good, "precision": ppv,
                      "validation_eligible": bool(passed)})
        if passed:
            groups.append(int(segment))
    candidates = {
        "off": v["off"].to_numpy(),
        "naive_on": v["on"].to_numpy(),
        "filtered_on": _filtered_predictions(v, groups)
    }
    metrics = {name: score(y, pred) for name, pred in candidates.items()}
    # All alert-sharing policies require sufficient incremental validation
    # evidence. Without this gate naive_on could win from a single lucky
    # source alert even while filtered_on correctly abstained.
    naive_added = v.loc[(v["off"] == 0) & (v["message_received"] == 1)]
    naive_count = int(len(naive_added))
    naive_true_added = int((naive_added["label"] == 1).sum())
    naive_ppv = naive_true_added / naive_count if naive_count else None
    policy_eligible = {
        "off": True,
        "filtered_on": bool(groups),
        "naive_on": (naive_count >= min_added and naive_ppv is not None
                     and naive_ppv >= min_ppv),
    }
    naive_validation_evidence = {
        "added": naive_count,
        "true_additions": naive_true_added,
        "precision": naive_ppv,
        "validation_eligible": bool(policy_eligible["naive_on"]),
    }
    # Choose only a genuinely better validated F1, with operational cap.
    # Deterministic tie preference: OFF > FILTERED > NAIVE.
    chosen = "off"
    for name in ("filtered_on", "naive_on"):
        if not policy_eligible[name]:
            continue
        m, b = metrics[name], metrics[chosen]
        if (m["fpr"] is not None and m["fpr"] <= fpr_cap
            and m["f1"] is not None and b["f1"] is not None
            and m["f1"] > b["f1"]
            and (m["recall"] or 0) >= (metrics["off"]["recall"] or 0)):
            chosen = name
    return {
        "selected_policy": chosen,
        "qualified_segments": groups,
        "policy_eligible": policy_eligible,
        "naive_validation_evidence": naive_validation_evidence,
        "segment_validation_evidence": audit,
        "validation_metrics": metrics,
        "constraints": {"min_added": min_added, "min_ppv": min_ppv,
                        "validation_fpr_cap": fpr_cap},
        "selection_split": "VALIDATION_ONLY",
        "uses_test_labels_for_selection": False,
    }


def evaluate_frozen_filter(val_flow, val_auth, test_flow, test_auth, *,
                           min_added=5, min_ppv=.5, fpr_cap=.01):
    val = frozen_relay(val_flow, val_auth)
    selected = select_filter(val, min_added=min_added, min_ppv=min_ppv,
                             fpr_cap=fpr_cap)
    test = frozen_relay(test_flow, test_auth)
    policies = {
        "off": test["off"].to_numpy(),
        "naive_on": test["on"].to_numpy(),
        "filtered_on": _filtered_predictions(test, selected["qualified_segments"])
    }
    truth = test["label"].to_numpy()
    result = {
        "selection": selected,
        "heldout": {name: score(truth, pred) for name, pred in policies.items()},
        "paired_vs_off": {},
        "test_windows": len(test),
        "test_labels_used_for_selection": False,
        "limitations": [
            "Same-host one-hour native A2C->DQN alerts, not cross-segment or original five agents.",
            "Test split was previously inspected in earlier research; exploratory comparisons only.",
            "Validation filter is not adaptive FL or actual RL policy-learning improvement.",
            "No actual message response-time evidence."
        ]
    }
    for name, pred in policies.items():
        if name == "off":
            continue
        comparison = test.copy()
        comparison["on"] = pred
        comparison["message_received"] = ((pred == 1) &
                                          (comparison["off"].to_numpy() == 0)).astype(np.int8)
        result["paired_vs_off"][name] = evaluate_pair(comparison)
    return result


def run(root: Path, *, modes=("federated","adaptive_federated","local_only"),
        seeds=(0,1,2,3,4), budget=100, min_added=5, min_ppv=.5, fpr_cap=.01):
    root = Path(root)
    metadata_path = root / "report.json"
    metadata = json.loads(metadata_path.read_text())
    protocol = metadata["protocol"]
    if metadata.get("schema") != "maids_lanl_shared_run_v2" or metadata.get("smoke_run"):
        raise ValueError("Full non-smoke LANL run required")
    if not protocol.get("paired_window_exports") or not protocol.get("validation_window_exports"):
        raise ValueError("Requires true paired TEST and VALIDATION exports: rerun with both export flags")
    if not set(seeds).issubset(set(protocol.get("seeds",[]))) or budget not in protocol.get("alert_budgets_per_day",[]):
        raise ValueError("Requested unexecuted seed/budget")
    output = {
        "schema": "maids_lanl_validation_selected_communication_filter_v1",
        "source_report_sha256": sha256(metadata_path),
        "source_run": str(root), "seeds": list(seeds), "modes": list(modes),
        "budget": budget, "comparisons": [], "files": [],
    }
    for seed in seeds:
        for mode in modes:
            data = {}
            for split, stem in (("validation","validation_windows"),("test","paired_windows")):
                for view in ("host_flow","host_auth"):
                    path = root / f"seed{seed}" / mode / f"{stem}_{view}_b{budget}.parquet"
                    if not path.is_file():
                        raise FileNotFoundError(path)
                    data[(split,view)] = pd.read_parquet(path)
                    output["files"].append({"path": str(path), "sha256": sha256(path)})
            result = evaluate_frozen_filter(
                data[("validation","host_flow")], data[("validation","host_auth")],
                data[("test","host_flow")], data[("test","host_auth")],
                min_added=min_added, min_ppv=min_ppv, fpr_cap=fpr_cap)
            result.update({"seed": seed, "mode": mode})
            output["comparisons"].append(result)
    return output
