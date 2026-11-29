"""Frozen-weight LANL cross-view alert relay ON/OFF diagnostic.

Identical native host_flow predictions and original target labels are evaluated
with or without a prior-hour host_auth positive alert. The only treatment is
delivery of the message; models are never retrained. SAME-HOST two-view relay,
not cross-segment five-agent collaboration or adaptive FL.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest
from ma_ids.lanl_shared.paired_window_analysis import score, validate_frame


def sha256(path: Path) -> str:
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def frozen_relay(traffic: pd.DataFrame, auth: pd.DataFrame, *, lag_hours: int = 1) -> pd.DataFrame:
    """Freeze source/target predictions; relay only a prior-hour host auth alert."""
    if lag_hours < 1:
        raise ValueError("Messages must precede the decision by at least one hour")
    flow = validate_frame(traffic, "host_flow").rename(columns={"prediction": "off"}).copy()
    source = validate_frame(auth, "host_auth").rename(columns={"prediction": "source_alert"})
    source = source[["window", "entity", "segment", "source_alert"]].copy()
    source["window"] = source["window"] + lag_hours
    source = source.rename(columns={"segment": "source_segment"})
    linked = flow.merge(source, on=["window", "entity"], how="left",
                        validate="one_to_one", sort=False)
    if len(linked) != len(flow):
        raise ValueError("Cross-view join changed the original test cohort")
    matched = linked["source_alert"].notna()
    target_ids = linked.loc[matched, "segment"]
    origin_ids = linked.loc[matched, "source_segment"]
    target_numeric = pd.to_numeric(target_ids, errors="coerce")
    origin_numeric = pd.to_numeric(origin_ids, errors="coerce")
    if target_numeric.notna().all() and origin_numeric.notna().all():
        mismatch = (target_numeric.to_numpy() != origin_numeric.to_numpy()).any()
    else:
        mismatch = (target_ids.astype(str).to_numpy() != origin_ids.astype(str).to_numpy()).any()
    if mismatch:
        raise ValueError("Same host mapped to different segments; invalid source provenance")
    linked["message_received"] = (matched & (linked["source_alert"] == 1)).astype(np.int8)
    linked["on"] = (linked["off"].eq(1) | linked["message_received"].eq(1)).astype(np.int8)
    linked["source_available"] = matched.astype(np.int8)
    return linked[["window", "entity", "segment", "label", "off", "on",
                   "message_received", "source_available"]]


def evaluate_pair(frame: pd.DataFrame) -> dict:
    y = frame["label"].to_numpy(dtype=np.int8)
    on = frame["on"].to_numpy(dtype=np.int8)
    off = frame["off"].to_numpy(dtype=np.int8)
    plus = int(((y == 1) & (on == 1) & (off == 0)).sum())
    minus = int(((y == 1) & (on == 0) & (off == 1)).sum())
    on_correct = on == y
    off_correct = off == y
    correct_on_only = int((on_correct & ~off_correct).sum())
    correct_off_only = int((~on_correct & off_correct).sum())
    on_m = score(y, on)
    off_m = score(y, off)
    def delta(key):
        return on_m[key] - off_m[key] if on_m[key] is not None and off_m[key] is not None else None
    return {
        "n": int(len(frame)), "on": on_m, "off": off_m,
        "delta_detection_rate": delta("recall"),
        "delta_f1": delta("f1"), "delta_fpr": delta("fpr"),
        "message_received_rows": int(frame["message_received"].sum()),
        "source_available_rows": int(frame["source_available"].sum()),
        "positive_discordants_on_only": plus, "positive_discordants_off_only": minus,
        "positive_exact_mcnemar_p": float(binomtest(plus, plus + minus, .5).pvalue)
            if plus + minus else 1.0,
        "correctness_discordants_on_only": correct_on_only,
        "correctness_discordants_off_only": correct_off_only,
        "correctness_exact_mcnemar_p": float(binomtest(
            correct_on_only, correct_on_only + correct_off_only, .5).pvalue)
            if correct_on_only + correct_off_only else 1.0,
        "sample_detection_latency_delta_s": None,
        "why_latency_unavailable": "Hourly classified windows do not record actual message/detection latency.",
        "cross_segment_messages_verified": 0,
        "five_agent_collaboration_verified": False,
    }


def run(root: Path, *, seeds=(42, 43, 44), mode="federated", budget=100,
        lag_hours=1) -> dict:
    root = Path(root)
    if not (root / "report.json").is_file():
        raise FileNotFoundError(root / "report.json")
    original = json.loads((root / "report.json").read_text())
    if original.get("schema") != "maids_lanl_shared_run_v2":
        raise ValueError("Unsupported source report")
    protocol = original.get("protocol", {})
    if not protocol.get("paired_window_exports"):
        raise ValueError("Genuine native paired prediction exports required")
    if original.get("smoke_run"):
        raise ValueError("Cannot report smoke-run data as research evaluation")
    if mode not in ("federated", "local_only", "central_rf"):
        raise ValueError("Unsupported trained mode")
    if not set(seeds).issubset(protocol.get("seeds", [])):
        raise ValueError("Requested seed absent from source report")
    if budget not in protocol.get("alert_budgets_per_day", []):
        raise ValueError("Requested budget absent from source report")
    if lag_hours != 1:
        raise ValueError("Protocol v1 fixes the lag at one hour")
    output = {
        "schema": "maids_lanl_frozen_alert_relay_v1",
        "source_run": str(root),
        "source_report_sha256": sha256(root / "report.json"),
        "mode": mode, "seeds": list(seeds), "budget_per_day": budget,
        "lag_hours": lag_hours,
        "comparison": "same_frozen_traffic_outputs_with_prior_hour_auth_alert_ON_vs_OFF",
        "scope": "Exploratory SAME-HOST cross-view relay; not full five-agent/cross-segment EXP-5",
        "results": [], "source_files": [],
        "limitations": [
            "LANL host_auth is the native A2C view, not original GAT checkpoint.",
            "Both message views concern the same host; no cross-segment messaging demonstrated.",
            "Only message delivery changes; FL aggregation, RL policies and data are frozen.",
            "The OR rule can only preserve/increase recall and may increase false positives.",
            "No true per-event response latency, adaptive RL learning or privacy proof.",
            "Previously inspected test, same test events reused across multiple seeds.",
            "Unrelated original five datasets lack common authenticated incident identity."
        ]
    }
    for seed in seeds:
        frames = {}
        for view in ("host_flow", "host_auth"):
            path = root / f"seed{seed}" / mode / f"paired_windows_{view}_b{budget}.parquet"
            if not path.is_file():
                raise FileNotFoundError(path)
            frames[view] = pd.read_parquet(path)
            output["source_files"].append({"path": str(path), "sha256": sha256(path)})
        result = evaluate_pair(frozen_relay(frames["host_flow"], frames["host_auth"],
                                           lag_hours=lag_hours))
        result["seed"] = seed
        output["results"].append(result)
    return output
