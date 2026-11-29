"""Run five selected frozen MA-IDS RL specialists on source-native reference data.

This is a real end-to-end inference smoke test, NOT a shared-incident experiment.
Training labels are never passed into predictors. Every output retains dataset
provenance; unrelated datasets are never fused. No checkpoints are altered.

Run from the MA-IDS project root:
    python scripts/run_ma_ids_all_five_native_v2.py --output results/inference/five_selected_rl_native_v2

Record selection (--sampling): `random` (default) draws --max-records rows
uniformly without replacement from each agent's whole evaluation partition,
seeded by --sample-seed and the agent's position; `head` reproduces the legacy
first-N slice, which covers only the start of each file and is not a
representative sample of agent behaviour.

Dependencies are the project's existing requirements and its trained artifacts.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import traceback
from datetime import datetime, timezone
from pathlib import Path

AGENTS = (
    "traffic_monitor", "behavior_analyst", "privilege_escalation",
    "file_integrity", "lateral_movement",
)


SAMPLING_MODES = ("random", "head")


def agent_rng(cfg, agent, salt=0):
    """Independent, reproducible generator per agent (and per sub-pool via salt)."""
    import numpy as np
    return np.random.default_rng(np.random.SeedSequence([cfg["sample_seed"], AGENTS.index(agent), salt]))


def pick(total, limit, cfg, agent, salt=0):
    """Sorted row positions to score: seeded uniform sample, or legacy first-N."""
    import numpy as np
    k = min(int(limit), int(total))
    if k <= 0:
        return np.arange(0)
    mode = cfg.get("sampling", "head")
    if mode == "head":
        return np.arange(k)
    if mode != "random":
        raise ValueError(f"Unknown sampling mode {mode!r}")
    return np.sort(agent_rng(cfg, agent, salt).choice(int(total), k, replace=False))


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def put(out, *, agent, dataset, event, decision, score, score_kind, model,
        timestamp=None, source=None, threshold=None, split=None):
    # No implicit event alignment across datasets; no fictional timestamps.
    if type(decision) is not int or decision not in (0, 1):
        raise ValueError("Invalid binary prediction")
    if score is not None and not math.isfinite(float(score)):
        raise ValueError("Nonfinite model score")
    record = {
        "site_id": "reference_site", "dataset_id": dataset,
        "event_id": str(event), "agent": agent,
        "decision": decision, "score": float(score) if score is not None else None,
        "score_kind": score_kind, "model": model, "timestamp": timestamp,
        "threshold": threshold, "source": source, "split": split,
        "verified_event_alignment": False, "ground_truth_used_in_inference": False,
    }
    out.write(json.dumps(record, ensure_ascii=False) + "\n")
    return decision


def agent1(out, limit, cfg):
    import numpy as np
    import torch
    from scipy import sparse
    from stable_baselines3 import DQN
    from ma_ids.config.settings import load_settings
    from ma_ids.datasets.unsw_nb15 import UNSWNB15Adapter

    checkpoint = Path(cfg["agent1_checkpoint"])
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    settings = load_settings()
    if settings.datasets.unsw_nb15.raw_parts:
        raise ValueError("UNSW official split required; local config selects raw_parts")
    bundle = UNSWNB15Adapter(settings).build()
    rows = pick(bundle.X_test.shape[0], limit, cfg, "traffic_monitor")
    X = bundle.X_test[rows]
    n = int(X.shape[0])
    if n == 0:
        raise ValueError("Agent1 official test matrix is empty")
    model = DQN.load(str(checkpoint), device="cpu")
    if tuple(model.observation_space.shape) != (X.shape[1],):
        raise ValueError(f"Agent1 feature mismatch: X={X.shape[1]}, checkpoint={model.observation_space.shape}")
    model.policy.set_training_mode(False)
    alerts = 0
    with torch.no_grad():
        for start in range(0, n, 1024):
            batch = X[start:start + 1024]
            if sparse.issparse(batch):
                batch = batch.toarray()
            tensor = torch.as_tensor(np.asarray(batch, dtype=np.float32), device=model.device)
            q = model.policy.q_net(tensor).detach().cpu().numpy()
            if q.ndim != 2 or q.shape[1] != 2 or not np.isfinite(q).all():
                raise ValueError("Agent1 produced invalid Q-values")
            for i in range(len(q)):
                decision = int(q[i].argmax())
                alerts += put(out, agent="traffic_monitor", dataset="unsw_nb15_official",
                    event=f"official_test_row:{int(rows[start+i])}", decision=decision,
                    score=float(q[i,1]-q[i,0]), score_kind="q_flag_minus_q_allow",
                    model=str(checkpoint), split="official_test", source="UNSW-NB15")
    return n, alerts, "frozen_UNSW_DQN"


def agent2(out, limit, cfg):
    """Original CERT PPO with original train-only fitted scaler and frozen threshold."""
    import numpy as np
    import pandas as pd
    from sklearn.preprocessing import RobustScaler
    from stable_baselines3 import PPO
    from scripts.train_agent2_cert_ppo import FEATURES, features, scores

    source = Path(cfg['agent2_input'])
    report_path = Path(cfg['agent2_validation_report'])
    checkpoint = Path(cfg['agent2_checkpoint'])
    for file in (source, report_path, checkpoint):
        if not file.is_file():
            raise FileNotFoundError(file)
    record = json.loads(report_path.read_text(encoding='utf-8'))
    selected = str(record['selected_steps'])
    saved = record['checkpoints'][selected]
    if selected != '50000' or checkpoint.resolve() != Path(saved['checkpoint']).resolve():
        raise ValueError('A2 checkpoint does not match original validation-selected policy')
    threshold = float(saved['validation']['threshold'])

    df = pd.read_csv(source)
    df['day'] = pd.to_datetime(df['day'])
    days = np.sort(df['day'].unique())
    train_end = days[int(len(days) * 0.60)]
    val_end = days[int(len(days) * 0.80)]
    train = df[df['day'] < train_end]
    background = train[train['label_status'] == 'unlabeled_background']
    if background.empty:
        raise ValueError('A2 no training background rows to fit RobustScaler')
    scaler = RobustScaler().fit(features(background))
    # Limit controls how many actual test windows are evaluated; test labels are never scored as features.
    partition = df[df['day'] >= val_end]
    test = partition.iloc[pick(len(partition), limit, cfg, 'behavior_analyst')]
    if test.empty:
        raise ValueError('A2 CERT test partition empty')
    X = scaler.transform(features(test)).astype(np.float32)
    if not np.isfinite(X).all():
        raise ValueError('A2 nonfinite model input')
    model = PPO.load(str(checkpoint), device='cpu')
    if tuple(model.observation_space.shape) != (len(FEATURES),):
        raise ValueError('A2 PPO observation dimension mismatch')
    probabilities = scores(model, X)
    if len(probabilities) != len(test) or not np.isfinite(probabilities).all():
        raise ValueError('A2 invalid PPO probabilities')
    alerts = 0
    for index, (day, prob) in enumerate(zip(test['day'], probabilities)):
        # There is no original source-event identifier in this window-level test.
        # This reference-row identity must not be joined to a different dataset.
        alerts += put(out, agent='behavior_analyst', dataset='cert_r4_2',
            event=f'cert_test_row:{test.index[index]}',
            decision=int(float(prob) >= threshold), score=float(prob),
            score_kind='ppo_alert_action_probability', model=str(checkpoint),
            timestamp=None, threshold=threshold, source=str(source),
            split='chronological_test_exploratory')
    return len(test), alerts, 'frozen_CERT_PPO_50000'


def agent3(out, limit, cfg):
    from ma_ids.integration.agent3_detector import detect_trace, load_detector
    base = Path(cfg["agent3_root"])
    normal = base / "Validation_Data_Master"
    attack = base / "Attack_Data_Master"
    if not normal.is_dir() or not attack.is_dir():
        raise FileNotFoundError("ADFA-LD reference trace directories missing")
    # Mix unlabelled-to-inference reference traces from separate capture groups.
    # Selection is for a smoke test; no claim of an independent test split.
    half = max(limit // 2, 1)
    normal_all = sorted(normal.rglob("*.txt"))
    attack_all = sorted(attack.rglob("*.txt"))
    normal_paths = [normal_all[i] for i in pick(len(normal_all), half, cfg, "privilege_escalation", 1)]
    attack_paths = [attack_all[i] for i in pick(len(attack_all), half, cfg, "privilege_escalation", 2)]
    paths = (normal_paths + attack_paths)[:limit]
    if not paths:
        raise ValueError("No ADFA-LD trace files available")
    vocab, scaler, model, threshold = load_detector()
    count = alerts = short = 0
    for path in paths:
        result = detect_trace(path, vocab, scaler, model, threshold)
        if result["status"] != "scored":
            short += 1
            continue
        count += 1
        alerts += put(out, agent="privilege_escalation", dataset="adfa_ld",
            event=f"trace:{path.relative_to(base).as_posix()}",
            decision=int(result["alert"]), score=float(result["raw_score"]),
            score_kind="sac_deterministic_action_max_window", model="ADFA_ngram_SAC_seed3",
            threshold=float(threshold), source=str(path), split="reference_traces_not_independent_test")
    if count == 0:
        raise ValueError(f"All {short} ADFA traces had insufficient syscall windows")
    return count, alerts, "frozen_ADFA_SAC"


def agent4(out, limit, cfg):
    import numpy as np
    from ma_ids.agents.file_integrity.detector import SilradDQNInference
    data = Path(cfg["agent4_data"])
    checkpoint = Path(cfg["agent4_checkpoint"])
    calibration = Path(cfg["agent4_calibration"])
    for p in (data, checkpoint, calibration):
        if not p.is_file():
            raise FileNotFoundError(p)
    with np.load(data, allow_pickle=False) as npz:
        key = "X_test_overlap_excluded" if "X_test_overlap_excluded" in npz else "X_test"
        full = npz[key]
        rows = pick(len(full), limit, cfg, "file_integrity")
        X = np.asarray(full[rows], dtype=np.float32)
    if X.ndim != 2 or X.shape[1] != 35 or not np.isfinite(X).all():
        raise ValueError("Agent4 expected 35 finite processed SILRAD features")
    if not len(X):
        raise ValueError("Agent4 SILRAD evaluation matrix is empty")
    model = SilradDQNInference(str(checkpoint), str(calibration))
    alerts = 0
    for i, features in enumerate(X):
        result = model.predict(features)
        decision = int(result["decision"])
        if decision != int(result["score"] >= result["threshold"]):
            raise ValueError("Agent4 score/decision mismatch")
        alerts += put(out, agent="file_integrity", dataset="silrad",
            event=f"{key}:{int(rows[i])}", decision=decision, score=float(result["score"]),
            score_kind=result["score_kind"], model=str(checkpoint),
            threshold=float(result["threshold"]), split=key, source=str(data))
    return len(X), alerts, "frozen_SILRAD_DQN"


def select_lanl_rows(source, limit, cfg, columns, days=(22, 57), chunksize=20000):
    """Feature chunks and physical CSV row numbers of the held-out LANL days,
    chosen by pick() over the eligible rows (pass 1 reads the day column only)."""
    import numpy as np
    import pandas as pd
    wanted = None
    if cfg.get("sampling", "head") != "head":
        eligible = 0
        for part in pd.read_csv(source, chunksize=max(chunksize, 1), usecols=['day']):
            eligible += int(pd.to_numeric(part['day'], errors='raise').between(*days).sum())
        wanted = set(pick(eligible, limit, cfg, 'lateral_movement').tolist())
    chunks, indexes = [], []
    offset = seen = 0
    for part in pd.read_csv(source, chunksize=chunksize):
        if not set(columns).issubset(part.columns) or 'day' not in part:
            raise ValueError('A5 missing native feature/day columns')
        positions = np.flatnonzero(pd.to_numeric(part['day'], errors='raise').between(*days).to_numpy())
        if wanted is None:
            take = positions[:max(limit - len(indexes), 0)]
        else:
            take = positions[np.isin(np.arange(seen, seen + len(positions)), list(wanted))]
        seen += len(positions)
        if len(take):
            chunks.append(part.iloc[take][columns].to_numpy(dtype=np.float32))
            indexes.extend(int(offset + i) for i in take)
        offset += len(part)
        if len(indexes) >= limit:
            break
    return chunks, indexes


def agent5(out, limit, cfg, workdir):
    """Precomputed 44-feature GAT-conditioned actor-critic, test days 22..57 only."""
    import numpy as np
    import torch
    from scripts.train_lanl_a3c import Agent5ActorCritic, FEATURE_COLUMNS
    from scripts.train_lanl_a3c_v3 import transform, score_model

    source = Path(cfg['agent5_input'])
    directory = Path(cfg['agent5_model_dir'])
    for path in (source, directory / 'a3c_model.pt', directory / 'feature_scaler.npz',
                 directory / 'training_manifest.json'):
        if not path.is_file():
            raise FileNotFoundError(path)
    manifest = json.loads((directory / 'training_manifest.json').read_text(encoding='utf-8'))
    if manifest['training_days'] != [8, 13] or manifest['validation_days'] != [14, 21]:
        raise ValueError('A5 saved validation split differs from v3')
    threshold = float(manifest['best_validation']['threshold'])
    with np.load(directory / 'feature_scaler.npz', allow_pickle=False) as scaler:
        center, scale = scaler['center'], scaler['scale']
        names = scaler['features'].tolist()
    if names != list(FEATURE_COLUMNS):
        raise ValueError('A5 scaler feature order mismatch')

    # Chunk through original input to retain physical CSV row numbers without
    # loading the full LANL feature table; never use labels during inference.
    chunks, indexes = select_lanl_rows(source, limit, cfg, list(FEATURE_COLUMNS))
    if not chunks:
        raise ValueError('A5 no native held-out observations')
    X = np.concatenate(chunks)
    if not np.isfinite(X).all():
        raise ValueError('A5 nonfinite native GAT features')
    policy = Agent5ActorCritic()
    policy.load_state_dict(torch.load(directory/'a3c_model.pt', map_location='cpu',
                                      weights_only=True), strict=True)
    policy.eval()
    probabilities = score_model(policy, transform(X, center, scale))
    if len(probabilities) != len(indexes) or not np.isfinite(probabilities).all():
        raise ValueError('A5 score count/finite mismatch')
    alerts = 0
    for row_number, prob in zip(indexes, probabilities):
        alerts += put(out, agent='lateral_movement', dataset='lanl_agent5_v1',
            event=f'lanl_csv_row:{row_number}', decision=int(float(prob) >= threshold),
            score=float(prob), score_kind='actor_critic_alert_probability',
            model=str(directory/'a3c_model.pt'), timestamp=None, threshold=threshold,
            split='test_days_22_57_exploratory', source=str(source))
    return len(indexes), alerts, 'frozen_LANL_GAT_actor_critic_v3'


RUNNERS = {
    "traffic_monitor": agent1,
    "behavior_analyst": agent2,
    "privilege_escalation": agent3,
    "file_integrity": agent4,
    "lateral_movement": agent5,
}

DEFAULTS = {
    "agent1_checkpoint": "checkpoints/unsw_nb15_official/traffic_monitor/seed4.zip",
    "agent2_input": "data/cert_behavior_v1/behavior_windows.csv",
    "agent2_checkpoint": "results/agent2_cert_ppo_pilot_v1/ppo_50000.zip",
    "agent2_validation_report": "results/agent2_cert_ppo_pilot_v1/validation_results.json",
    "agent3_root": "data/ADFA-LD/ADFA-LD",
    "agent4_data": "data/silrad_processed_v1/file_focused.npz",
    "agent4_checkpoint": "results/silrad_dqn_file_v1/best_checkpoint.zip",
    "agent4_calibration": "results/silrad_dqn_file_v1/best_checkpoint.calibration.json",
    "agent5_input": "data/lanl_agent5_v1/a3c_observations.csv",
    "agent5_model_dir": "results/lanl_agent5_a3c_v3",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-records", type=int, default=500,
                        help="Maximum real predictions to export per agent (default 500)")
    parser.add_argument("--sampling", choices=SAMPLING_MODES, default="random",
                        help="random (seeded, whole partition; default) or head (legacy first-N)")
    parser.add_argument("--sample-seed", type=int, default=42,
                        help="Seed for --sampling random (recorded in summary.json)")
    parser.add_argument("--routing-dir", type=Path,
                        help="Optional input coordinator output; included for provenance only, never fused")
    parser.add_argument("--paths-json", type=Path,
                        help="Optional JSON overrides for DEFAULTS (for existing trained reference artifacts)")
    args = parser.parse_args()
    if args.max_records < 1:
        parser.error("--max-records must be >= 1")
    if args.output.exists():
        raise FileExistsError(f"Refusing to overwrite {args.output}")
    cfg = DEFAULTS.copy()
    if args.paths_json:
        override = json.loads(args.paths_json.read_text(encoding="utf-8"))
        if not isinstance(override, dict) or set(override) - set(cfg):
            raise ValueError("Unknown path overrides")
        cfg.update(override)
    cfg["sampling"], cfg["sample_seed"] = args.sampling, args.sample_seed
    routing_summary = None
    if args.routing_dir:
        routing_report = args.routing_dir / "routing_report.json"
        routing_summary = json.loads(routing_report.read_text(encoding="utf-8"))
        if routing_summary.get("input_coordination_executed") is not True:
            raise ValueError("Input routing report does not show completed ingestion")
    args.output.mkdir(parents=True)
    report = {
        "experiment": "MA_IDS_five_selected_rl_native_reference_inference_v2",
        "run_at_utc": datetime.now(timezone.utc).isoformat(),
        "max_records_per_agent": args.max_records,
        "sampling": args.sampling,
        "sample_seed": args.sample_seed if args.sampling == "random" else None,
        "agents": {},
        "dataset_id": None,
        "input_routing_context": {
            "dataset_id": routing_summary.get("dataset_id"),
            "normalized_events": routing_summary.get("counts", {}).get("normalized_events"),
            "routed_candidates": routing_summary.get("routed_candidates"),
            "native_predictions_attributed_to_routed_data": 0,
        } if routing_summary else None,
        "cross_dataset_correlation_performed": False,
        "collaboration_on_off_evaluated": False,
        "incident_decisions": 0,
        "all_five_on_same_incident": False,
        "models_retrained": False,
        "ground_truth_used_for_inference": False,
        "limitations": [
            "Each specialist uses its own original trained-compatible reference dataset.",
            "This is not RussellMitchell five-agent inference or a multi-agent shared-incident test.",
            "Agent 3 reference samples are not a clean test split; A2 and A5 test partitions have been inspected previously.",
            "A5 consumes precomputed GAT-derived embeddings; this is not end-to-end graph reconstruction.",
            "No incident fusion or valid cross-dataset detection metrics are calculated.",
        ],
    }
    print("=== MA-IDS FIVE SELECTED RL NATIVE MODELS ===", flush=True)
    for agent, runner in RUNNERS.items():
        target = args.output / f"{agent}.jsonl"
        print(f"START {agent}", flush=True)
        try:
            with target.open("x", encoding="utf-8") as f:
                if agent == "lateral_movement":
                    n, alerts, model = runner(f, args.max_records, cfg, args.output)
                else:
                    n, alerts, model = runner(f, args.max_records, cfg)
            report["agents"][agent] = {
                "status": "scored", "predictions": n, "alerts": alerts,
                "model": model, "evidence_file": str(target),
            }
        except Exception as exc:
            report["agents"][agent] = {
                "status": "error", "predictions": 0, "alerts": 0,
                "error": f"{type(exc).__name__}: {exc}",
                "error_traceback_file": str(args.output / f"{agent}_error.txt"),
            }
            (args.output / f"{agent}_error.txt").write_text(traceback.format_exc(), encoding="utf-8")
            # Remove any partial output, so it cannot be mistaken for a valid result.
            target.unlink(missing_ok=True)
        r = report["agents"][agent]
        print(f"{agent:24} {r['status']:7} scored={r['predictions']:>5} alerts={r['alerts']:>5}", flush=True)
        if r["status"] == "error":
            print("  " + r["error"], flush=True)
    report["successful_agents"] = sum(s["status"] == "scored" for s in report["agents"].values())
    report["total_real_predictions"] = sum(s["predictions"] for s in report["agents"].values())
    (args.output / "summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("REPORT:", args.output / "summary.json", flush=True)
    print("WARNING: Original reference datasets are distinct; no shared incident can be inferred.", flush=True)


if __name__ == "__main__":
    main()
