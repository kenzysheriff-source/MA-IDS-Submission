"""Verified federated checkpoint loading. No inference is performed."""

import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
MANIFEST = ROOT / "config/federated/five_agent_inference_manifest_v1.json"

MODEL_CLASSES = {
    "traffic_monitor": ("DQN", 192),
    "behavior_analyst": ("PPO", 192),
    "privilege_escalation": ("SAC", 384),
    "file_integrity": ("DQN", 35),
    "lateral_movement": ("InductiveHostGAT", 4),
}


def load_federated_checkpoint(agent):
    if agent not in MODEL_CLASSES:
        raise ValueError(f"Unknown specialist: {agent}")

    manifest = json.loads(MANIFEST.read_text())
    if (
        manifest.get("schema_version") != 1
        or manifest.get("model_family") != "federated"
        or manifest.get("deployment") != "research_simulation"
    ):
        raise ValueError("Invalid federated manifest")

    entry = manifest["agents"][agent]
    algorithm, dimensions = MODEL_CLASSES[agent]

    if (
        entry.get("algorithm") != algorithm
        or entry.get("features") != dimensions
    ):
        raise ValueError("Checkpoint contract mismatch")

    relative = Path(entry["checkpoint"])
    if relative.is_absolute():
        raise ValueError("Absolute checkpoint path prohibited")

    path = (ROOT / relative).resolve()
    if not path.is_relative_to(ROOT.resolve()):
        raise ValueError("Checkpoint path escapes project")

    with path.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()

    if digest != entry["sha256"]:
        raise ValueError(f"CHECKPOINT_HASH_MISMATCH: {agent}")

    if algorithm == "InductiveHostGAT":
        import torch
        from scripts.train_lanl_gat import InductiveHostGAT

        model = InductiveHostGAT()
        state = torch.load(path, map_location="cpu", weights_only=True)
        model.load_state_dict(state, strict=True)
        model.eval()
    else:
        from stable_baselines3 import DQN, PPO, SAC

        cls = {"DQN": DQN, "PPO": PPO, "SAC": SAC}[algorithm]
        model = cls.load(str(path), device="cpu")

        if tuple(model.observation_space.shape) != (dimensions,):
            raise ValueError("Observation dimension mismatch")

    return {
        "agent": agent,
        "algorithm": algorithm,
        "input_dimensions": dimensions,
        "checkpoint": str(path),
        "sha256": digest,
        "model": model,
        "inference_ready": False,
        "reason": "Native preprocessing and feature ordering not verified",
    }


def validate_native_observation(values, *, expected_dimensions):
    """Validate supplied measurements; never construct missing features."""
    array = np.asarray(values)

    if (
        array.ndim != 2
        or array.shape[0] == 0
        or array.shape[1] != expected_dimensions
    ):
        raise ValueError("NATIVE_FEATURE_DIMENSION_MISMATCH")

    if not np.issubdtype(array.dtype, np.number):
        raise ValueError("NONNUMERIC_NATIVE_OBSERVATION")

    if not np.isfinite(array).all():
        raise ValueError("MISSING_OR_NONFINITE_NATIVE_OBSERVATION")

    return array.astype(np.float32, copy=False)
