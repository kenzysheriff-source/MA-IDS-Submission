"""
Centralized configuration for MA-IDS.

This module is the ONLY place allowed to read environment variables for
application parameters, and the ONLY place that parses config/*.yaml. Every
other module must receive its configuration through a `Settings` object
(usually via `get_settings()`), never via hardcoded literals or direct
`os.environ` access.

Design notes
------------
* YAML values of the form ``${ENV_VAR}`` or ``${ENV_VAR:default}`` are
  resolved against the process environment before the document is parsed,
  so secrets (dataset paths, API keys, customer connection details) never
  need to live in the repository.
* The object graph is validated with Pydantic, so a malformed or missing
  required field fails fast at startup rather than silently producing a
  half-configured system later (Part S — Safe Failure).
* `load_settings()` supports layered configuration: `config/default.yaml`
  is always loaded first, then an optional environment-specific file
  (e.g. `config/testing.yaml`) is deep-merged on top when
  `MA_IDS_ENV`/`environment` requests it, then an optional
  `MA_IDS_CONFIG` path is merged last for ad-hoc overrides (e.g. in tests).
"""
from __future__ import annotations

import os
import re
from functools import lru_cache
from pathlib import Path
from typing import Any, Optional, Literal

import yaml
from pydantic import BaseModel, Field, field_validator

_ENV_PATTERN = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(:([^}]*))?\}")

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = REPO_ROOT / "config" / "default.yaml"


def _resolve_env(value: Any) -> Any:
    """Recursively resolve ${ENV_VAR} / ${ENV_VAR:default} tokens.

    An unresolved reference with no default and no environment value
    resolves to an empty string rather than raising, so that Stage 1 can be
    imported/tested before dataset paths exist; downstream dataset loaders
    are responsible for failing loudly if a required path is still empty
    when actually used (see datasets/base.py).
    """
    if isinstance(value, str):
        def _sub(match: "re.Match[str]") -> str:
            var_name, _, default = match.groups()
            return os.environ.get(var_name, default if default is not None else "")

        return _ENV_PATTERN.sub(_sub, value)
    if isinstance(value, dict):
        return {k: _resolve_env(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_resolve_env(v) for v in value]
    return value


def _deep_merge(base: dict, override: dict) -> dict:
    merged = dict(base)
    for key, value in override.items():
        if key in merged and isinstance(merged[key], dict) and isinstance(value, dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def _read_yaml(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"Config file {path} must contain a mapping at the top level")
    return raw


# --------------------------------------------------------------------------
# Pydantic schema
# --------------------------------------------------------------------------

class PathsConfig(BaseModel):
    data_root: str
    checkpoint_root: str
    results_root: str
    log_root: str


class DatasetEntryNSLKDD(BaseModel):
    enabled: bool = True
    train_path: str = ""
    test_path: str = ""
    label_column: str = "label"
    binary_label: bool = True


class DatasetEntryCICIDS(BaseModel):
    enabled: bool = True
    data_path: str = ""
    label_column: str = "Label"
    binary_label: bool = True


class DatasetEntryUNSW(BaseModel):
    enabled: bool = True
    train_path: str = ""
    test_path: str = ""
    label_column: str = "label"
    binary_label: bool = True
    # Raw canonical UNSW-NB15 release: 4 headerless part files
    # (UNSW-NB15_1.csv..4.csv) plus a features CSV giving the 49 column
    # names/types. When raw_parts is non-empty, the adapter concatenates
    # these instead of reading train_path as a single headered file.
    raw_parts: list[str] = []
    features_path: str = ""
    # `train_path`/`test_path` (Format 2) double as the OFFICIAL UNSW-NB15
    # pre-split convenience release when both are set and `raw_parts` is
    # empty: `UNSW_NB15_training-set.csv` / `testing-set.csv` (~175k/~82k
    # rows, identifiers already stripped by the dataset authors). This is a
    # SEPARATE, smaller, rebalanced dataset from the raw 4-part release,
    # not a subset of it — see unsw_nb15.py's decision log. Precedence
    # (config-driven, not hardcoded): raw_parts, if set, always wins — the
    # two UNSW-NB15 configurations are meant to be run and reported as two
    # distinct experiments (different MA_IDS_CONFIG override files), never
    # silently blended into one.


class DatasetsConfig(BaseModel):
    nsl_kdd: DatasetEntryNSLKDD
    cicids2018: DatasetEntryCICIDS
    unsw_nb15: DatasetEntryUNSW


class SplitConfig(BaseModel):
    train_fraction: float = 0.7
    validation_fraction: float = 0.15
    test_fraction: float = 0.15
    random_seed: int = 42
    stratify: bool = True

    @field_validator("test_fraction")
    @classmethod
    def _fractions_sum_to_one(cls, v: float, info) -> float:
        train = info.data.get("train_fraction", 0.0)
        val = info.data.get("validation_fraction", 0.0)
        total = train + val + v
        if abs(total - 1.0) > 1e-6:
            raise ValueError(
                f"split.train_fraction + validation_fraction + test_fraction "
                f"must sum to 1.0, got {total}"
            )
        return v


class PartitioningConfig(BaseModel):
    strategy: str = "dirichlet"
    alpha: float = 0.5
    num_clients: int = 5
    seed: int = 42
    min_samples_per_client: int = 20

    @field_validator("strategy")
    @classmethod
    def _valid_strategy(cls, v: str) -> str:
        allowed = {"dirichlet", "controlled_label_skew", "iid"}
        if v not in allowed:
            raise ValueError(f"partitioning.strategy must be one of {allowed}, got {v!r}")
        return v


class PreprocessingConfig(BaseModel):
    drop_duplicates: bool = True
    missing_value_strategy: str = "median"
    categorical_encoding: str = "onehot"
    numerical_scaling: str = "standard"
    max_onehot_cardinality: int = 50


class AgentHyperparams(BaseModel):
    """Generic bag of agent hyperparameters.

    Kept intentionally permissive (extra='allow') because the five agents
    have heterogeneous hyperparameter sets (DQN vs PPO vs SAC vs GAT+A3C);
    the algorithm name plus per-agent config in YAML is the single source
    of truth rather than five hardcoded Python dataclasses.
    """
    model_config = {"extra": "allow"}
    algorithm: str


class AgentsConfig(BaseModel):
    traffic_monitor: AgentHyperparams
    file_integrity: AgentHyperparams
    behavior_analyst: AgentHyperparams
    privilege_escalation: AgentHyperparams
    lateral_movement: AgentHyperparams


class RewardConfig(BaseModel):
    true_positive: float
    false_positive: float
    false_negative: float
    true_negative: float

    @field_validator("false_negative")
    @classmethod
    def _fn_worse_than_fp(cls, v: float, info) -> float:
        fp = info.data.get("false_positive")
        if fp is not None and v > fp:
            raise ValueError(
                "reward.false_negative must be <= reward.false_positive "
                "(false negatives must carry a larger negative consequence)"
            )
        return v


class RewardSensitivityConfig(BaseModel):
    fp_penalties: list[float] = Field(
        default_factory=lambda: [0.75, 1.0, 1.5]
    )
    results_subdir: str = "reward_sensitivity"

    @field_validator("fp_penalties")
    @classmethod
    def validate_fp_penalties(cls, values: list[float]) -> list[float]:
        if not values:
            raise ValueError("fp_penalties cannot be empty")

        if any(value <= 0 for value in values):
            raise ValueError("All false-positive penalties must be positive")

        if len(set(values)) != len(values):
            raise ValueError("Duplicate false-positive penalties are not allowed")

        return values

class TrainingConfig(BaseModel):
    eval_interval: int = Field(default=1000, gt=0)
    max_dense_gb: float = Field(default=1.0, gt=0)
    eval_chunk_size: int = Field(default=4096, gt=0)
    episode_length: int = Field(default=1000, gt=0)
    torch_threads: int = Field(default=1, ge=1)
    keep_best_checkpoint: bool = True
    best_checkpoint_metric: Literal[
        "f1", "accuracy", "precision", "recall",
        "false_positive_rate"
    ] = "f1"

class FederatedConfig(BaseModel):
    weighting: Literal["n_samples", "uniform"] = "n_samples"
    algorithm: str = "FedAvg"
    num_rounds: int = 20
    local_epochs: int = 1
    clients_per_round: int = 5
    min_clients: int = 2


class PrivacyConfig(BaseModel):
    enabled: bool = True
    target_epsilon: float = 1.0
    delta: float = 1e-5
    clipping_norm: float = 1.0
    noise_multiplier: float = 1.1
    sampling_rate: float = 0.05


class CollaborationConfig(BaseModel):
    enabled: bool = True
    correlation_window_seconds: int = 300


class ThreatHuntingConfig(BaseModel):
    enabled: bool = True
    source: str = "CUSTOMER_TRAFFIC_SOURCE"
    mock_mode: bool = True
    poll_interval_seconds: int = 60


class LoggingConfig(BaseModel):
    level: str = "INFO"
    json_format: bool = True
    log_to_file: bool = True


class ApiConfig(BaseModel):
    host: str = "0.0.0.0"
    port: int = 8000


class Settings(BaseModel):
    environment: str = "development"
    paths: PathsConfig
    datasets: DatasetsConfig
    split: SplitConfig
    partitioning: PartitioningConfig
    preprocessing: PreprocessingConfig
    agents: AgentsConfig
    reward: RewardConfig
    reward_sensitivity: RewardSensitivityConfig = Field(default_factory=RewardSensitivityConfig)
    federated: FederatedConfig
    training: TrainingConfig = Field(default_factory=TrainingConfig)
    privacy: PrivacyConfig
    collaboration: CollaborationConfig
    threat_hunting: ThreatHuntingConfig
    logging: LoggingConfig
    api: ApiConfig

    def ensure_runtime_dirs(self) -> None:
        for p in (self.paths.data_root, self.paths.checkpoint_root,
                  self.paths.results_root, self.paths.log_root):
            Path(p).mkdir(parents=True, exist_ok=True)


def load_settings(extra_config_path: Optional[str] = None) -> Settings:
    """Load layered YAML configuration into a validated Settings object.

    Layer order (later overrides earlier):
      1. config/default.yaml
      2. config/<MA_IDS_ENV>.yaml, if that file exists
      3. `extra_config_path` argument, if given
      4. $MA_IDS_CONFIG, if set and no explicit extra_config_path was given
    """
    merged = _read_yaml(DEFAULT_CONFIG_PATH)

    env_name = os.environ.get("MA_IDS_ENV")
    if env_name:
        env_path = REPO_ROOT / "config" / f"{env_name}.yaml"
        if env_path.exists():
            merged = _deep_merge(merged, _read_yaml(env_path))

    override_path = extra_config_path or os.environ.get("MA_IDS_CONFIG")
    if override_path:
        override_file = Path(override_path)
        if not override_file.exists():
            raise FileNotFoundError(f"MA_IDS_CONFIG override not found: {override_file}")
        merged = _deep_merge(merged, _read_yaml(override_file))

    resolved = _resolve_env(merged)
    return Settings(**resolved)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Cached process-wide Settings singleton.

    Cached because config is treated as immutable for the lifetime of a
    process (a new process/run should be used to pick up config changes,
    keeping experiment configuration reproducible — see Part V).
    """
    return load_settings()
