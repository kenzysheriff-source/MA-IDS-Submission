"""
Non-IID partitioning of the TRAIN split into simulated federated clients
(Part G / Section 9). These are experimental simulations of distributed,
non-IID data ownership — not actual enterprise network segments — and the
docstrings/log messages below say so explicitly to avoid overclaiming.

Only the training split is partitioned; validation/test remain global,
held-out sets used to evaluate the aggregated global model (Section 10).
"""
from __future__ import annotations

import numpy as np

from ma_ids.config.settings import Settings
from ma_ids.core.logging_setup import get_logger

log = get_logger("datasets.partitioning")


def _dirichlet_partition(y: np.ndarray, num_clients: int, alpha: float, seed: int,
                          min_samples_per_client: int) -> dict[int, np.ndarray]:
    """Label-skewed non-IID partition via a Dirichlet distribution per class.

    For each class, we draw a Dirichlet(alpha, ..., alpha) proportion
    vector over clients and split that class's indices accordingly. Lower
    alpha => more label skew (more non-IID); alpha -> infinity => close to IID.
    """
    rng = np.random.default_rng(seed)
    classes = np.unique(y)
    client_indices: dict[int, list[int]] = {c: [] for c in range(num_clients)}

    for cls in classes:
        cls_idx = np.where(y == cls)[0]
        rng.shuffle(cls_idx)
        proportions = rng.dirichlet(alpha=[alpha] * num_clients)
        # Convert proportions to cumulative split points.
        split_points = (np.cumsum(proportions) * len(cls_idx)).astype(int)[:-1]
        splits = np.split(cls_idx, split_points)
        for client_id, idx in enumerate(splits):
            client_indices[client_id].extend(idx.tolist())

    result = {cid: np.array(sorted(idx)) for cid, idx in client_indices.items()}
    _enforce_minimum(result, y, min_samples_per_client, rng)
    return result


def _controlled_label_skew_partition(y: np.ndarray, num_clients: int, seed: int,
                                      min_samples_per_client: int) -> dict[int, np.ndarray]:
    """Each client is assigned a dominant class (round-robin) plus a
    residual share of the other classes, giving reproducible, explicit
    skew rather than randomly sampled skew."""
    rng = np.random.default_rng(seed)
    classes = np.unique(y)
    client_indices: dict[int, list[int]] = {c: [] for c in range(num_clients)}

    for i, cls in enumerate(classes):
        cls_idx = np.where(y == cls)[0]
        rng.shuffle(cls_idx)
        dominant_client = i % num_clients
        # 70% of this class goes to its dominant client, remainder split evenly.
        dominant_count = int(0.7 * len(cls_idx))
        client_indices[dominant_client].extend(cls_idx[:dominant_count].tolist())
        remainder = cls_idx[dominant_count:]
        for j, idx in enumerate(remainder):
            client_indices[j % num_clients].append(int(idx))

    result = {cid: np.array(sorted(idx)) for cid, idx in client_indices.items()}
    _enforce_minimum(result, y, min_samples_per_client, rng)
    return result


def _iid_partition(y: np.ndarray, num_clients: int, seed: int) -> dict[int, np.ndarray]:
    rng = np.random.default_rng(seed)
    idx = np.arange(len(y))
    rng.shuffle(idx)
    splits = np.array_split(idx, num_clients)
    return {cid: np.array(sorted(s)) for cid, s in enumerate(splits)}


def _enforce_minimum(client_indices: dict[int, np.ndarray], y: np.ndarray,
                      min_samples: int, rng: np.random.Generator) -> None:
    """Fail loudly (Part S) rather than silently training a client on too
    little data if the configured skew is severe enough to starve a client."""
    starved = {cid: len(idx) for cid, idx in client_indices.items() if len(idx) < min_samples}
    if starved:
        log.error(
            "partition_starved_clients",
            event="partition_compatibility_issue",
            data={"starved_clients": starved, "min_samples_per_client": min_samples},
        )
        raise ValueError(
            f"Partitioning produced client(s) below "
            f"partitioning.min_samples_per_client={min_samples}: {starved}. "
            f"Increase alpha (less skew), reduce num_clients, or lower "
            f"min_samples_per_client deliberately in configuration."
        )


def partition_indices(y_train: np.ndarray, settings: Settings) -> dict[int, np.ndarray]:
    cfg = settings.partitioning
    if cfg.strategy == "dirichlet":
        result = _dirichlet_partition(y_train, cfg.num_clients, cfg.alpha, cfg.seed,
                                       cfg.min_samples_per_client)
    elif cfg.strategy == "controlled_label_skew":
        result = _controlled_label_skew_partition(y_train, cfg.num_clients, cfg.seed,
                                                    cfg.min_samples_per_client)
    elif cfg.strategy == "iid":
        result = _iid_partition(y_train, cfg.num_clients, cfg.seed)
    else:
        raise ValueError(f"Unknown partitioning.strategy: {cfg.strategy!r}")

    log.info(
        "partition_complete",
        event="partition_complete",
        data={
            "strategy": cfg.strategy,
            "num_clients": cfg.num_clients,
            "client_sizes": {cid: int(len(idx)) for cid, idx in result.items()},
        },
    )
    return result
