"""Federated averaging (FedAvg) of model parameters.

Pure NumPy, no training code: it takes the parameter lists that
`DetectionAgent.get_parameters()` returns from several clients and
produces one averaged list for `set_parameters()`.

Only clients that run the SAME agent type may be averaged together
(Traffic Monitor with Traffic Monitor, Behaviour Analyst with Behaviour
Analyst): the parameter lists must match in length and in every shape.
"""
from __future__ import annotations

from typing import Sequence

import numpy as np

Params = list[np.ndarray]


def fedavg(client_params: Sequence[Params], weights: Sequence[float]) -> Params:
    """Weighted average of several clients' parameter lists.

    result[i] = sum_k w_k * client_params[k][i] / sum_k w_k

    The inputs are never modified. The average is computed in float64 and
    returned in each array's original dtype.
    """
    if len(client_params) == 0:
        raise ValueError("fedavg needs at least one client")
    if len(client_params) != len(weights):
        raise ValueError(
            f"got {len(client_params)} parameter lists but {len(weights)} weights")
    w = np.asarray(weights, dtype=np.float64)
    if not np.all(np.isfinite(w)) or np.any(w < 0) or w.sum() <= 0:
        raise ValueError("weights must be finite, non-negative and sum to more than 0")
    w = w / w.sum()

    first = client_params[0]
    for k, params in enumerate(client_params):
        if len(params) != len(first):
            raise ValueError(
                f"client {k} has {len(params)} parameter arrays, expected {len(first)}")
        for i, (a, b) in enumerate(zip(params, first)):
            if np.shape(a) != np.shape(b):
                raise ValueError(
                    f"client {k} parameter {i} has shape {np.shape(a)}, expected {np.shape(b)}")

    averaged: Params = []
    for i, ref in enumerate(first):
        acc = np.zeros(np.shape(ref), dtype=np.float64)
        for k, params in enumerate(client_params):
            acc += w[k] * np.asarray(params[i], dtype=np.float64)
        averaged.append(acc.astype(np.asarray(ref).dtype))
    return averaged