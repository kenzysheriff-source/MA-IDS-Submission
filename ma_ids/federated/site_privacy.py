"""Conservative site-level Gaussian mechanism for federated model updates.

Threat model: protect any ONE participating site's bounded model update
against an observer of model aggregates, under replacement adjacency.
Untrusted coordinator does not see individual updates when Flower SecAgg+
protocol runs; the DP guarantee additionally applies to aggregate releases.
No record-level or physical-host isolation guarantee is claimed.
"""
from __future__ import annotations
import math
import secrets
import numpy as np


def epsilon_upper_bound(rounds: int, sigma: float, delta: float) -> float:
    """Integer-order RDP bound for composed Gaussian mechanisms.

    Sensitivity is 2*clip_norm (site replacement) and the released SUM of
    site updates carries Gaussian noise of std sigma*2*clip_norm. This holds
    for privatize_update(num_clients=1) (every site adds the full noise, so
    at least one full Gaussian remains even if the others are known) and for
    privatize_update(num_clients=n) under SecAgg+ with honest sites (n
    shares of std sigma*2*clip_norm/sqrt(n) sum to the full noise).
    """
    if rounds < 1 or sigma <= 0 or not (0 < delta < 1):
        raise ValueError('Invalid Gaussian DP accountant parameters')
    return min(rounds * alpha / (2 * sigma * sigma)
               + math.log(1 / delta) / (alpha - 1)
               for alpha in range(2, 4097))


def noise_std(clip_norm: float, sigma: float, num_clients: int = 1) -> float:
    """Per-site Gaussian std; num_clients>1 splits the noise across SecAgg+ shares."""
    if num_clients < 1:
        raise ValueError('num_clients must be positive')
    return sigma * 2.0 * clip_norm / math.sqrt(num_clients)


def secagg_clipping_range(global_parameters: list, *, clip_norm: float,
                          sigma: float, num_clients: int = 1,
                          tail_sigmas: float = 6.0) -> float:
    """SecAgg+ clipping_range that does not truncate privatized parameters.

    Flower's SecAggPlusWorkflow clips every transmitted value to
    [-clipping_range, clipping_range] (default 8.0) before quantization.
    Sites send global + clipped delta + noise, so the bound is the largest
    global weight plus the clip norm plus tail_sigmas noise deviations.
    Truncation would bias the aggregate and break the Gaussian mechanism.
    """
    largest = max((float(np.max(np.abs(np.asarray(p)))) for p in global_parameters
                   if np.asarray(p).size), default=0.0)
    return largest + clip_norm + tail_sigmas * noise_std(clip_norm, sigma, num_clients)


def _clipped_deltas(local: list, global_parameters: list,
                    clip_norm: float) -> list[np.ndarray]:
    """Per-tensor deltas scaled so their joint L2 norm is at most clip_norm."""
    if not (math.isfinite(clip_norm) and clip_norm > 0):
        raise ValueError('Clipping norm must be positive and finite')
    if len(local) != len(global_parameters) or not local:
        raise ValueError('Parameter count mismatch')
    deltas = []
    for current, baseline in zip(local, global_parameters):
        a, b = np.asarray(current), np.asarray(baseline)
        if a.shape != b.shape or a.dtype.kind != 'f' or b.dtype.kind != 'f':
            raise ValueError('Invalid parameter tensor')
        delta = a.astype(np.float64) - b.astype(np.float64)
        if not np.isfinite(delta).all():
            raise ValueError('Nonfinite delta')
        deltas.append(delta)
    norm = math.sqrt(sum(float(np.sum(d * d)) for d in deltas))
    scale = min(1.0, clip_norm / norm) if norm else 1.0
    return [d * scale for d in deltas]


def clip_update(local: list, global_parameters: list, *,
                clip_norm: float) -> list[np.ndarray]:
    """Clip the site delta without noise: the non-private (sigma = 0) reference.

    Same clipping as privatize_update, so a noise sweep isolates the effect of
    the Gaussian noise. Gives no differential-privacy guarantee.
    """
    return [(np.asarray(b, dtype=np.float64) + d).astype(np.asarray(b).dtype)
            for d, b in zip(_clipped_deltas(local, global_parameters, clip_norm), global_parameters)]


def privatize_update(local: list, global_parameters: list, *,
                     clip_norm: float, sigma: float,
                     num_clients: int = 1) -> list[np.ndarray]:
    """Clip the site delta to clip_norm and add Gaussian noise.

    num_clients=1 is local DP: each site adds the full noise (the v3-v5
    experiments). With SecAgg+ over n honest sites, num_clients=n adds
    1/sqrt(n) of the std per site, so the aggregate carries exactly the
    noise epsilon_upper_bound assumes instead of n times the variance.
    """
    if not (math.isfinite(sigma) and sigma > 0):
        raise ValueError('Clipping and noise must be positive and finite')
    deltas = _clipped_deltas(local, global_parameters, clip_norm)
    # Cryptographically seeded generator; independent randomization per fit.
    rng = np.random.default_rng(secrets.randbits(128))
    std = noise_std(clip_norm, sigma, num_clients)
    output = []
    for d, b in zip(deltas, global_parameters):
        new = (np.asarray(b, dtype=np.float64) + d
               + rng.normal(0, std, size=d.shape))
        if not np.isfinite(new).all():
            raise ValueError('DP output overflow')
        output.append(new.astype(np.asarray(b).dtype))
    return output
