"""Derive network segments for LANL (anonymised: no IPs, no subnets).

Hosts that mostly talk to each other are grouped with Louvain community
detection on the TRAIN-period host graph (auth + flows edges, no labels,
no validation/test data). Communities are then packed into `n_segments`
segments, largest first, each into the currently smallest segment, so the
result is deterministic for a given seed.

Hub hosts (the top `1 - hub_quantile` share by number of distinct peers,
e.g. domain controllers and file servers that talk to everyone) would glue
all communities together, so they are left out of community detection and
then attached to the segment they exchange most edge weight with.

A user account belongs to the segment of the computer it most often
authenticates FROM during training (its "home" host).

Entities never seen in training are placed by FIRST CONTACT: a host joins
the segment of the first peer it talked to, a user the segment of the first
host it logged in from (whole study period, never labels). Only if that is
impossible is a stable hash used. Every placement method is counted.

Thesis wording: "derived segments (graph communities)", not real VLANs.
"""
from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd

from ma_ids.lanl_shared.extract import VIEWS, load_view


def _hash_segment(name: str, n: int) -> int:
    return int(hashlib.sha256(name.encode()).hexdigest(), 16) % n


def host_graph(edges: pd.DataFrame) -> nx.Graph:
    a = edges[["source", "destination"]].min(axis=1)
    b = edges[["source", "destination"]].max(axis=1)
    und = pd.DataFrame({"a": a, "b": b, "count": edges["count"]}).groupby(["a", "b"])["count"].sum()
    G = nx.Graph()
    G.add_weighted_edges_from((u, v, float(np.log1p(c))) for (u, v), c in und.items())
    return G


def pack_communities(communities: list[set], n_segments: int) -> dict[str, int]:
    load = [0] * n_segments
    out = {}
    for comm in sorted(communities, key=lambda c: (-len(c), min(c))):
        seg = min(range(n_segments), key=lambda i: (load[i], i))
        for h in comm:
            out[h] = seg
        load[seg] += len(comm)
    return out


def _first_map(path: Path, key: str, value: str) -> dict:
    if not Path(path).exists():          # extractions made before first-contact tracking
        return {}
    df = pd.read_parquet(path)
    return dict(zip(df[key], df[value]))


def derive_segments(extract_dir: Path, n_segments: int = 5, seed: int = 0,
                    resolution: float = 1.0, hub_quantile: float = 0.99) -> dict:
    extract_dir = Path(extract_dir)
    if n_segments < 2:
        raise ValueError("need at least 2 segments")
    edges = pd.read_parquet(extract_dir / "train_host_edges.parquet")
    homes = pd.read_parquet(extract_dir / "train_user_hosts.parquet")
    G = host_graph(edges)
    degree = pd.Series(dict(G.degree()))
    hubs = (set(degree[degree > degree.quantile(hub_quantile)].index)
            if len(degree) and hub_quantile < 1 else set())
    core = G.subgraph(n for n in G if n not in hubs)
    comms = nx.community.louvain_communities(core, weight="weight", resolution=resolution,
                                             seed=seed) if core.number_of_nodes() else []
    host_seg = pack_communities(list(comms), n_segments)
    for h in sorted(hubs):
        w = np.zeros(n_segments)
        for nb, attrs in G[h].items():
            if nb in host_seg:
                w[host_seg[nb]] += attrs["weight"]
        host_seg[h] = int(np.argmax(w)) if w.sum() else _hash_segment(h, n_segments)
    placement = {"hosts": Counter({"train_graph": len(host_seg)}), "users": Counter()}

    view_entities = {v: load_view(extract_dir, v, ["entity", "label", "split"]) for v in VIEWS}
    hosts = set(view_entities["host_flow"]["entity"]) | set(view_entities["host_auth"]["entity"])
    first_peer = _first_map(extract_dir / "first_host_peer.parquet", "host", "peer")
    for h in sorted(hosts - set(host_seg)):
        peer = first_peer.get(h)
        if peer in host_seg:
            host_seg[h] = host_seg[peer]
            placement["hosts"]["first_peer"] += 1
        else:
            host_seg[h] = _hash_segment(h, n_segments)
            placement["hosts"]["hash"] += 1

    home = (homes.sort_values(["user", "count", "host"], ascending=[True, False, True])
            .drop_duplicates("user"))
    user_seg = {}
    for u, h in zip(home["user"], home["host"]):
        user_seg[u] = host_seg.get(h, _hash_segment(h, n_segments))
    placement["users"]["train_home_host"] = len(user_seg)
    first_host = _first_map(extract_dir / "first_user_host.parquet", "user", "host")
    users = set(view_entities["user_auth"]["entity"])
    for u in sorted(users - set(user_seg)):
        h = first_host.get(u)
        if h in host_seg:
            user_seg[u] = host_seg[h]
            placement["users"]["first_host"] += 1
        else:
            user_seg[u] = _hash_segment(u, n_segments)
            placement["users"]["hash"] += 1

    # Quality: share of train edge weight that stays inside a segment.
    inside = total = core_inside = core_total = 0.0
    for u, v, w in G.edges(data="weight"):
        same = host_seg[u] == host_seg[v]
        total += w
        inside += w if same else 0.0
        if u not in hubs and v not in hubs:
            core_total += w
            core_inside += w if same else 0.0

    positives = {}
    for v, df in view_entities.items():
        seg_map = user_seg if v == "user_auth" else host_seg
        df = df.assign(segment=df["entity"].map(seg_map))
        positives[v] = {str(s): {sp: int(g.loc[g["split"] == sp, "label"].sum())
                                 for sp in ("train", "validation", "test")}
                        for s, g in df.groupby("segment")}

    incidents = json.loads((extract_dir / "incidents.json").read_text())
    spans = Counter()
    for inc in incidents:
        segs = {host_seg.get(h, _hash_segment(h, n_segments)) for h in inc["hosts"]}
        inc_spans = len(segs)
        spans[(inc["split"], inc_spans)] += 1
    result = {
        "schema": "maids_lanl_segments_v1",
        "method": "louvain communities on train-period host graph, packed largest-first",
        "parameters": {"n_segments": n_segments, "seed": seed, "resolution": resolution,
                       "hub_quantile": hub_quantile},
        "graph": {"hosts": G.number_of_nodes(), "edges": G.number_of_edges(),
                  "hubs": len(hubs), "communities": len(comms),
                  "intra_segment_weight_share": round(inside / total, 4) if total else None,
                  "intra_segment_weight_share_without_hubs":
                      round(core_inside / core_total, 4) if core_total else None},
        "hosts_per_segment": dict(sorted(Counter(map(str, host_seg.values())).items())),
        "users_per_segment": dict(sorted(Counter(map(str, user_seg.values())).items())),
        "placement": {k: dict(v) for k, v in placement.items()},
        "hubs": sorted(hubs),
        "positives_per_segment": positives,
        "incidents_by_segments_spanned": {f"{sp}:{n}": c for (sp, n), c in sorted(spans.items())},
        "host_segment": host_seg,
        "user_segment": user_seg,
    }
    return result


def segment_of(view: str, entities: pd.Series, seg: dict) -> np.ndarray:
    m = seg["user_segment"] if view == "user_auth" else seg["host_segment"]
    out = entities.map(m)
    if out.isna().any():
        raise KeyError(f"{int(out.isna().sum())} {view} entities have no segment")
    return out.to_numpy(dtype=np.int64)
