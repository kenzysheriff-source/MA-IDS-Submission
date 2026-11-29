"""Stream LANL auth.txt / flows.txt into per-window feature views.

Fixes the earlier shared-incident scan, which stopped after the first 5M
lines and never reached the red-team period: here every line inside the
study period is read, in chunks, with bounded memory.

The files are time-sorted. A chunk is only aggregated for windows that are
COMPLETE (the last, possibly partial window is carried into the next chunk),
so a window's counts never depend on where a chunk boundary fell. Time order
is checked on every chunk; an unsorted file is rejected, not silently used.

Novelty features ("first time this source reached this destination") use
only the past: a pair is new in the first window it ever appears in during
the study period. No future information and no labels enter any feature.
"""
from __future__ import annotations

import gzip
import hashlib
import json
import os
import time as _time
from pathlib import Path
from typing import Callable, Iterator, Optional

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.csv as pacsv

from ma_ids.lanl_shared.redteam import (
    SPLITS, assign_incident_splits, boundaries_with_holdout, build_incidents,
    load_redteam, restrict_to_period, window_label_sets,
)

AUTH_COLUMNS = ["time", "source_user", "destination_user", "source_computer",
                "destination_computer", "auth_type", "logon_type",
                "auth_orientation", "success_failure"]
FLOW_COLUMNS = ["time", "duration", "source_computer", "source_port",
                "destination_computer", "destination_port", "protocol",
                "packet_count", "byte_count"]
UNKNOWN = {"?", "", "unknown"}
VIEWS = {
    "host_flow": "traffic_monitor",
    "user_auth": "behavior_analyst",
    "host_auth": "lateral_movement",
}
NO_SOURCE_AGENTS = {
    "privilege_escalation": "LANL cyber1 has no syscall traces",
    "file_integrity": "LANL cyber1 has no file-system events",
}


# --------------------------------------------------------------------------
# Reading
# --------------------------------------------------------------------------
def _first_time(line: str) -> Optional[int]:
    head = line.split(",", 1)[0].strip()
    try:
        return int(head)
    except ValueError:
        return None


def find_start_offset(path: Path, start_time: int) -> int:
    """Byte offset of the first line with time >= start_time (uncompressed, sorted)."""
    path = Path(path)
    if path.suffix == ".gz" or start_time <= 0:
        return 0
    size = path.stat().st_size
    lo, hi = 0, size
    with open(path, "rb") as f:
        while hi - lo > 1 << 16:
            mid = (lo + hi) // 2
            f.seek(mid)
            f.readline()                      # skip partial line
            line = f.readline()
            t = _first_time(line.decode("utf-8", "replace")) if line else None
            if t is None or t >= start_time:
                hi = mid
            else:
                lo = mid
        f.seek(lo)
        if lo:
            f.readline()
        while True:
            pos = f.tell()
            line = f.readline()
            if not line:
                return pos
            t = _first_time(line.decode("utf-8", "replace"))
            if t is not None and t >= start_time:
                return pos


def iter_complete_windows(path: Path, columns: list[str], start_time: int,
                          end_time: int, window_seconds: int,
                          block_bytes: int = 64 << 20,
                          max_rows: Optional[int] = None,
                          progress: Optional[Callable[[str], None]] = None
                          ) -> Iterator[pd.DataFrame]:
    """Yield frames holding whole windows only, in time order."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(path)
    offset = find_start_offset(path, start_time)
    carry: Optional[pd.DataFrame] = None
    last_time = None
    read = 0
    f = gzip.open(path, "rb") if path.suffix == ".gz" else open(path, "rb")
    try:
        if offset:
            f.seek(offset)
        read_opts = pacsv.ReadOptions(column_names=columns, block_size=block_bytes)
        convert = pacsv.ConvertOptions(
            column_types={c: (pa.int64() if c == "time" else pa.string()) for c in columns},
            strings_can_be_null=False)
        reader = pacsv.open_csv(f, read_options=read_opts, convert_options=convert)
        for batch in reader:
            chunk = batch.to_pandas()
            read += len(chunk)
            t = chunk["time"].to_numpy()
            if (np.diff(t) < 0).any() or (last_time is not None and t[0] < last_time):
                raise ValueError(f"{path.name} is not sorted by time near row {read}")
            last_time = int(t[-1])
            stop = t[-1] >= end_time or (max_rows is not None and read >= max_rows)
            chunk = chunk[(chunk["time"] >= start_time) & (chunk["time"] < end_time)]
            chunk = chunk.assign(window=(chunk["time"] // window_seconds).astype(np.int64))
            if carry is not None and len(carry):
                chunk = pd.concat([carry, chunk], ignore_index=True)
            if progress:
                progress(f"{path.name}: {read:,} rows read, time={last_time}")
            if stop:
                carry = None
                if len(chunk):
                    yield chunk
                return
            if not len(chunk):
                carry = None
                continue
            last_w = chunk["window"].iloc[-1]
            done = chunk["window"] < last_w
            carry = chunk[~done]
            if done.any():
                yield chunk[done]
        if carry is not None and len(carry):
            yield carry
    finally:
        f.close()


# --------------------------------------------------------------------------
# Novelty tracking (past-only)
# --------------------------------------------------------------------------
class PairNovelty:
    """Counts, per (window, group), distinct pairs never seen in earlier windows."""

    def __init__(self) -> None:
        self.seen = np.empty(0, dtype=np.uint64)

    def count_new(self, df: pd.DataFrame, group: str, other: str) -> pd.Series:
        keys = pd.util.hash_pandas_object(df[[group, other]], index=False).to_numpy()
        tmp = pd.DataFrame({"key": keys, "window": df["window"].to_numpy(),
                            group: df[group].to_numpy()})
        first = tmp.sort_values("window", kind="stable").drop_duplicates("key")
        k = first["key"].to_numpy()
        pos = np.searchsorted(self.seen, k)
        known = (pos < self.seen.size) & (self.seen[np.minimum(pos, self.seen.size - 1)] == k) \
            if self.seen.size else np.zeros(len(k), dtype=bool)
        new = first[~known]
        if len(new):
            add = np.sort(new["key"].to_numpy())
            self.seen = np.insert(self.seen, np.searchsorted(self.seen, add), add)
        return new.groupby(["window", group]).size()

    @property
    def size(self) -> int:
        return int(self.seen.size)


# --------------------------------------------------------------------------
# Feature views
# --------------------------------------------------------------------------
def _hour_features(window: pd.Series, window_seconds: int) -> pd.DataFrame:
    hour = ((window.to_numpy() * window_seconds) % 86400) / 3600.0
    ang = 2 * np.pi * hour / 24.0
    return pd.DataFrame({"hour_sin": np.sin(ang), "hour_cos": np.cos(ang)})


def host_flow_view(df: pd.DataFrame) -> pd.DataFrame:
    df = df.assign(**{c: pd.to_numeric(df[c], errors="coerce").fillna(0).astype(np.float64)
                      for c in ("duration", "packet_count", "byte_count")})
    out_ = df[~df["source_computer"].isin(UNKNOWN)].groupby(
        ["window", "source_computer"]).agg(
        out_flows=("time", "size"), out_bytes=("byte_count", "sum"),
        out_packets=("packet_count", "sum"), out_duration_mean=("duration", "mean"),
        out_distinct_dst=("destination_computer", "nunique"),
        out_distinct_dport=("destination_port", "nunique"),
        out_distinct_proto=("protocol", "nunique"))
    out_.index = out_.index.set_names(["window", "entity"])
    in_ = df[~df["destination_computer"].isin(UNKNOWN)].groupby(
        ["window", "destination_computer"]).agg(
        in_flows=("time", "size"), in_bytes=("byte_count", "sum"),
        in_distinct_src=("source_computer", "nunique"),
        in_distinct_sport=("source_port", "nunique"))
    in_.index = in_.index.set_names(["window", "entity"])
    return out_.join(in_, how="outer").fillna(0.0).reset_index()


def _auth_flags(df: pd.DataFrame) -> pd.DataFrame:
    lt = df["logon_type"]
    return df.assign(
        fail=(df["success_failure"] == "Fail").astype(np.int32),
        ntlm=(df["auth_type"] == "NTLM").astype(np.int32),
        kerberos=(df["auth_type"] == "Kerberos").astype(np.int32),
        network=(lt == "Network").astype(np.int32),
        interactive=lt.isin(["Interactive", "RemoteInteractive",
                             "CachedInteractive"]).astype(np.int32),
        remote_interactive=(lt == "RemoteInteractive").astype(np.int32),
        logoff=(df["auth_orientation"] == "LogOff").astype(np.int32),
        self_auth=(df["source_computer"] == df["destination_computer"]).astype(np.int32),
    )


def user_auth_view(df: pd.DataFrame, novelty: PairNovelty) -> pd.DataFrame:
    df = _auth_flags(df[~df["source_user"].isin(UNKNOWN)])
    g = df.groupby(["window", "source_user"]).agg(
        auth_count=("time", "size"), fail_count=("fail", "sum"),
        ntlm_count=("ntlm", "sum"), kerberos_count=("kerberos", "sum"),
        network_logons=("network", "sum"), interactive_logons=("interactive", "sum"),
        logoff_count=("logoff", "sum"),
        distinct_src_computers=("source_computer", "nunique"),
        distinct_dst_computers=("destination_computer", "nunique"),
        distinct_dst_users=("destination_user", "nunique"))
    new = novelty.count_new(df, "source_user", "destination_computer")
    g["new_dst_computers"] = new.reindex(g.index).fillna(0).to_numpy()
    g.index = g.index.set_names(["window", "entity"])
    return g.reset_index()


def host_auth_view(df: pd.DataFrame, novelty: PairNovelty) -> pd.DataFrame:
    df = _auth_flags(df)
    src = df[~df["source_computer"].isin(UNKNOWN)]
    out_ = src.groupby(["window", "source_computer"]).agg(
        auth_out=("time", "size"), fail_out=("fail", "sum"),
        ntlm_out=("ntlm", "sum"), network_out=("network", "sum"),
        remote_interactive_out=("remote_interactive", "sum"),
        self_auth=("self_auth", "sum"),
        distinct_dst=("destination_computer", "nunique"),
        distinct_users=("source_user", "nunique"))
    new = novelty.count_new(src, "source_computer", "destination_computer")
    out_["new_edges"] = new.reindex(out_.index).fillna(0).to_numpy()
    out_.index = out_.index.set_names(["window", "entity"])
    dst = df[~df["destination_computer"].isin(UNKNOWN)]
    in_ = dst.groupby(["window", "destination_computer"]).agg(
        auth_in=("time", "size"), distinct_src_in=("source_computer", "nunique"),
        distinct_users_in=("source_user", "nunique"))
    in_.index = in_.index.set_names(["window", "entity"])
    return out_.join(in_, how="outer").fillna(0.0).reset_index()


# --------------------------------------------------------------------------
# Train-period topology (input to segmentation; label-free)
# --------------------------------------------------------------------------
class PairCounter:
    """Sums (a, b) occurrence counts across batches with bounded memory."""

    def __init__(self, a: str, b: str, compact_every: int = 20):
        self.a, self.b = a, b
        self.pending: list[pd.Series] = []
        self.total: Optional[pd.Series] = None
        self.compact_every = compact_every

    def add(self, df: pd.DataFrame) -> None:
        if len(df):
            self.pending.append(df.groupby([self.a, self.b]).size())
        if len(self.pending) >= self.compact_every:
            self._compact()

    def _compact(self) -> None:
        parts = self.pending + ([self.total] if self.total is not None else [])
        self.pending = []
        if parts:
            self.total = pd.concat(parts).groupby(level=[0, 1]).sum()

    def frame(self, names: tuple[str, str]) -> pd.DataFrame:
        self._compact()
        if self.total is None:
            return pd.DataFrame(columns=[*names, "count"])
        out = self.total.rename("count").reset_index()
        out.columns = [*names, "count"]
        return out


class FirstContact:
    """entity -> (first time seen, first counterpart), over the WHOLE study period.

    Used only to place entities that never appear in training into a segment
    (by the host they first used / the peer they first talked to). No labels.
    """

    def __init__(self) -> None:
        self.first: dict = {}
        self._known: set = set()

    def add(self, entity: np.ndarray, other: np.ndarray, t: np.ndarray) -> None:
        df = pd.DataFrame({"e": entity, "o": other, "t": t})
        # Cheap filter first: after the opening days almost every entity is known.
        df = df[~df["e"].isin(self._known)]
        df = df[~df["e"].isin(UNKNOWN) & ~df["o"].isin(UNKNOWN) & (df["e"] != df["o"])]
        if not len(df):
            return
        df = df.sort_values(["t", "o"], kind="stable").drop_duplicates("e")
        self.first.update(zip(df["e"], zip(df["t"].tolist(), df["o"])))
        self._known.update(df["e"])

    def add_both_directions(self, df: pd.DataFrame) -> None:
        s, d, t = (df["source_computer"].to_numpy(), df["destination_computer"].to_numpy(),
                   df["time"].to_numpy())
        self.add(np.concatenate([s, d]), np.concatenate([d, s]), np.concatenate([t, t]))

    def frame(self, names: tuple[str, str]) -> pd.DataFrame:
        rows = [(e, o, t) for e, (t, o) in self.first.items()]
        return pd.DataFrame(rows, columns=[names[0], names[1], "time"])


def _train_rows(df: pd.DataFrame, b) -> pd.DataFrame:
    return df[(df["time"] >= b.start) & (df["time"] < b.validation_start)]


def _host_edges(df: pd.DataFrame) -> pd.DataFrame:
    keep = (~df["source_computer"].isin(UNKNOWN) & ~df["destination_computer"].isin(UNKNOWN)
            & (df["source_computer"] != df["destination_computer"]))
    return df.loc[keep, ["source_computer", "destination_computer"]]


# --------------------------------------------------------------------------
# Writing
# --------------------------------------------------------------------------
class ViewWriter:
    def __init__(self, out_dir: Path, view: str, labels: set, boundaries,
                 window_seconds: int):
        self.dir = Path(out_dir) / view
        self.dir.mkdir(parents=True, exist_ok=False)
        self.view, self.labels, self.b, self.W = view, labels, boundaries, window_seconds
        self.parts = 0
        self.counts = {s: {"rows": 0, "positives": 0} for s in SPLITS}
        self.feature_columns: Optional[list[str]] = None
        self.positive_keys_seen: set = set()

    def write(self, frame: pd.DataFrame) -> None:
        if not len(frame):
            return
        frame = frame.reset_index(drop=True)
        frame = pd.concat([frame, _hour_features(frame["window"], self.W)], axis=1)
        keys = list(zip(frame["window"].to_numpy(), frame["entity"].to_numpy()))
        label = np.fromiter((k in self.labels for k in keys), dtype=np.int8, count=len(keys))
        frame["label"] = label
        self.positive_keys_seen.update(k for k, l in zip(keys, label) if l)
        frame["split"] = self.b.split_of_time(frame["window"].to_numpy() * self.W)
        frame = frame[frame["split"] != ""]
        cols = [c for c in frame.columns if c not in ("window", "entity", "label", "split")]
        if self.feature_columns is None:
            self.feature_columns = cols
        elif cols != self.feature_columns:
            raise AssertionError(f"{self.view}: feature columns changed between chunks")
        for s in SPLITS:
            part = frame["split"] == s
            self.counts[s]["rows"] += int(part.sum())
            self.counts[s]["positives"] += int(frame.loc[part, "label"].sum())
        frame = frame.astype({c: np.float32 for c in cols})
        self.parts += 1
        frame.to_parquet(self.dir / f"part-{self.parts:05d}.parquet", index=False)

    def summary(self) -> dict:
        missing = len(self.labels - self.positive_keys_seen)
        return {"agent": VIEWS[self.view], "parts": self.parts,
                "feature_columns": self.feature_columns, "splits": self.counts,
                "label_keys": len(self.labels),
                "label_keys_without_activity": missing}


def _file_fingerprint(path: Path) -> dict:
    path = Path(path)
    h = hashlib.sha256()
    with open(path, "rb") as f:
        h.update(f.read(1 << 20))
    return {"path": str(path), "bytes": path.stat().st_size,
            "sha256_first_mib": h.hexdigest()}


# --------------------------------------------------------------------------
# Entry point
# --------------------------------------------------------------------------
def extract(auth_path: Path, flows_path: Path, redteam_path: Path, out_dir: Path, *,
            window_seconds: int = 3600, incident_gap_seconds: int = 7200,
            start_time: int = 0, end_time: Optional[int] = None,
            fractions=(0.5, 0.2, 0.3), split_unit: str = "incidents",
            holdout_start: Optional[int] = None, block_bytes: int = 64 << 20,
            max_rows: Optional[int] = None,
            progress: Optional[Callable[[str], None]] = print) -> dict:
    out_dir = Path(out_dir)
    if out_dir.exists() and any(out_dir.iterdir()):
        raise FileExistsError(f"output directory not empty: {out_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)
    started = _time.time()

    rt = load_redteam(redteam_path)
    if end_time is None:
        end_time = (int(rt["time"].max()) // 86400 + 1) * 86400
    if start_time % window_seconds or end_time % window_seconds:
        raise ValueError("start_time and end_time must be multiples of window_seconds")
    rt, excluded_events = restrict_to_period(rt, start_time, end_time)
    incidents = build_incidents(rt, incident_gap_seconds)
    bounds = boundaries_with_holdout(incidents, start_time, end_time, window_seconds,
                                     fractions, split_unit, holdout_start)
    assign_incident_splits(incidents, bounds)
    labels = window_label_sets(rt, window_seconds)

    writers = {v: ViewWriter(out_dir, v, labels[v], bounds, window_seconds) for v in VIEWS}
    user_new, host_new = PairNovelty(), PairNovelty()
    edges = PairCounter("source_computer", "destination_computer")
    homes = PairCounter("source_user", "source_computer")
    first_user, first_host = FirstContact(), FirstContact()
    pair_dir = out_dir / "user_host"
    pair_dir.mkdir()
    pair_parts = 0
    for frame in iter_complete_windows(auth_path, AUTH_COLUMNS, start_time, end_time,
                                       window_seconds, block_bytes, max_rows, progress):
        writers["user_auth"].write(user_auth_view(frame, user_new))
        writers["host_auth"].write(host_auth_view(frame, host_new))
        # Which account logged in FROM which host in each window (agent communication).
        known = (~frame["source_user"].isin(UNKNOWN)) & (~frame["source_computer"].isin(UNKNOWN))
        pairs = (frame.loc[known].groupby(["window", "source_user", "source_computer"]).size()
                 .rename("count").reset_index()
                 .rename(columns={"source_user": "user", "source_computer": "host"}))
        if len(pairs):
            pair_parts += 1
            pairs.astype({"count": np.int32}).to_parquet(
                pair_dir / f"part-{pair_parts:05d}.parquet", index=False)
        train = _train_rows(frame, bounds)
        edges.add(_host_edges(train))
        first_user.add(frame["source_user"].to_numpy(), frame["source_computer"].to_numpy(),
                       frame["time"].to_numpy())
        first_host.add_both_directions(frame)
        homes.add(train.loc[~train["source_user"].isin(UNKNOWN)
                            & ~train["source_computer"].isin(UNKNOWN),
                            ["source_user", "source_computer"]])
    for frame in iter_complete_windows(flows_path, FLOW_COLUMNS, start_time, end_time,
                                       window_seconds, block_bytes, max_rows, progress):
        writers["host_flow"].write(host_flow_view(frame))
        edges.add(_host_edges(_train_rows(frame, bounds)))
        first_host.add_both_directions(frame)
    edge_df = edges.frame(("source", "destination"))
    home_df = homes.frame(("user", "host"))
    edge_df.to_parquet(out_dir / "train_host_edges.parquet", index=False)
    home_df.to_parquet(out_dir / "train_user_hosts.parquet", index=False)
    first_user.frame(("user", "host")).to_parquet(out_dir / "first_user_host.parquet",
                                                   index=False)
    first_host.frame(("host", "peer")).to_parquet(out_dir / "first_host_peer.parquet",
                                                   index=False)

    manifest = {
        "schema": "maids_lanl_shared_extract_v1",
        "created_utc": pd.Timestamp.now(tz="UTC").isoformat(),
        "inputs": {"auth": _file_fingerprint(auth_path),
                   "flows": _file_fingerprint(flows_path),
                   "redteam": _file_fingerprint(redteam_path)},
        "parameters": {"window_seconds": window_seconds,
                       "incident_gap_seconds": incident_gap_seconds,
                       "start_time": start_time, "end_time": end_time,
                       "fractions": list(fractions), "split_unit": split_unit,
                       "holdout_start": holdout_start,
                       "block_bytes": block_bytes,
                       "max_rows": max_rows},
        "smoke_run": max_rows is not None,
        "boundaries": bounds.__dict__,
        "views": {v: w.summary() for v, w in writers.items()},
        "no_source_agents": NO_SOURCE_AGENTS,
        "redteam_events": int(len(rt)),
        "redteam_events_outside_period": excluded_events,
        "incidents": {s: {"count": sum(i.split == s for i in incidents),
                          "multi_stage": sum(i.split == s and i.multi_stage for i in incidents),
                          "events": sum(i.n_events for i in incidents if i.split == s)}
                      for s in SPLITS},
        "novel_pairs_tracked": {"user_dst": user_new.size, "src_dst": host_new.size},
        "user_host_pair_parts": pair_parts,
        "topology": {"train_host_edges": int(len(edge_df)),
                     "train_user_host_pairs": int(len(home_df)),
                     "source": "auth + flows, TRAIN period only, no labels"},
        "label_definitions": {
            "host_flow": "host was source or destination of a red-team auth event in the window",
            "user_auth": "account was used by the red team in the window",
            "host_auth": "host was the source of a red-team auth event in the window",
            "caveat": "window-level labels; benign activity in a positive window is label noise",
        },
        "elapsed_seconds": round(_time.time() - started, 1),
    }
    (out_dir / "incidents.json").write_text(
        json.dumps([i.to_dict() for i in incidents], indent=1))
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=1, default=str))
    return manifest


def load_view(out_dir: Path, view: str, columns: Optional[list[str]] = None) -> pd.DataFrame:
    parts = sorted((Path(out_dir) / view).glob("part-*.parquet"))
    if not parts:
        raise FileNotFoundError(f"no parquet parts for view {view} in {out_dir}")
    return pd.concat([pd.read_parquet(p, columns=columns) for p in parts], ignore_index=True)
