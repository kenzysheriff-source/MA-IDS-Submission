"""Build the OpTC scenario from streamed features + community labels.

    features/parts/<view|items|edges|ips>/*.parquet   (scripts/optc_stream.py)
    optc-labels/labels/red.zip                        (Nikulshin & Talhi, CIoT 2024)

Outputs (one folder):
    views/<view>.parquet   host, window, day, features..., label   (5 specialist views)
    hosts.parquet          host, ip, subnet, segment
    edges.parquet          window, src host, dst host, port, flows (internal, resolved by IP)
    incidents.json         one incident per compromised host and campaign day, with the
                           first window each specialist's telemetry shows red-team activity
    manifest.json          windows, days, feature columns, segment and label summary

Segments are the real /24 client subnets of the OpTC network (142.20.56-59.x),
not derived communities. A host-window is positive for a view when the
red-team label set contains an event of that view's telemetry type on that
host in that window; administrator activity flagged by the label authors stays
benign (it is not part of the red-team ground truth).
"""
from __future__ import annotations

import io
import json
import zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from ma_ids.optc.extract import ADMIN_PORTS, FEATURES, INTERNAL, SUSP_MODULES, TOKEN_CMDS, \
    WINDOW, _base, host_name, loads, to_epoch

VIEWS = tuple(FEATURES)          # traffic, behavior, privesc, files, lateral
DISTINCT = {                     # item kinds -> view that receives n_<kind> / new_<kind>
    "traffic": ("dst_ip", "dst_port"),
    "behavior": ("principal", "image", "parent_child"),
    "privesc": ("module",),
    "files": ("file_dir", "reg_key"),
    "lateral": ("int_peer_admin",),
}
CAMPAIGN = {"2019-09-23": "day1_empire", "2019-09-24": "day2_custom_empire",
            "2019-09-25": "day3_malicious_upgrade"}


def label_views(e: dict) -> set:
    """Which specialists' telemetry this red-team event belongs to."""
    obj, act = e["object"], e["action"]
    p = e.get("properties") or {}
    out = set()
    if obj == "FLOW":
        out.add("traffic")
        dst, port = p.get("dest_ip") or "", str(p.get("dest_port") or "")
        if INTERNAL.match(dst) and port in ADMIN_PORTS:
            out.add("lateral")
    elif obj in ("SHELL", "USER_SESSION"):
        out.add("behavior")
        pay = (p.get("payload") or "").lower()
        if obj == "SHELL" and any(c in pay for c in TOKEN_CMDS):
            out.add("privesc")
        if act in ("REMOTE", "RDP"):
            out.add("lateral")
    elif obj == "PROCESS":
        if act == "CREATE":
            out.add("behavior")
            if _base(p.get("parent_image_path") or "") == "wmiprvse.exe":
                out.add("lateral")
        elif act == "OPEN":
            out.add("privesc")
    elif obj == "THREAD" and act == "REMOTE_CREATE":
        out.add("privesc")
    elif obj == "MODULE":
        if any(s in _base(p.get("module_path") or "") for s in SUSP_MODULES):
            out.add("privesc")
    elif obj == "FILE" and act != "READ":
        out.add("files")
    elif obj == "REGISTRY":
        out.add("files")
    return out


def read_red_labels(labels_zip: Path, window: int = WINDOW) -> pd.DataFrame:
    """-> DataFrame(host, window, view, t) for every red-team event."""
    rows = []
    with zipfile.ZipFile(labels_zip) as z:
        name = [n for n in z.namelist() if n.endswith(".json")][0]
        with z.open(name) as f:
            for line in io.BufferedReader(f, 1 << 20):
                e = loads(line)
                t = to_epoch(e["timestamp"])
                h = host_name(e["hostname"])
                for v in label_views(e):
                    rows.append((h, t // window, v, t))
    return pd.DataFrame(rows, columns=["host", "window", "view", "t"])


def _concat(d: Path) -> pd.DataFrame:
    files = sorted(d.glob("*.parquet"))
    return pd.concat([pd.read_parquet(f) for f in files], ignore_index=True) if files else None


def build(features: Path, labels_zip: Path, out: Path, window: int = WINDOW,
          min_subnet_hosts: int = 10, item_summary: Path | None = None) -> dict:
    features, out = Path(features), Path(out)
    parts = features / "parts"
    out.mkdir(parents=True, exist_ok=True)
    (out / "views").mkdir(exist_ok=True)

    # ---- hosts, IPs, real subnets ----------------------------------------
    ips = _concat(parts / "ips")
    if ips is None:
        raise SystemExit(f"no streamed features in {parts} (ips/ is empty). Run "
                         "scripts/optc_stream.py first and wait until it has finished.")
    ips = ips.groupby(["host", "ip"], as_index=False)["flows"].sum()
    ips = ips[ips["ip"].str.startswith("142.20.")]
    own = ips.sort_values("flows", ascending=False).drop_duplicates("host")
    own["subnet"] = own["ip"].str.split(".").str[2].astype(int)
    big = own["subnet"].value_counts()
    keep = sorted(big[big >= min_subnet_hosts].index)
    seg_of = {s: i for i, s in enumerate(keep)}
    own["segment"] = own["subnet"].map(seg_of).fillna(-1).astype(int)
    hosts = own[["host", "ip", "subnet", "segment"]].reset_index(drop=True)
    hosts.to_parquet(out / "hosts.parquet", index=False)
    ip_to_host = dict(zip(ips["ip"], ips["host"]))

    # ---- red-team labels -------------------------------------------------
    red = read_red_labels(Path(labels_zip), window)
    red_hw = red.groupby(["host", "window", "view"]).size().reset_index()[["host", "window", "view"]]

    # ---- distinct and first-seen items -----------------------------------
    if item_summary is not None:
        # Pre-aggregated equivalent of DISTINCT, host-first, and global-first
        # item statistics, computed with disk-backed DuckDB to avoid OOM.
        compact = pd.read_parquet(item_summary)
        expected = {"host", "window", "kind", "n", "new", "globalnew"}
        if not expected.issubset(compact.columns):
            raise ValueError("Invalid disk-backed item summary columns")
        def compact_pivot(field):
            return compact.pivot_table(index=["host", "window"], columns="kind",
                                       values=field, aggfunc="sum", fill_value=0)
        distinct = compact_pivot("n")
        new_host = compact_pivot("new")
        new_any = compact_pivot("globalnew")
        del compact
    else:
        items = _concat(parts / "items").drop_duplicates(["host", "window", "kind", "item"])
        distinct = items.groupby(["host", "window", "kind"]).size().unstack("kind", fill_value=0)
        items = items.sort_values("window", kind="stable")
        first_host = items.drop_duplicates(["host", "kind", "item"])        # past-only, per host
        new_host = first_host.groupby(["host", "window", "kind"]).size().unstack("kind", fill_value=0)
        first_any = items.drop_duplicates(["kind", "item"])                 # never seen anywhere
        new_any = first_any.groupby(["host", "window", "kind"]).size().unstack("kind", fill_value=0)
        del items, first_host, first_any

    summary = {}
    cols_by_view = {}
    for view in VIEWS:
        df = _concat(parts / view)
        if df is None:
            continue
        df = df.groupby(["host", "window"], as_index=False).sum()
        for kind in DISTINCT[view]:
            for name, src in (("n", distinct), ("new", new_host), ("globalnew", new_any)):
                col = f"{name}_{kind}"
                if kind in src.columns:
                    s = src[kind].rename(col).reset_index()
                    df = df.merge(s, on=["host", "window"], how="left")
                else:
                    df[col] = 0
                df[col] = df[col].fillna(0).astype(np.int64)
        lab = red_hw[red_hw["view"] == view][["host", "window"]].assign(label=1)
        df = df.merge(lab, on=["host", "window"], how="left")
        df["label"] = df["label"].fillna(0).astype(np.int8)
        df = df[df["host"].isin(hosts["host"])]
        df["day"] = pd.to_datetime(df["window"] * window, unit="s").dt.strftime("%Y-%m-%d")
        feat = [c for c in df.columns if c not in ("host", "window", "label", "day")]
        cols_by_view[view] = feat
        df.to_parquet(out / "views" / f"{view}.parquet", index=False)
        summary[view] = {"rows": int(len(df)), "positives": int(df["label"].sum()),
                         "by_day": df.groupby("day")["label"].agg(["size", "sum"])
                         .astype(int).to_dict(orient="index")}

    # ---- host-to-host edges (resolved by IP) -----------------------------
    e = _concat(parts / "edges")
    if e is not None:
        e["dst"] = e["peer_ip"].map(ip_to_host)
        e = e.dropna(subset=["dst"])
        e = e[e["dst"] != e["host"]]
        e = (e.groupby(["window", "host", "dst", "port"], as_index=False)["flows"].sum()
             .rename(columns={"host": "src"}))
        e.to_parquet(out / "edges.parquet", index=False)

    # ---- incidents: one per compromised host and campaign day ------------
    red["day"] = pd.to_datetime(red["t"], unit="s").dt.strftime("%Y-%m-%d")
    red = red[red["host"].isin(hosts["host"])]
    seg = dict(zip(hosts["host"], hosts["segment"]))
    incidents = []
    for (day, host), g in red.groupby(["day", "host"]):
        stages = g.groupby("view")["t"].min().sort_values()
        incidents.append({
            "incident_id": len(incidents), "day": day, "campaign": CAMPAIGN.get(day, day),
            "host": host, "hosts": [host], "users": [], "source_hosts": [host],
            "start_time": int(g["t"].min()), "end_time": int(g["t"].max()),
            "segment": int(seg.get(host, -1)), "events": int(len(g)),
            "stages": {v: int(t) for v, t in stages.items()},
            "multi_stage": bool(len(stages) >= 2)})
    (out / "incidents.json").write_text(json.dumps(incidents, indent=1))

    man = {"window_seconds": window, "views": {v: {"feature_columns": c}
                                                for v, c in cols_by_view.items()},
           "days": sorted({d for v in summary.values() for d in v["by_day"]}),
           "segments": {"definition": "client /24 subnets (third octet)",
                        "subnets": {int(s): int(i) for s, i in seg_of.items()},
                        "hosts_per_segment": hosts["segment"].value_counts().sort_index()
                        .astype(int).to_dict()},
           "hosts": int(len(hosts)), "summary": summary,
           "incidents": len(incidents),
           "incidents_by_day": pd.Series([i["day"] for i in incidents]).value_counts()
           .sort_index().astype(int).to_dict(),
           "labels": "optc-labels red.zip (red-team actor); admin activity left benign"}
    (out / "manifest.json").write_text(json.dumps(man, indent=1, default=str))
    return man
