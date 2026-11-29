"""Red-team ground truth: events, incidents, window labels and chronological splits.

LANL redteam.txt rows are `time,user@domain,source_computer,destination_computer`:
authentication events the red team performed with compromised credentials.

Decisions (all recorded in the run manifest):
* An INCIDENT is a run of red-team events with no gap longer than
  `incident_gap_seconds`. A multi-stage incident touches >= 2 distinct
  destination hosts (it moved laterally).
* Window labels are coarse: a (window, entity) is positive when a red-team
  event involving that entity falls inside the window. The window can also
  contain benign activity; this is label noise inherent to windowing and is
  stated, not hidden.
* Splits are chronological and never cut an incident in half. Boundaries are
  placed between incidents so roughly train/val/test fractions of red-team
  EVENTS fall in each split. Boundary placement uses red-team timestamps
  only (no model output), and is fixed before any model is trained.
"""
from __future__ import annotations

import csv
import gzip
from dataclasses import asdict, dataclass, field
from typing import Optional
from pathlib import Path

import numpy as np
import pandas as pd

REDTEAM_COLUMNS = ["time", "user", "source_computer", "destination_computer"]
SPLITS = ("train", "validation", "test", "holdout")


def open_text(path: Path):
    path = Path(path)
    if path.suffix == ".gz":
        return gzip.open(path, "rt", newline="", encoding="utf-8")
    return open(path, "r", newline="", encoding="utf-8")


def load_redteam(path: Path) -> pd.DataFrame:
    """Read redteam.txt(.gz) strictly: 4 columns, integer time, sorted output."""
    rows = []
    with open_text(path) as f:
        for n, row in enumerate(csv.reader(f), 1):
            if not row:
                continue
            if len(row) != 4:
                raise ValueError(f"redteam line {n}: expected 4 columns, got {len(row)}")
            try:
                t = int(row[0])
            except ValueError as exc:
                raise ValueError(f"redteam line {n}: non-integer time") from exc
            rows.append((t, row[1].strip(), row[2].strip(), row[3].strip()))
    if not rows:
        raise ValueError("redteam file is empty")
    df = pd.DataFrame(rows, columns=REDTEAM_COLUMNS)
    return df.sort_values("time", kind="stable").reset_index(drop=True)


@dataclass
class Incident:
    incident_id: int
    start_time: int
    end_time: int
    n_events: int
    users: list = field(default_factory=list)
    source_hosts: list = field(default_factory=list)
    destination_hosts: list = field(default_factory=list)
    hosts: list = field(default_factory=list)
    stage_hosts: list = field(default_factory=list)   # destinations in first-reached order
    multi_stage: bool = False
    split: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


def build_incidents(redteam: pd.DataFrame, incident_gap_seconds: int) -> list[Incident]:
    if incident_gap_seconds <= 0:
        raise ValueError("incident_gap_seconds must be positive")
    times = redteam["time"].to_numpy()
    breaks = np.flatnonzero(np.diff(times) > incident_gap_seconds) + 1
    starts = np.concatenate([[0], breaks])
    ends = np.concatenate([breaks, [len(redteam)]])
    out = []
    for i, (a, b) in enumerate(zip(starts, ends)):
        part = redteam.iloc[a:b]
        stage_hosts = list(dict.fromkeys(part["destination_computer"]))
        srcs = sorted(set(part["source_computer"]))
        dsts = sorted(set(part["destination_computer"]))
        out.append(Incident(
            incident_id=i,
            start_time=int(part["time"].iloc[0]),
            end_time=int(part["time"].iloc[-1]),
            n_events=int(len(part)),
            users=sorted(set(part["user"])),
            source_hosts=srcs,
            destination_hosts=dsts,
            hosts=sorted(set(srcs) | set(dsts)),
            stage_hosts=stage_hosts,
            multi_stage=len(set(dsts)) >= 2,
        ))
    return out


@dataclass(frozen=True)
class SplitBoundaries:
    """Half-open time ranges: train [start, val_start), val [val_start, test_start),
    test [test_start, holdout_start), holdout [holdout_start, end).

    The holdout is a SEALED confirmatory period: nothing may be tuned on it.
    Without a holdout, holdout_start == end and the holdout split is empty.
    """
    start: int
    validation_start: int
    test_start: int
    end: int
    holdout_start: Optional[int] = None

    @property
    def test_end(self) -> int:
        return self.end if self.holdout_start is None else self.holdout_start

    def split_of_time(self, t: np.ndarray) -> np.ndarray:
        t = np.asarray(t)
        out = np.full(t.shape, "", dtype=object)
        out[(t >= self.start) & (t < self.validation_start)] = "train"
        out[(t >= self.validation_start) & (t < self.test_start)] = "validation"
        out[(t >= self.test_start) & (t < self.test_end)] = "test"
        out[(t >= self.test_end) & (t < self.end)] = "holdout"
        return out


def chronological_boundaries(incidents: list[Incident], start: int, end: int,
                             window_seconds: int,
                             fractions=(0.5, 0.2, 0.3), unit: str = "incidents",
                             min_validation_incidents: int = 2) -> SplitBoundaries:
    """Place split boundaries between incidents, aligned to window starts.

    unit="incidents" splits on incident COUNT (each incident weighs 1);
    unit="events" splits on red-team event count. Event-based splits can
    leave validation with a single huge incident, so incidents is the default.
    """
    if len(incidents) < 3:
        raise ValueError("need at least 3 red-team incidents for train/validation/test")
    if abs(sum(fractions) - 1.0) > 1e-9 or min(fractions) <= 0:
        raise ValueError("fractions must be positive and sum to 1")
    if unit not in ("incidents", "events"):
        raise ValueError("unit must be 'incidents' or 'events'")
    counts = (np.ones(len(incidents)) if unit == "incidents"
              else np.array([inc.n_events for inc in incidents], dtype=float))
    cum = np.cumsum(counts) / counts.sum()

    def first_index_reaching(q: float, lowest: int) -> int:
        idx = int(np.searchsorted(cum, q, side="left")) + 1
        return min(max(idx, lowest), len(incidents) - 1)

    v = first_index_reaching(fractions[0], 1)
    t = first_index_reaching(fractions[0] + fractions[1], v + 1)
    if t >= len(incidents):
        raise ValueError("cannot leave at least one incident for the test split")
    if t - v < min_validation_incidents:
        raise ValueError(f"validation would hold {t - v} incident(s); need at least "
                         f"{min_validation_incidents} (adjust fractions or unit)")

    def boundary(prev: Incident, nxt: Incident) -> int:
        # Window-aligned point after prev ends and at/before next starts.
        b = (nxt.start_time // window_seconds) * window_seconds
        if b <= prev.end_time:
            raise ValueError(
                f"incidents {prev.incident_id} and {nxt.incident_id} share a window; "
                "increase incident_gap_seconds or reduce window_seconds")
        return b

    vb = boundary(incidents[v - 1], incidents[v])
    tb = boundary(incidents[t - 1], incidents[t])
    if not start <= incidents[0].start_time or not incidents[-1].end_time < end:
        raise ValueError("study period must cover every red-team event")
    return SplitBoundaries(start=start, validation_start=vb, test_start=tb, end=end)


def assign_incident_splits(incidents: list[Incident], b: SplitBoundaries) -> None:
    for inc in incidents:
        s = b.split_of_time(np.array([inc.start_time]))[0]
        e = b.split_of_time(np.array([inc.end_time]))[0]
        if s != e:
            raise AssertionError(f"incident {inc.incident_id} crosses a split boundary")
        inc.split = s


def window_label_sets(redteam: pd.DataFrame, window_seconds: int) -> dict[str, set]:
    """(window, entity) pairs that contain red-team activity, per view."""
    w = (redteam["time"] // window_seconds).astype(int).to_numpy()
    src = redteam["source_computer"].to_numpy()
    dst = redteam["destination_computer"].to_numpy()
    usr = redteam["user"].to_numpy()
    return {
        # Traffic Monitor: a host that sent or received red-team activity.
        "host_flow": set(zip(w, src)) | set(zip(w, dst)),
        # Behaviour Analyst: the compromised account that was used.
        "user_auth": set(zip(w, usr)),
        # Lateral Movement: the host the lateral authentication came FROM.
        "host_auth": set(zip(w, src)),
    }


def restrict_to_period(rt: pd.DataFrame, start_time: int, end_time: int
                       ) -> tuple[pd.DataFrame, int]:
    """Keep red-team events inside [start_time, end_time); return (kept, excluded).

    Used when the study period is shortened for data-coverage reasons (for
    example, LANL flows thin out after about day 22). Excluded events are
    counted in the manifest, never silently dropped.
    """
    keep = (rt["time"] >= start_time) & (rt["time"] < end_time)
    if not keep.any():
        raise ValueError("no red-team events inside the study period")
    return rt[keep].reset_index(drop=True), int((~keep).sum())


def plan_split(redteam_path: Path, *, window_seconds: int = 3600,
               incident_gap_seconds: int = 7200, fractions=(0.5, 0.2, 0.3),
               unit: str = "incidents", start_time: int = 0,
               end_time: int | None = None, holdout_start: int | None = None) -> dict:
    """Preview incidents and split boundaries from redteam.txt alone (seconds)."""
    rt = load_redteam(redteam_path)
    if end_time is None:
        end_time = (int(rt["time"].max()) // 86400 + 1) * 86400
    rt, excluded = restrict_to_period(rt, start_time, end_time)
    incidents = build_incidents(rt, incident_gap_seconds)
    b = boundaries_with_holdout(incidents, start_time, end_time, window_seconds,
                                fractions, unit, holdout_start)
    assign_incident_splits(incidents, b)
    edges = {"train": (b.start, b.validation_start),
             "validation": (b.validation_start, b.test_start),
             "test": (b.test_start, b.test_end), "holdout": (b.test_end, b.end)}
    return {
        "boundaries": b.__dict__,
        "redteam_events_outside_period": excluded,
        "splits": {s: {"days": round((hi - lo) / 86400, 2),
                       "incidents": sum(i.split == s for i in incidents),
                       "multi_stage": sum(i.split == s and i.multi_stage for i in incidents),
                       "events": sum(i.n_events for i in incidents if i.split == s)}
                   for s, (lo, hi) in edges.items()},
        "incidents": [{"id": i.incident_id, "start_day": round(i.start_time / 86400, 2),
                       "end_day": round(i.end_time / 86400, 2), "events": i.n_events,
                       "destinations": len(i.destination_hosts), "split": i.split}
                      for i in incidents],
    }


def boundaries_with_holdout(incidents: list[Incident], start: int, end: int,
                            window_seconds: int, fractions, unit: str,
                            holdout_start: Optional[int]) -> SplitBoundaries:
    """train/validation/test from incidents BEFORE holdout_start; the rest is holdout."""
    if holdout_start is None:
        return chronological_boundaries(incidents, start, end, window_seconds, fractions, unit)
    if holdout_start % window_seconds or not start < holdout_start < end:
        raise ValueError("holdout_start must be window-aligned and inside the study period")
    crossing = [i.incident_id for i in incidents
                if i.start_time < holdout_start <= i.end_time]
    if crossing:
        raise ValueError(f"incidents {crossing} cross holdout_start; move it")
    pre = [i for i in incidents if i.end_time < holdout_start]
    b = chronological_boundaries(pre, start, holdout_start, window_seconds, fractions, unit)
    return SplitBoundaries(start=b.start, validation_start=b.validation_start,
                           test_start=b.test_start, end=end, holdout_start=holdout_start)
