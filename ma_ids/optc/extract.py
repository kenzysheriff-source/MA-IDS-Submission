"""Streaming feature extraction from DARPA OpTC eCAR events (one JSON object per line).

Each host's telemetry is turned into per-window counts for the five MA-IDS
specialists, each watching its own telemetry type (Chapter 3 agents):

    traffic     Traffic Monitor        FLOW events (volumes, peers, ports)
    behavior    Behaviour Analyst      SHELL commands, logons, who runs what
    privesc     Privilege Escalation   remote threads, process opens, SYSTEM work
    files       File Integrity         FILE and REGISTRY changes
    lateral     Lateral Movement       admin-port peers, WMI/RDP sessions, remote logons

Raw events are never stored: each file is streamed (rclone cat | gzip -dc),
reduced to counts plus a compact table of distinct items (for distinct and
"first time seen" features computed later), and discarded. Window size
defaults to 15 minutes.
"""
from __future__ import annotations

import hashlib
import re
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

try:                                   # 5-10x faster when available
    import orjson as _json
    loads = _json.loads
except ImportError:                    # pragma: no cover
    import json as _json
    loads = _json.loads

WINDOW = 900

FEATURES = {
    "traffic": ["flow_start", "flow_msg", "bytes_out", "bytes_in", "inbound", "outbound",
                "external", "internal", "dns_53", "web_80_443", "high_port", "ps_flows"],
    "behavior": ["shell_cmds", "encoded_ps", "ps_invoke_web", "process_create", "ps_or_cmd_create",
                 "office_child", "logon", "logoff", "interactive", "remote_logon", "rdp_logon",
                 "unlock", "admin_principal"],
    "privesc": ["thread_remote_create", "process_open", "lsass_open", "system_create",
                "uac_bypass_parent", "module_load", "susp_module", "token_like_cmd"],
    "files": ["file_create", "file_write", "file_delete", "file_modify", "file_rename",
              "temp_write", "exe_write", "script_write", "startup_write", "reg_add", "reg_edit",
              "reg_remove", "run_key", "env_windir"],
    "lateral": ["admin_port_out", "admin_port_in", "smb_out", "rpc_out", "winrm_out", "rdp_out",
                "rdp_in", "wmi_child", "psexec_like", "remote_session"],
}
# item kinds kept for distinct / first-seen features
ITEM_KINDS = ("dst_ip", "dst_port", "int_peer_admin", "principal", "image", "parent_child",
              "module", "file_dir", "reg_key")

INTERNAL = re.compile(r"^(142\.20\.|10\.|192\.168\.|172\.(1[6-9]|2\d|3[01])\.|127\.|0\.|::1|fe80)")
ADMIN_PORTS = {"135", "139", "445", "3389", "5985", "5986", "22"}
SUSP_MODULES = ("samlib.dll", "vaultcli.dll", "dbghelp.dll", "wdigest", "kerberos.dll",
                "netapi32.dll", "mimilib")
EXEC_EXT = (".exe", ".dll", ".bat", ".cmd", ".scr", ".sys")
SCRIPT_EXT = (".ps1", ".vbs", ".vbx", ".js", ".hta", ".psm1")
TOKEN_CMDS = ("getsystem", "token", "runas", "bypassuac", "invoke-mimikatz", "sekurlsa",
              "lsadump", "privilege::debug")

_DATE_CACHE: dict = {}


def to_epoch(ts: str) -> int:
    """'2019-09-23T11:23:29.123-04:00' -> seconds (local clock, as in the labels)."""
    d = ts[:10]
    base = _DATE_CACHE.get(d)
    if base is None:
        base = int((datetime.strptime(d, "%Y-%m-%d") - datetime(1970, 1, 1)).total_seconds())
        _DATE_CACHE[d] = base
    return base + int(ts[11:13]) * 3600 + int(ts[14:16]) * 60 + int(ts[17:19])


def host_name(h: str) -> str:
    return h.split(".")[0].lower()


def _h(s: str) -> int:
    return int.from_bytes(hashlib.blake2b(s.encode("utf-8", "ignore"), digest_size=8).digest(),
                          "little", signed=True)


def _base(p: str) -> str:
    p = p.replace("/", "\\").lower()
    return p.rsplit("\\", 1)[-1]


def _dir(p: str) -> str:
    p = p.replace("/", "\\").lower()
    p = re.sub(r"\\users\\[^\\]+", r"\\users\\<u>", p)
    return p.rsplit("\\", 1)[0][-80:]


class Extractor:
    """Accumulates counts and distinct items for one stream of events."""

    def __init__(self, window: int = WINDOW):
        self.window = window
        self.counts = {v: defaultdict(lambda n=len(f): [0] * n) for v, f in FEATURES.items()}
        self.idx = {v: {f: i for i, f in enumerate(fs)} for v, fs in FEATURES.items()}
        self.items: set = set()
        self.edges = defaultdict(int)      # (host, window, internal peer ip, dest port) -> flows
        self.own_ips = defaultdict(int)    # (host, ip) -> outbound flows (IP -> host map)
        self.events = 0
        self.bad = 0
        self.t_min = None
        self.t_max = None

    def add(self, view, key, feat, n=1):
        self.counts[view][key][self.idx[view][feat]] += n

    def item(self, key, kind, value):
        if value:
            self.items.add((key[0], key[1], kind, _h(value)))

    def feed(self, line):
        # fast path: the highest-volume event types are skipped (or counted)
        # without a full JSON parse
        if isinstance(line, str):
            line = line.encode()
        if b'"object":"THREAD"' in line and b"REMOTE_CREATE" not in line:
            self.events += 1
            return
        if b'"object":"FILE"' in line and b'"action":"READ"' in line:
            self.events += 1
            return
        if b'"object":"MODULE"' in line:
            self._module_fast(line)
            return
        try:
            e = loads(line)
            obj, act = e["object"], e["action"]
            host = host_name(e["hostname"])
            t = to_epoch(e["timestamp"])
        except Exception:
            self.bad += 1
            return
        self.events += 1
        self.t_min = t if self.t_min is None else min(self.t_min, t)
        self.t_max = t if self.t_max is None else max(self.t_max, t)
        key = (host, t // self.window)
        p = e.get("properties") or {}
        principal = (e.get("principal") or "").lower()
        img = _base(p.get("image_path") or "")

        if obj == "FLOW":
            dst, dport = p.get("dest_ip") or "", str(p.get("dest_port") or "")
            src = p.get("src_ip") or ""
            direction = p.get("direction") or ""
            if act == "START":
                self.add("traffic", key, "flow_start")
            elif act == "MESSAGE":
                self.add("traffic", key, "flow_msg")
                try:
                    size = int(p.get("size") or 0)
                except ValueError:
                    size = 0
                self.add("traffic", key, "bytes_out" if direction == "outbound" else "bytes_in",
                         size)
            if act not in ("START", "MESSAGE"):
                return
            self.add("traffic", key, "outbound" if direction == "outbound" else "inbound")
            peer = dst if direction == "outbound" else src
            internal = bool(INTERNAL.match(peer))
            self.add("traffic", key, "internal" if internal else "external")
            if dport == "53":
                self.add("traffic", key, "dns_53")
            elif dport in ("80", "443", "8080", "8443"):
                self.add("traffic", key, "web_80_443")
            elif dport.isdigit() and int(dport) >= 1024:
                self.add("traffic", key, "high_port")
            if img.startswith("powershell"):
                self.add("traffic", key, "ps_flows")
            if act == "START":
                self.item(key, "dst_ip", peer)
                if direction == "outbound":
                    self.item(key, "dst_port", dport)
                    if src and not src.startswith("127."):
                        self.own_ips[(host, src)] += 1
                    if internal and not peer.startswith("127."):
                        self.edges[(host, key[1], peer, dport if dport in ADMIN_PORTS
                                    else "other")] += 1
            if dport in ADMIN_PORTS and internal and act == "START":
                out = direction == "outbound"
                self.add("lateral", key, "admin_port_out" if out else "admin_port_in")
                if out:
                    self.add("lateral", key, {"445": "smb_out", "139": "smb_out", "135": "rpc_out",
                                              "5985": "winrm_out", "5986": "winrm_out",
                                              "3389": "rdp_out"}.get(dport, "rpc_out"))
                    self.item(key, "int_peer_admin", peer)
                elif dport == "3389":
                    self.add("lateral", key, "rdp_in")
            return

        if obj == "SHELL":
            self.add("behavior", key, "shell_cmds")
            pay = (p.get("payload") or "").lower() + (p.get("context_info") or "").lower()
            if "-encodedcommand" in pay or " -enc " in pay:
                self.add("behavior", key, "encoded_ps")
            if "downloadstring" in pay or "invoke-webrequest" in pay or "net.webclient" in pay:
                self.add("behavior", key, "ps_invoke_web")
            if any(c in pay for c in TOKEN_CMDS):
                self.add("privesc", key, "token_like_cmd")
            if "administrator" in principal or "admin" in principal:
                self.add("behavior", key, "admin_principal")
            self.item(key, "principal", principal)
            return

        if obj == "USER_SESSION":
            a = {"LOGIN": "logon", "LOGOUT": "logoff", "INTERACTIVE": "interactive",
                 "REMOTE": "remote_logon", "RDP": "rdp_logon", "UNLOCK": "unlock"}.get(act)
            if a:
                self.add("behavior", key, a)
            if act in ("REMOTE", "RDP"):
                self.add("lateral", key, "remote_session")
            self.item(key, "principal", (p.get("user") or principal).lower())
            return

        if obj == "PROCESS":
            cmd = (p.get("command_line") or "").lower()
            parent = _base(p.get("parent_image_path") or "")
            user = (p.get("user") or principal).lower()
            if act == "CREATE":
                self.add("behavior", key, "process_create")
                if img in ("powershell.exe", "cmd.exe", "pwsh.exe") or "powershell" in img:
                    self.add("behavior", key, "ps_or_cmd_create")
                if parent in ("winword.exe", "excel.exe", "outlook.exe", "powerpnt.exe"):
                    self.add("behavior", key, "office_child")
                if "system" in user and parent not in ("services.exe", "smss.exe", "wininit.exe",
                                                       "svchost.exe", "csrss.exe"):
                    self.add("privesc", key, "system_create")
                if parent in ("eventvwr.exe", "fodhelper.exe", "sdclt.exe", "computerdefaults.exe"):
                    self.add("privesc", key, "uac_bypass_parent")
                if parent == "wmiprvse.exe":
                    self.add("lateral", key, "wmi_child")
                if parent in ("psexesvc.exe",) or img == "psexesvc.exe":
                    self.add("lateral", key, "psexec_like")
                if "-encodedcommand" in cmd or " -enc " in cmd:
                    self.add("behavior", key, "encoded_ps")
                self.item(key, "image", img)
                self.item(key, "parent_child", parent + ">" + img)
                self.item(key, "principal", user)
            elif act == "OPEN":
                self.add("privesc", key, "process_open")
                if "lsass" in img or "lsass" in cmd:
                    self.add("privesc", key, "lsass_open")
            return

        if obj == "THREAD":
            if act == "REMOTE_CREATE":
                self.add("privesc", key, "thread_remote_create")
            return

        if obj == "MODULE":
            self.add("privesc", key, "module_load")
            mod = _base(p.get("module_path") or "")
            if any(s in mod for s in SUSP_MODULES):
                self.add("privesc", key, "susp_module")
            self.item(key, "module", mod)
            return

        if obj == "FILE":
            if act == "READ":
                return
            path = (p.get("file_path") or p.get("new_path") or "").lower()
            f = {"CREATE": "file_create", "WRITE": "file_write", "DELETE": "file_delete",
                 "MODIFY": "file_modify", "RENAME": "file_rename"}.get(act)
            if f:
                self.add("files", key, f)
            if act in ("CREATE", "WRITE", "RENAME"):
                if "\\temp\\" in path or "\\tmp\\" in path:
                    self.add("files", key, "temp_write")
                if path.endswith(EXEC_EXT):
                    self.add("files", key, "exe_write")
                if path.endswith(SCRIPT_EXT):
                    self.add("files", key, "script_write")
                if "\\startup\\" in path or "\\start menu\\" in path:
                    self.add("files", key, "startup_write")
                self.item(key, "file_dir", _dir(path))
            return

        if obj == "REGISTRY":
            k = (p.get("key") or "").lower()
            f = {"ADD": "reg_add", "EDIT": "reg_edit", "REMOVE": "reg_remove"}.get(act)
            if f:
                self.add("files", key, f)
            if "\\currentversion\\run" in k or "\\currentversion\\debug" in k:
                self.add("files", key, "run_key")
            if "\\environment" in k and (p.get("value") or "").lower() == "windir":
                self.add("files", key, "env_windir")
            self.item(key, "reg_key", re.sub(r"s-1-5-21-[\d-]+", "<sid>", k)[:120])
            return

    @staticmethod
    def _field(line: bytes, name: bytes):
        i = line.find(b'"' + name + b'":"')
        if i < 0:
            return None
        i += len(name) + 4
        j = line.find(b'"', i)
        return line[i:j].decode("utf-8", "ignore")

    def _module_fast(self, line: bytes):
        h, ts = self._field(line, b"hostname"), self._field(line, b"timestamp")
        if not h or not ts:
            self.bad += 1
            return
        self.events += 1
        try:
            t = to_epoch(ts)
        except ValueError:
            self.bad += 1
            return
        key = (host_name(h), t // self.window)
        self.add("privesc", key, "module_load")
        mod = _base((self._field(line, b"module_path") or "").replace("\\\\", "\\"))
        if any(x in mod for x in SUSP_MODULES):
            self.add("privesc", key, "susp_module")
        self.item(key, "module", mod)

    def frames(self) -> dict:
        out = {}
        for view, d in self.counts.items():
            if not d:
                continue
            hosts, wins = zip(*d.keys())
            df = pd.DataFrame(list(d.values()), columns=FEATURES[view])
            df.insert(0, "window", np.asarray(wins, np.int64))
            df.insert(0, "host", list(hosts))
            out[view] = df
        if self.edges:
            h, w, ip, port = zip(*self.edges.keys())
            out["edges"] = pd.DataFrame({"host": list(h), "window": np.asarray(w, np.int64),
                                         "peer_ip": list(ip), "port": list(port),
                                         "flows": np.asarray(list(self.edges.values()), np.int64)})
        if self.own_ips:
            h, ip = zip(*self.own_ips.keys())
            out["ips"] = pd.DataFrame({"host": list(h), "ip": list(ip),
                                       "flows": np.asarray(list(self.own_ips.values()), np.int64)})
        if self.items:
            h, w, k, v = zip(*self.items)
            out["items"] = pd.DataFrame({"host": list(h), "window": np.asarray(w, np.int64),
                                         "kind": list(k), "item": np.asarray(v, np.int64)})
        return out

    def write(self, out_dir: Path, tag: str) -> dict:
        out_dir = Path(out_dir)
        stats = {"events": self.events, "bad_lines": self.bad, "t_min": self.t_min,
                 "t_max": self.t_max}
        for name, df in self.frames().items():
            d = out_dir / name
            d.mkdir(parents=True, exist_ok=True)
            df.to_parquet(d / f"{tag}.parquet", index=False)
            stats[f"rows_{name}"] = len(df)
        return stats


def extract_stream(stream, out_dir: Path, tag: str, window: int = WINDOW,
                   progress_every: int = 0) -> dict:
    ex = Extractor(window)
    for i, line in enumerate(stream):
        ex.feed(line)
        if progress_every and i and i % progress_every == 0:
            print(f"  {tag}: {i:,} events", file=sys.stderr, flush=True)
    return ex.write(out_dir, tag)
