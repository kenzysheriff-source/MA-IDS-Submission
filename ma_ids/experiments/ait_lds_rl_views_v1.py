"""Real AIT-LDS window observations for new five-perspective RL pilot.

These are NEW perspective names, NOT the original five MA-IDS specialists.
Every input derives from a real host log line; annotations are used only as
training rewards or independent validation/test truth. Separate hosts.
"""
from __future__ import annotations
from collections import defaultdict
from math import log1p
import re
from pathlib import Path
import importlib.util

NAMES=("http_activity","http_error","auth_access","auth_privilege","mail_transport")
KEYS={
    "http_activity":("all","get","post","unique_paths","ip_tokens"),
    "http_error":("all","http_4xx","http_5xx","http_3xx","error_word"),
    "auth_access":("all","failed","accepted","sshd","invalid"),
    "auth_privilege":("all","sudo","su","root","pam"),
    "mail_transport":("all","exim_id","deliver","reject","defer"),
}
REQUIRED_VIEW={
    "http_activity":"apache","http_error":"apache",
    "auth_access":"auth","auth_privilege":"auth","mail_transport":"exim",
}
CORE_PATH=Path(__file__).resolve().parents[2]/"scripts/run_ait_lds_matched_pilot_v1.py"
_HTTP_STATUS=re.compile(r'\s([1-5]\d{2})\s+(?:\d+|-)\b')
_HTTP_PATH=re.compile(r'"(?:GET|POST|PUT|DELETE|HEAD|OPTIONS|PATCH)\s+(\S+)')
def core():
    spec=importlib.util.spec_from_file_location("ait_lds_raw_reader",CORE_PATH)
    mod=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

def extract(view,text):
    """No label or campaign-specific attack keywords used as an input."""
    lower=text.lower()
    if view=="apache":
        status=_HTTP_STATUS.search(text)
        code=int(status.group(1)) if status else 0
        match=_HTTP_PATH.search(text)
        return {
            "all":1,"get":int('"get ' in lower),
            "post":int('"post ' in lower),
            "unique_paths":int(match is not None),
            "ip_tokens":lower.count("ipaddr"),
            "http_4xx":int(400<=code<500),
            "http_5xx":int(500<=code<600),
            "http_3xx":int(300<=code<400),
            "error_word":int("error" in lower or "denied" in lower),
        }
    if view=="auth":
        return {
            "all":1,"failed":int("failed" in lower or "failure" in lower),
            "accepted":int("accepted" in lower or "success" in lower),
            "sshd":int("sshd" in lower),
            "invalid":int("invalid" in lower),
            "sudo":int("sudo" in lower),"su":int("su[" in lower),
            "root":int("root" in lower),"pam":int("pam_" in lower),
        }
    if view=="exim":
        return {"all":1,
            "exim_id":int(" <=" in text or " =>" in text),
            "deliver":int(" =>" in text or " completed" in lower),
            "reject":int("reject" in lower or "rejected" in lower),
            "defer":int("defer" in lower or " == " in text)}
    raise ValueError("Unsupported source view")

def bucket(dt,minutes):
    return dt.replace(minute=dt.minute-dt.minute%minutes,second=0,microsecond=0).isoformat()

def windows(root,host,label,minutes=5):
    if minutes not in (1,5,15,30,60):raise ValueError("Unsupported window minutes")
    if host not in core().HOSTS:raise ValueError("Unknown host identity")
    raw=core()
    groups=defaultdict(lambda:{"label":0,"stages":set(),"perspectives":{}})
    counts={"no_timestamp":0,"rows":0,"positive_rows":0}
    for view in raw.VIEWS:
        for number,text,y,stage,dt in raw.iter_records(root,host,view,label):
            counts["rows"]+=1
            counts["positive_rows"]+=y
            if dt is None:
                counts["no_timestamp"]+=1
                continue
            k=bucket(dt,minutes)
            g=groups[k]
            g["label"]=max(g["label"],y)
            if y:g["stages"].add(stage)
            measures=extract(view,text)
            for agent in NAMES:
                if REQUIRED_VIEW[agent]!=view:continue
                dest=g["perspectives"].setdefault(agent,{k:0 for k in KEYS[agent]})
                for field in KEYS[agent]:
                    dest[field]+=measures.get(field,0)
    result=[]
    for time,g in sorted(groups.items()):
        x={}
        availability={}
        for name in NAMES:
            v=g["perspectives"].get(name)
            availability[name]=bool(v and v.get("all",0)>0)
            x[name]=[log1p(float(v.get(k,0))) if v else 0. for k in KEYS[name]]
        result.append({"window":time,"y":g["label"],"stages":sorted(g["stages"]),
                       "features":x,"available":availability})
    return result,counts
