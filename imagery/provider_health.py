"""Passive transport telemetry and acquisition-local circuit state."""
from collections import OrderedDict
from threading import Lock
from urllib.parse import urlsplit
from datetime import datetime,timezone
from email.utils import parsedate_to_datetime
import time

_lock=Lock()
_totals=OrderedDict()


def origin(url):
    u=urlsplit(url)
    if u.scheme!="https" or not u.hostname or u.username or u.password:
        raise ValueError("Health observations require a registered HTTPS origin.")
    return u.hostname.lower()


def cooldown(value):
    if not isinstance(value,str) or len(value)>128:return 30.
    value=value.strip()
    if value.isascii() and value.isdecimal() and len(value)<=12:return float(value)
    try:
        stamp=parsedate_to_datetime(value)
        if stamp.tzinfo is None:return 30.
        return max(0.,(stamp-datetime.now(timezone.utc)).total_seconds())
    except (TypeError,ValueError,OverflowError):return 30.


def record(url,status,elapsed):
    try:key=origin(url)
    except ValueError:return
    with _lock:
        row=_totals.pop(key,{"requests":0,"successful_transfers":0,"http_404":0,"http_429":0,"service_errors":0,"transport_errors":0,"other_errors":0})
        row["requests"]+=1
        bucket=("successful_transfers" if status in (200,206) else
                "http_404" if status==404 else "http_429" if status==429 else
                "service_errors" if status>=500 else "transport_errors" if status==0 else "other_errors")
        row[bucket]+=1
        row.update(last_status=status,last_elapsed_seconds=round(max(0.,float(elapsed)),3),
                   last_observed_utc=datetime.now(timezone.utc).isoformat())
        _totals[key]=row
        while len(_totals)>64:_totals.popitem(last=False)


def snapshot():
    with _lock:rows=[{"origin":key,**row} for key,row in _totals.items()]
    return {"schema":"geofathom-provider-health-1","observations":rows,
            "qualification":"Process-local observed transport outcomes; successful bytes do not certify source physics or coverage."}


class Circuit:
    def __init__(self,clock=None):
        self.clock=clock or time.monotonic
        self.states={}

    def remaining(self,url):
        return max(0.,self.states.get(origin(url),{}).get("until",0.)-self.clock())

    def observe(self,url,status,retry_after=None):
        row=self.states.setdefault(origin(url),{"failures":0,"until":0.})
        if status in (200,206):row["failures"]=0
        elif status==429:
            row["until"]=max(row["until"],self.clock()+cooldown(retry_after))
        elif status==0 or status>=500:
            row["failures"]+=1
            if row["failures"]>=2:row["until"]=max(row["until"],self.clock()+60.)
        # 404 is object-specific. Never clear a live rate-limit cooldown.
