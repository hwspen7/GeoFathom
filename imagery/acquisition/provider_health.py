"""Passive transport telemetry and acquisition-local circuit state."""

from collections import OrderedDict
from threading import Lock
from urllib.parse import urlsplit
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
import time

_lock = Lock()
_totals = OrderedDict()


def origin(url):
    u = urlsplit(url)
    if u.scheme != "https" or not u.hostname or u.username or u.password:
        raise ValueError(
            "Health observations require a registered HTTPS origin."
        )
    return u.hostname.lower()


def cooldown(value):
    if not isinstance(value, str) or len(value) > 128:
        return 30.0
    value = value.strip()
    if value.isascii() and value.isdecimal() and len(value) <= 12:
        return float(value)
    try:
        stamp = parsedate_to_datetime(value)
        if stamp.tzinfo is None:
            return 30.0
        return max(0.0, (stamp - datetime.now(timezone.utc)).total_seconds())
    except (TypeError, ValueError, OverflowError):
        return 30.0


def record(url, status, elapsed):
    try:
        key = origin(url)
    except ValueError:
        return
    with _lock:
        row = _totals.pop(
            key,
            {
                "requests": 0,
                "successful_transfers": 0,
                "http_404": 0,
                "http_429": 0,
                "service_errors": 0,
                "transport_errors": 0,
                "other_errors": 0,
            },
        )
        row["requests"] += 1
        bucket = (
            "successful_transfers"
            if status in (200, 206)
            else "http_404"
            if status == 404
            else "http_429"
            if status == 429
            else "service_errors"
            if status >= 500
            else "transport_errors"
            if status == 0
            else "other_errors"
        )
        row[bucket] += 1
        row.update(
            last_status=status,
            last_elapsed_seconds=round(max(0.0, float(elapsed)), 3),
            last_observed_utc=datetime.now(timezone.utc).isoformat(),
        )
        _totals[key] = row
        while len(_totals) > 64:
            _totals.popitem(last=False)


def snapshot():
    with _lock:
        rows = [{"origin": key, **row} for key, row in _totals.items()]
    return {
        "schema": "geofathom-provider-health-1",
        "observations": rows,
        "qualification": "Process-local observed transport outcomes; successful bytes do not certify source physics or coverage.",
    }


class Circuit:

    def __init__(self, clock=None):
        self.clock = clock or time.monotonic
        self.states = {}

    def remaining(self, url):
        return max(
            0.0,
            self.states.get(origin(url), {}).get("until", 0.0) - self.clock(),
        )

    def observe(self, url, status, retry_after=None):
        row = self.states.setdefault(origin(url), {"failures": 0, "until": 0.0})
        if status in (200, 206):
            row["failures"] = 0
        elif status == 429:
            row["until"] = max(
                row["until"], self.clock() + cooldown(retry_after)
            )
        elif status == 0 or status >= 500:
            row["failures"] += 1
            if row["failures"] >= 2:
                row["until"] = max(row["until"], self.clock() + 60.0)
        # 404 is object-specific. Never clear a live rate-limit cooldown.


def classify_failure(error):
    """Stable, sanitized provider failure semantics; never exposes signed URLs."""
    import httpx

    status = getattr(error, "status", None)
    if isinstance(error, httpx.HTTPStatusError):
        status = error.response.status_code
    if type(status) is int:
        if status in (401, 403):
            kind, retryable = "provider_access_denied", False
        elif status == 429:
            kind, retryable = "provider_rate_limited", True
        elif status >= 500:
            kind, retryable = "provider_service_error", True
        elif status == 404:
            kind, retryable = "source_not_found", False
        else:
            kind, retryable = "provider_http_error", False
        return {
            "status": kind,
            "http_status": status,
            "retryable": retryable,
            "reason": "HTTP " + str(status),
        }
    if isinstance(error, (httpx.TimeoutException, TimeoutError)):
        return {
            "status": "provider_timeout",
            "retryable": True,
            "reason": type(error).__name__,
        }
    if isinstance(error, httpx.TransportError):
        return {
            "status": "provider_transport_error",
            "retryable": True,
            "reason": type(error).__name__,
        }
    from pyproj.exceptions import ProjError

    if isinstance(error, ProjError):
        return {
            "status": "crs_conflict_or_invalid_projection",
            "retryable": False,
            "reason": type(error).__name__,
        }
    return {
        "status": "source_validation_failed",
        "retryable": False,
        "reason": type(error).__name__,
    }
