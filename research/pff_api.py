"""Minimal PFF API client with a permanent on-disk cache, so every response is paid for once.

Every successful response is saved under research/cache/pff/ (gitignored: PFF data is licensed to the subscriber and stays out
of the public repo) at a path built from the endpoint and its parameters. A later call with the same endpoint and parameters
reads the file and never touches the API. Errors are not cached, so a fixed key or a retry later still works.

Budget guards (the per-minute limits are unpublished):
  * no automatic retries;
  * any non-200 stops the run (PffStop), so one bad call does not cascade into many;
  * every live call's rate-limit headers are appended to research/cache/pff/_ratelimit.log, so the budget can be read off later;
  * a call is refused when the last seen remaining budget is at or below MIN_REMAINING, until the last seen reset time passes.

Key: PFF_API_KEY in the repo .env, loaded here and never printed.
"""
from __future__ import annotations

import json
import os
import time
from datetime import datetime, timezone

import requests
from dotenv import load_dotenv

BASE = "https://api.pff.com"
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CACHE = os.path.join(ROOT, "research", "cache", "pff")
LOG = os.path.join(CACHE, "_ratelimit.log")
MIN_REMAINING = 2

_last = {"remaining": None, "reset": None}


class PffStop(RuntimeError):
    """Raised on any non-200 or when the budget guard refuses a call. status = HTTP status (None for the guard)."""

    def __init__(self, msg: str, status: int | None = None):
        super().__init__(msg)
        self.status = status


class PffPartial(RuntimeError):
    """A 200 whose table is missing required columns. PFF returns this instead of an error when a slow report outlives its
    session credential (per the API spec), so it is not cached; a rerun usually gets the full table."""


def wait_for_budget(keep: int = 10) -> None:
    """Sleep until the window resets if the last seen remaining budget is at or below keep. PFF's windows are fixed one-minute
    windows resetting on the minute (confirmed from the headers 2026-12-10: limit 100)."""
    if _last["remaining"] is not None and _last["remaining"] <= keep:
        pause = (_last["reset"] or 0) - time.time() + 1
        if pause > 0:
            print(f"  pacing: {_last['remaining']} calls left, sleeping {pause:.0f}s for the window reset")
            time.sleep(pause)
        _last["remaining"] = None


def _cache_path(path: str, params: dict) -> str:
    """research/cache/pff/<endpoint path>/<k1=v1_k2=v2>.json, params sorted so the same request always maps to the same file."""
    name = "_".join(f"{k}={params[k]}" for k in sorted(params)) or "_"
    return os.path.join(CACHE, *path.strip("/").replace("{", "").replace("}", "").split("/"), name + ".json")


def cached(path: str, **params) -> bool:
    return os.path.exists(_cache_path(path, params))


def get(path: str, require: tuple[str, ...] = (), **params) -> dict:
    """JSON body for path+params, from the cache if present, otherwise one live call (then cached). require: column keys a v2
    report table must contain before it is cached (guards against PFF's silent partial tables)."""
    fp = _cache_path(path, params)
    if os.path.exists(fp):
        with open(fp, encoding="utf-8") as f:
            return json.load(f)
    if _last["remaining"] is not None and _last["remaining"] <= MIN_REMAINING and time.time() < (_last["reset"] or 0):
        raise PffStop(f"budget guard: {_last['remaining']} calls left until reset at {_last['reset']}")
    load_dotenv(os.path.join(ROOT, ".env"))
    key = os.environ.get("PFF_API_KEY")
    if not key:
        raise PffStop("PFF_API_KEY is not set in nfl-hub/.env")
    r = requests.get(BASE + path, params=params, timeout=120,
                     headers={"Authorization": f"Bearer {key}", "Accept": "application/json"})
    lim = {k: r.headers.get(f"x-ratelimit-{k}") for k in ("limit", "remaining", "reset")}
    os.makedirs(CACHE, exist_ok=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(json.dumps({"at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "path": path, "params": params,
                            "status": r.status_code, **lim, "retry_after": r.headers.get("Retry-After")}) + "\n")
    if lim["remaining"] is not None:
        _last["remaining"], _last["reset"] = int(lim["remaining"]), float(lim["reset"] or 0)
    print(f"  live call {path} {params} -> {r.status_code}; rate limit {lim}")
    if r.status_code != 200:
        raise PffStop(f"{r.status_code} on {path}: {r.text[:500]}", r.status_code)
    body = r.json()
    if require:
        keys = {c.get("key") for c in body.get("columns", []) if isinstance(c, dict)}
        missing = [k for k in require if k not in keys]
        if missing:
            raise PffPartial(f"{path} {params}: missing columns {missing} ({len(keys)} returned); not cached")
    os.makedirs(os.path.dirname(fp), exist_ok=True)
    with open(fp, "w", encoding="utf-8") as f:
        json.dump(body, f)
    return body
