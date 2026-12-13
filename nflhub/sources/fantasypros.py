"""FantasyPros weekly projections + Expert Consensus Rankings.

Verified endpoints (shared with the ff-draft-edge project):
    base:  https://api.fantasypros.com/public/v2/json
    auth:  x-api-key header
    GET /nfl/{season}/projections        ?position=ALL&week=N&scoring=PPR|HALF|STD
    GET /nfl/{season}/consensus-rankings ?position=ALL&week=N&scoring=...&type=weekly

The API has no league sync and no lineup read/write; it is a data feed only. The
"what FantasyPros would start" lineup is computed locally in nflhub/optimizer.py from
these numbers applied to the roster we already pull from Yahoo/ESPN.

A non-production key truncates every board to 10 rows (`count` > len(players)); that case
raises FreeTierLimited so we never optimize off a partial board.
"""

from __future__ import annotations

import logging
import re
from typing import Any, Optional

import requests

from ..config import Config

log = logging.getLogger(__name__)
TIMEOUT = 30

_SUFFIX = re.compile(r"\b(jr|sr|ii|iii|iv|v)\b\.?", re.IGNORECASE)
_NONWORD = re.compile(r"[^a-z0-9 ]")


class FreeTierLimited(RuntimeError):
    pass


def _norm_name(name: str) -> str:
    n = (name or "").lower().replace(".", "").replace("'", "").replace("-", " ")
    n = _SUFFIX.sub("", n)
    n = _NONWORD.sub("", n)
    return re.sub(r"\s+", " ", n).strip()


def _session(cfg: Config) -> requests.Session:
    s = requests.Session()
    s.headers.update({"x-api-key": cfg.fantasypros.api_key, "Accept": "application/json"})
    return s


def _get(cfg: Config, sess: requests.Session, path: str, params: dict[str, Any]) -> dict:
    url = f"{cfg.fantasypros.base_url}/{path.lstrip('/')}"
    resp = sess.get(url, params=params, timeout=TIMEOUT)
    if resp.status_code != 200:
        raise RuntimeError(f"GET {resp.url} -> {resp.status_code}: {resp.text[:200]}")
    data = resp.json()
    rows = data.get("players")
    count = data.get("count")
    if isinstance(rows, list) and count is not None:
        try:
            if len(rows) < int(count):
                raise FreeTierLimited(
                    f"{resp.url} returned {len(rows)}/{count} rows (tier={data.get('tier')!r}); "
                    "a production FantasyPros key is required."
                )
        except (TypeError, ValueError):
            pass
    return data


def _points(stats: dict, scoring: str) -> Optional[float]:
    if not isinstance(stats, dict):
        return None
    order = {
        "PPR": ("points_ppr", "points", "points_half"),
        "HALF": ("points_half", "points_ppr", "points"),
        "STD": ("points", "points_half", "points_ppr"),
    }.get(scoring, ("points_ppr", "points", "points_half"))
    for k in order:
        v = stats.get(k)
        if v not in (None, "", "0", 0):
            try:
                return float(v)
            except (TypeError, ValueError):
                continue
    return None


def _index(rows: list[dict], value_fn) -> dict[str, dict]:
    """Multi-key index so a roster player can be matched by id, name+team, name, or team-DST."""
    idx: dict[str, dict] = {}
    for r in rows:
        rec = value_fn(r)
        if rec is None:
            continue
        name = r.get("player_name") or r.get("name") or ""
        team = (r.get("player_team_id") or r.get("team_id") or r.get("team") or "").upper()
        pos = (r.get("player_position_id") or r.get("position_id") or r.get("position") or "").upper()
        yid = r.get("player_yahoo_id") or r.get("yahoo_id")
        nn = _norm_name(name)
        keys = [f"n:{nn}"]
        if team:
            keys.append(f"nt:{nn}:{team}")
        if yid:
            keys.append(f"y:{yid}")
        if pos in {"DST", "DEF"} and team:
            keys.append(f"def:{team}")
        for k in keys:
            idx.setdefault(k, rec)
    return idx


def weekly_projections(cfg: Config, season: int, week: int, scoring: str) -> dict[str, dict]:
    sess = _session(cfg)
    data = _get(cfg, sess, f"nfl/{season}/projections",
                {"position": "ALL", "week": week, "scoring": scoring})
    return _index(
        data.get("players", []),
        lambda r: (
            {"points": _points(r.get("stats", {}), scoring), "src": "fp"}
            if _points(r.get("stats", {}), scoring) is not None
            else None
        ),
    )


def weekly_ecr(cfg: Config, season: int, week: int, scoring: str) -> dict[str, dict]:
    sess = _session(cfg)
    data = _get(cfg, sess, f"nfl/{season}/consensus-rankings",
                {"position": "ALL", "week": week, "scoring": scoring, "type": "weekly"})

    def rec(r: dict) -> Optional[dict]:
        try:
            ecr = int(float(r.get("rank_ecr"))) if r.get("rank_ecr") not in (None, "") else None
        except (TypeError, ValueError):
            ecr = None
        return {"ecr": ecr, "tier": r.get("tier"), "pos_rank": r.get("pos_rank")}

    return _index(data.get("players", []), rec)


def _lookup(idx: dict[str, dict], player: dict) -> Optional[dict]:
    nn = _norm_name(player.get("name", ""))
    team = (player.get("pro_team") or "").upper()
    pos = (player.get("position") or "").upper()
    for key in (
        f"y:{player.get('yahoo_id')}" if player.get("yahoo_id") else None,
        f"nt:{nn}:{team}" if team else None,
        f"def:{team}" if ("DEF" in pos or "D/ST" in pos or "DST" in pos) and team else None,
        f"n:{nn}",
    ):
        if key and key in idx:
            return idx[key]
    return None


def enrich(payload: dict, proj: dict[str, dict], ecr: dict[str, dict]) -> int:
    """Attach fp_points / fp_ecr / fp_tier to every starter and bench player. Returns match count."""
    matched = 0
    for group in ("starters", "bench"):
        for p in payload.get(group, []):
            pr = _lookup(proj, p)
            er = _lookup(ecr, p)
            if pr and pr.get("points") is not None:
                p["fp_points"] = round(float(pr["points"]), 2)
                matched += 1
            if er:
                p["fp_ecr"] = er.get("ecr")
                p["fp_tier"] = er.get("tier")
    return matched


# --- QB-health fantasy-gap support (team_ratings.qb_fantasy_gap_data) --------------------
#
# Everything below is a SECOND, independent consumer of the same FantasyPros API, for a
# completely different purpose: team_ratings.py's QB-health correction (validated additive
# in research/edge_signal_test_v49/v50_fantasypros_qb_gap*.py), not the fantasy-pool lineup
# optimizer above. Deliberately uses its OWN auth (a direct os.environ read) instead of the
# Config-based _session()/_get() above -- team_ratings.refresh(store, injuries=...) has no
# Config object in its call chain (team_ratings.py is architecturally independent of
# nflhub.config throughout, reading every other external source the same direct way), and
# retrofitting that would be a much larger, riskier change than two small auth paths
# coexisting in one file for two different callers.
import json
import os
import time

import pandas as pd

_DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data", "team_ratings")
_API_KEY_ENV = os.environ.get("FANTASYPROS_API_KEY", "")
_ID_CROSSWALK_URL = "https://raw.githubusercontent.com/dynastyprocess/data/master/files/db_playerids.csv"
FIRST_SEASON = 2017  # FantasyPros weekly projection history this correction trusts -- see
# research/edge_signal_test_v48's own data-integrity check (Puka Nacua's week-1 2023
# projection, 4.67 points/84th among WRs before his real breakout -- genuinely pre-game, not
# hindsight-informed) for why this is trusted at all; not tested/used before 2017.


def id_crosswalk() -> dict[str, int]:
    """gsis_id -> FantasyPros fpid. Cached permanently once fetched (a player's id mapping
    doesn't change); community-maintained (dynastyprocess), the same source nfl_data_py.
    import_ids() wraps -- fetched directly here instead of adding nfl_data_py as a
    dependency nfl-hub otherwise has no use for."""
    path = os.path.join(_DATA_DIR, "fantasypros_id_crosswalk.parquet")
    if os.path.exists(path):
        df = pd.read_parquet(path)
    else:
        df = pd.read_csv(_ID_CROSSWALK_URL, usecols=["gsis_id", "fantasypros_id"])
        os.makedirs(_DATA_DIR, exist_ok=True)
        df.to_parquet(path)
    df = df.dropna(subset=["gsis_id", "fantasypros_id"])
    return dict(zip(df["gsis_id"], df["fantasypros_id"].astype(int)))


QB_FETCH_PAUSE_S = 1.0  # spacing between weekly calls; a back-to-back burst drew HTTP 429s (2026-12-09/10)
QB_429_RETRIES = 2


def _fetch_qb_week(season: int, week: int) -> list[dict]:
    if not _API_KEY_ENV:
        return []
    try:
        # Retry a rate-limited (429) call after the server's Retry-After, else a growing wait.
        for attempt in range(QB_429_RETRIES + 1):
            resp = requests.get(
                "https://api.fantasypros.com/public/v2/json" + f"/nfl/{season}/projections",
                params={"position": "QB", "week": week, "scoring": "HALF"},
                headers={"x-api-key": _API_KEY_ENV, "Accept": "application/json"},
                timeout=TIMEOUT,
            )
            if resp.status_code != 429 or attempt == QB_429_RETRIES:
                break
            retry_after = resp.headers.get("Retry-After", "")
            wait = float(retry_after) if retry_after.isdigit() else 5.0 * (attempt + 1)
            log.info("FantasyPros 429 for %s wk%s; retrying in %.0fs (Retry-After=%r)", season, week, wait, retry_after)
            time.sleep(min(wait, 60.0))
        resp.raise_for_status()
        data = resp.json()
    except Exception:  # noqa: BLE001 -- best-effort, same soft-fail convention as team_ratings.py
        log.warning("FantasyPros QB projections fetch failed for %s wk%s", season, week, exc_info=True)
        return []
    rows = []
    for p in data.get("players") or []:
        stats = p.get("stats") or {}
        pts = stats.get("points_half")
        if p.get("fpid") is not None and pts is not None:
            rows.append({"season": season, "week": week, "fpid": int(p["fpid"]), "points": float(pts)})
    return rows


# Current-season weeks are kept in the kv table between runs (the CI runner's disk doesn't
# persist), and each (season, week) is fetched at most once per process -- refresh() and
# refresh_historical() both call qb_fantasy_gap_data() in the same run.
_store = None
_run_memo: dict[tuple[int, int], list[dict]] = {}
# Latest current_week seen per season this process. The frozen-week snapshot path calls in
# with an older week as "current_week"; that week should come from kv, not be re-fetched.
_live_week: dict[int, int] = {}


def use_store(store) -> None:
    """Let qb_projections_by_season() read/write current-season weeks in the kv table."""
    global _store
    _store = store


def _kv_key(season: int) -> str:
    return f"fantasypros_qb_proj_{season}"


def _kv_load(season: int) -> dict[int, list[dict]]:
    """{week: rows} saved by earlier runs; stored as {"week": [[fpid, points], ...]}."""
    if _store is None:
        return {}
    raw = _store.kv_get(_kv_key(season))
    if not raw:
        return {}
    return {
        int(w): [{"season": season, "week": int(w), "fpid": int(f), "points": float(pts)} for f, pts in rows]
        for w, rows in json.loads(raw).items()
    }


def _kv_save(season: int, by_week: dict[int, list[dict]]) -> None:
    if _store is None:
        return
    payload = {str(w): [[int(r["fpid"]), float(r["points"])] for r in rows] for w, rows in sorted(by_week.items())}
    try:
        _store.kv_set(_kv_key(season), json.dumps(payload, separators=(",", ":")))
    except Exception:  # noqa: BLE001 -- a cache write failing shouldn't fail the rebuild
        log.warning("saving FantasyPros QB projections to kv failed for %s", season, exc_info=True)


def qb_projections_by_season(season: int, current_season: int, current_week: int) -> dict[tuple[int, int], float]:
    """{(week, fpid): projected half-PPR points} for every QB, every week of `season`.

    Completed seasons: one parquet per season, committed to the repo. Current season: weeks
    saved in kv by earlier runs are reused, so a daily rebuild normally fetches only the
    current week. The current week is always re-fetched (once per run) because its projection
    moves with injury news, and its latest fetch is saved so it's already on hand once the
    week is past. Soft-fails to no data per missing week (no adjustment, same as "no change
    this week") rather than raising -- this correction is additive on top of an
    already-complete model, not something refresh() should ever hard-fail over."""
    path = os.path.join(_DATA_DIR, f"fantasypros_qb_proj_{season}.parquet")
    cached = pd.read_parquet(path) if os.path.exists(path) else pd.DataFrame(columns=["season", "week", "fpid", "points"])
    is_complete_season = season < current_season
    if is_complete_season and not cached.empty:
        return {(int(r.week), int(r.fpid)): r.points for r in cached.itertuples(index=False)}

    last_week = 18 if is_complete_season or season != current_season else current_week
    live_week = None
    if season == current_season:
        live_week = _live_week[season] = max(_live_week.get(season, 0), current_week)
    by_week: dict[int, list[dict]] = {int(w): g.to_dict("records") for w, g in cached.groupby("week")} if not cached.empty else {}
    saved = _kv_load(season)
    for w, rows in saved.items():
        if w != live_week:
            by_week.setdefault(w, rows)

    # Current week first: it's the one week qb_fantasy_health depends on, so it shouldn't be
    # the call that lands after a burst.
    todo = sorted((w for w in range(1, last_week + 1) if w not in by_week), key=lambda w: (w != live_week, w))
    fetched: dict[int, list[dict]] = {}
    for week in todo:
        if (season, week) not in _run_memo:
            if _run_memo:  # any earlier QB call this process -> keep them spaced out
                time.sleep(QB_FETCH_PAUSE_S)
            _run_memo[(season, week)] = _fetch_qb_week(season, week)
            if _run_memo[(season, week)]:
                fetched[week] = _run_memo[(season, week)]
        if _run_memo[(season, week)]:
            by_week[week] = _run_memo[(season, week)]

    if fetched and not is_complete_season:
        _kv_save(season, {**saved, **fetched})
    if is_complete_season and by_week:
        os.makedirs(_DATA_DIR, exist_ok=True)
        pd.DataFrame([r for rows in by_week.values() for r in rows]).to_parquet(path)
    return {(w, int(r["fpid"])): float(r["points"]) for w, rows in by_week.items() for r in rows}
