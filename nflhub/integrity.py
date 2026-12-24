"""Data-integrity checks: catch logging/grading gaps from the data itself instead of from the page.

Two groups, both comparing the app's own stored data against nflverse's games.csv (the independent record of
what was played and the final score):

  * Game log (`check_game_log`): every completed nflverse game this season is in the `game` table, is marked
    final once it kicked off more than STALE_HOURS ago, and has nflverse's final score.
  * Weekly grading (`check_weekly_totals`): for every completed week, Market, Power Rankings and ELWAY each
    grade every decided game (ties are skipped by all three) unless that source had no favorite for the game
    (a pick'em). Gut picks are graded only for games you gut-picked, so the check there is that none is
    silently dropped (every gut pick must match a graded game). These mirror js/modeltrends.js
    _drawSeasonHitRate(), which builds the Model Trends weekly bars from the same three kv blobs.

Everything here is a pure function over plain dicts so tests/ can drive it with fixtures; `run()` loads the
live data. refresh.py runs it once a day, stores the report in kv `integrity_report`, and lists each problem
on the Pipeline Health tab (as a refresh error, like the qb_fantasy_health check).
"""
from __future__ import annotations

import csv
import io
import json
from datetime import datetime, timedelta, timezone
from typing import Any

import requests

from .sources.edge_teams import UnknownTeamError, normalize_team

GAMES_URL = "https://raw.githubusercontent.com/nflverse/nfldata/master/data/games.csv"
REPORT_KEY = "integrity_report"
STALE_HOURS = 6          # a game this long past kickoff should be final in the game table
WEEK_GRACE_HOURS = 36    # a week is checked only once its last kickoff is this old (nflverse + the daily rebuild lag)
ELWAY_FIRST_WEEK = 2     # the app started recording ELWAY picks in 2026 week 2


def _dt(s: str | None) -> datetime | None:
    if not s:
        return None
    try:
        d = datetime.fromisoformat(str(s).replace("Z", "+00:00"))
    except ValueError:
        return None
    return d if d.tzinfo else d.replace(tzinfo=timezone.utc)


def _int(x) -> int | None:
    try:
        return int(float(x))
    except (TypeError, ValueError):
        return None


def nflverse_season(rows: list[dict[str, str]], season: int) -> list[dict[str, Any]]:
    """This season's regular-season games from games.csv, team codes normalized to the app's, with a UTC kickoff."""
    out = []
    for r in rows:
        if r.get("game_type") != "REG" or str(r.get("season")) != str(season):
            continue
        try:
            home, away = normalize_team(r["home_team"]), normalize_team(r["away_team"])
        except (UnknownTeamError, KeyError):
            continue
        kickoff = None
        if r.get("gameday") and r.get("gametime"):
            # games.csv times are US/Eastern
            from zoneinfo import ZoneInfo
            kickoff = datetime.fromisoformat(f"{r['gameday']}T{r['gametime']}").replace(tzinfo=ZoneInfo("America/New_York"))
        out.append({"espn": r.get("espn") or None, "week": int(r["week"]), "home": home, "away": away, "kickoff": kickoff,
                    "home_score": _int(r.get("home_score")), "away_score": _int(r.get("away_score"))})
    return out


def check_game_log(nfl: list[dict[str, Any]], games: list[dict[str, Any]], now: datetime) -> list[str]:
    """Problems with the `game` table: missing completed games, games stuck short of final, wrong final scores."""
    problems = []
    by_id = {str(g["game_id"]): g for g in games}
    by_pair = {(g.get("week"), g.get("home"), g.get("away")): g for g in games}
    for n in nfl:
        if n["home_score"] is None or n["away_score"] is None:
            continue  # not played yet (or nflverse hasn't posted it)
        g = by_id.get(str(n["espn"])) if n["espn"] else None
        g = g or by_pair.get((n["week"], n["home"], n["away"]))
        label = f"wk{n['week']} {n['away']}@{n['home']}"
        if g is None:
            problems.append(f"game log: {label} is final in nflverse but missing from the game table")
            continue
        if g.get("state") != "post":
            continue  # reported by the stale check below
        if (g.get("home_score"), g.get("away_score")) != (n["home_score"], n["away_score"]):
            problems.append(f"game log: {label} stored score {g.get('away_score')}-{g.get('home_score')}, "
                            f"nflverse final {n['away_score']}-{n['home_score']}")
    cutoff = now - timedelta(hours=STALE_HOURS)
    for g in games:
        k = _dt(g.get("kickoff"))
        if k and k < cutoff and g.get("state") != "post":
            problems.append(f"game log: wk{g.get('week')} {g.get('away')}@{g.get('home')} kicked off "
                            f"{k:%Y-%m-%d %H:%M}Z but is still '{g.get('state')}' (never marked final)")
    return problems


def _market_outcome(r: dict) -> str:
    # same rule as js/modeltrends.js marketOutcome(): scatter spread is home-favored positive
    if r["home_score"] == r["away_score"]:
        return "tie"
    if r.get("spread") == 0:
        return "push"
    return "hit" if (r["spread"] > 0) == (r["home_score"] > r["away_score"]) else "miss"


def check_weekly_totals(nfl: list[dict[str, Any]], scatter: list[dict], elway_history: list[dict], gut_picks: dict[str, dict],
                        season: int, now: datetime) -> tuple[dict[int, dict], list[str]]:
    """Per completed week: how many decided games each source graded, and every decided game a source missed
    without a reason. Returns ({week: counts}, problems)."""
    weeks: dict[int, list[dict]] = {}
    for n in nfl:
        weeks.setdefault(n["week"], []).append(n)
    sc = {(r["week"], r["home"], r["away"]): r for r in scatter if r.get("season") == season}
    el = {(r["week"], r["home"], r["away"]): r for r in elway_history if r.get("season") == season}
    gut_by_week: dict[int, list[dict]] = {}
    for gp in gut_picks.values():
        if gp.get("season") == season:
            gut_by_week.setdefault(gp.get("week"), []).append(gp)

    table: dict[int, dict] = {}
    problems: list[str] = []
    for w in sorted(weeks):
        wk = weeks[w]
        kicks = [n["kickoff"] for n in wk if n["kickoff"]]
        if any(n["home_score"] is None for n in wk) or not kicks or max(kicks) > now - timedelta(hours=WEEK_GRACE_HOURS):
            continue  # week not complete (or too fresh for nflverse and the daily rebuild to have caught up)
        decided = [n for n in wk if n["home_score"] != n["away_score"]]
        counts = {"games": len(wk), "decided": len(decided), "market": 0, "power": 0, "elway": 0, "gut": 0,
                  "market_pickem": 0, "elway_pickem": 0}
        for n in decided:
            key, label = (w, n["home"], n["away"]), f"wk{w} {n['away']}@{n['home']}"
            r = sc.get(key)
            if r is None:
                problems.append(f"grading: {label} missing from the Power Rankings backtest (Market and Power skip it)")
            else:
                mo = _market_outcome(r)
                if mo in ("hit", "miss"):
                    counts["market"] += 1
                else:
                    counts["market_pickem"] += 1
                po = r.get("outcome_wf") or r.get("outcome")
                if po in ("hit", "miss"):
                    counts["power"] += 1
                else:
                    problems.append(f"grading: {label} has no Power Rankings outcome ({po!r})")
            if w >= ELWAY_FIRST_WEEK:
                e = el.get(key)
                if e is None:
                    problems.append(f"grading: {label} has no graded ELWAY pick (missing pick or game not final)")
                elif e.get("elway_favorite") and e.get("winner"):
                    counts["elway"] += 1
                else:
                    counts["elway_pickem"] += 1
        graded = {(w, r["home"], r["away"]) for r in decided} & set(sc)
        for gp in gut_by_week.get(w, []):
            if (w, gp.get("home"), gp.get("away")) in graded:
                counts["gut"] += 1
            elif (w, gp.get("home"), gp.get("away")) not in {(w, n["home"], n["away"]) for n in wk if n["home_score"] == n["away_score"]}:
                problems.append(f"grading: gut pick wk{w} {gp.get('away')}@{gp.get('home')} doesn't match a graded game (dropped)")
        table[w] = counts
    return table, problems


def run(store, season: int, now: datetime | None = None) -> dict[str, Any]:
    """Load the live data, run every check, return the report (refresh.py stores it)."""
    now = now or datetime.now(timezone.utc)
    resp = requests.get(GAMES_URL, timeout=30)
    resp.raise_for_status()
    nfl = nflverse_season(list(csv.DictReader(io.StringIO(resp.text))), season)

    def kv_json(key, default):
        raw = store.kv_get(key)
        try:
            return json.loads(raw) if raw else default
        except (TypeError, ValueError):
            return default

    hist = kv_json("historical_power_rankings", {})
    scatter = hist.get("backtest_scatter", []) if isinstance(hist, dict) else []
    problems = check_game_log(nfl, store.all_games(), now)
    table, grading = check_weekly_totals(nfl, scatter, kv_json("elway_score_history", []), kv_json("gut_picks", {}), season, now)
    problems += grading
    return {"checked_at": now.isoformat(), "date": now.date().isoformat(), "season": season,
            "weeks": {str(w): c for w, c in table.items()}, "problems": problems}
