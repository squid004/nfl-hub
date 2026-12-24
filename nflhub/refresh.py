"""Pull every source into Supabase. Each step is isolated so one failure doesn't stop the rest."""

from __future__ import annotations

import json
import logging
from datetime import date, datetime, timedelta, timezone
from typing import Any

from . import integrity, optimizer, store, util
from .config import Config, get_config
from .sources import (
    actionnetwork,
    edge_bias,
    edge_core,
    edge_national,
    edge_sheet,
    elway,
    espn_fantasy,
    fantasypros,
    history,
    injury_log,
    nfl_schedule,
    odds,
    pool_live,
    pool_backtest,
    pool_notify,
    pool_recommend,
    team_ratings,
    yahoo_fantasy,
)
from .sources.edge_teams import UnknownTeamError, normalize_team

log = logging.getLogger(__name__)

PIPELINE_HEALTH_LOG_MAX = 50  # keep the last N failed runs, oldest dropped


def _rostered_names(week: int) -> set[str]:
    names: set[str] = set()
    for league in ("yahoo", "espn"):
        snap = store.latest_roster_snapshot(league)
        if snap and snap.get("week") == week:
            for grp in ("starters", "bench"):
                names.update(p["name"] for p in snap["payload"].get(grp, []))
    return names


def _opener_window_open(week_games: list[dict[str, Any]]) -> bool:
    """True once it is Tuesday 6am ET of the week these games are played in (the Tuesday on or before the week's first kickoff).
    Spread lines logged before then (placeholders posted while the previous week is still being played or settling) must not become
    the "opener" in spread_history, so nothing is logged for a week until its Tuesday morning."""
    from datetime import timedelta
    from zoneinfo import ZoneInfo
    et = ZoneInfo("America/New_York")
    kicks = [datetime.fromisoformat(g["kickoff"].replace("Z", "+00:00")) for g in week_games if g.get("kickoff")]
    if not kicks:
        return False
    first = min(kicks).astimezone(et)
    tuesday = (first - timedelta(days=(first.weekday() - 1) % 7)).replace(hour=6, minute=0, second=0, microsecond=0)
    return datetime.now(et) >= tuesday


def refresh_all(cfg: Config | None = None) -> dict[str, Any]:
    cfg = cfg or get_config()
    store.init_db()
    summary: dict[str, Any] = {"errors": []}

    season, week = nfl_schedule.current_week()
    store.kv_set("season", str(season))
    store.kv_set("week", str(week))
    summary["season"], summary["week"] = season, week

    # 1. schedule + scores
    try:
        games = nfl_schedule.fetch_scoreboard(season, week)
        for g in games:
            store.upsert_game({k: v for k, v in g.items() if not k.startswith("_")})
        summary["games"] = len(games)
    except Exception as exc:  # noqa: BLE001
        log.exception("schedule refresh failed")
        summary["errors"].append(f"schedule: {exc}")
        games = [dict(g) for g in store.games_for_week(week)]

    # 1b. finish games left mid-play in an earlier week (see heal_stale_games)
    try:
        healed = heal_stale_games(store, season, week, nfl_schedule.fetch_scoreboard, datetime.now(timezone.utc))
        if healed:
            summary["games_healed"] = healed
    except Exception as exc:  # noqa: BLE001 - repair is best-effort; never block the rest of refresh
        log.warning("stale game repair failed: %s", exc)

    # Games still in "pre" state -- the market/ELWAY rows for everything else get frozen at
    # whatever was last written while still pre-kickoff (see steps 2 and 2c below), instead
    # of continuing to take whatever the live feed happens to return once a game is underway
    # (in-play odds, or just a blank/stale field) and silently changing what the card shows
    # after kickoff.
    pre_game_ids = {g["game_id"] for g in games if g.get("state") == "pre"}

    # 2. odds
    wk_odds: dict[str, Any] = {}
    try:
        wk_odds = odds.get_week_odds(
            games, cfg.odds.provider, cfg.odds.api_key, cfg.odds.espn_game_odds
        )
        for o in wk_odds.values():
            if o["game_id"] in pre_game_ids:
                store.upsert_odds(o)
        summary["odds"] = len(wk_odds)
    except Exception as exc:  # noqa: BLE001
        log.exception("odds refresh failed")
        summary["errors"].append(f"odds: {exc}")

    # 2b. best price across real books (Action Network) — best-effort, unofficial page scrape
    best_price: dict[str, Any] = {}  # always defined: step 4c uses its avg_spread_home
    if cfg.odds.action_network:
        try:
            best_price, book_rows = actionnetwork.fetch_odds_detail(games)
            store.upsert_best_price_odds(list(best_price.values()))
            store.upsert_book_odds([row for rows in book_rows.values() for row in rows])
            summary["best_price_odds"] = len(best_price)
        except Exception as exc:  # noqa: BLE001 - unofficial scrape; never block the rest
            log.warning("actionnetwork best-price scrape failed: %s", exc)
            summary["best_price_odds"] = f"skipped ({exc})"

    # 2c. ELWAY (Nate Silver's Silver Bulletin NFL model), transcribed weekly into a
    # personal Google Sheet — best-effort, soft-fail
    elway_rows: dict[str, Any] = {}  # always defined: step 4c uses it for the budget ranking
    if cfg.elway.sheet_id:
        try:
            elway_rows = elway.fetch_week(cfg.elway.sheet_id, week, games)
            store.upsert_elway_odds([r for r in elway_rows.values() if r["game_id"] in pre_game_ids])
            summary["elway"] = len(elway_rows)
        except Exception as exc:  # noqa: BLE001 - personal sheet; never block the rest
            log.warning("elway sheet pull failed: %s", exc)
            summary["elway"] = f"skipped ({exc})"

        # which QB ELWAY currently evaluates each team with at QB1 -- compared client-side
        # against the live injury feed (step 4) to flag a starter ELWAY's weekly snapshot
        # hasn't caught up to yet. Independent try/except: a broken "Current Rankings" tab
        # shouldn't take down the per-game elway_odds pull above.
        try:
            qb1 = elway.fetch_qb1(cfg.elway.sheet_id)
            store.kv_set("elway_qb1", json.dumps(qb1))
            summary["elway_qb1"] = len(qb1)
        except Exception as exc:  # noqa: BLE001 - personal sheet; never block the rest
            log.warning("elway Current Rankings pull failed: %s", exc)
            summary["elway_qb1"] = f"skipped ({exc})"

    # 2d. ELWAY's own hit-rate history (Model Trends page) -- re-derived from whatever's
    # already in elway_odds/game every run, independent of whether THIS run's sheet pull
    # above succeeded, so one bad week doesn't blank out every prior week's record.
    try:
        store.kv_set("elway_score_history", json.dumps(elway.score_history(store)))
        summary["elway_score_history"] = "ok"
    except Exception as exc:  # noqa: BLE001
        log.exception("elway score history failed")
        summary["errors"].append(f"elway_score_history: {exc}")

    # 2d. spread-movement history — append a snapshot only when the line actually moved
    # since the last one stored, so this is a log of real moves, not re-poll noise. Lets
    # the page show "opened X, now Y" and flag a big one-directional move ("steam").
    try:
        game_ids = [g["game_id"] for g in games]
        latest = store.spread_history_latest_for_games(game_ids)
        new_rows = []
        for gid, o in wk_odds.items():
            sp = o.get("spread")
            if sp is None or not _opener_window_open(games):
                continue
            prev = latest.get(gid)
            if prev is None or abs(prev["spread_home"] - sp) >= 0.5:
                new_rows.append({"game_id": gid, "week": week, "spread_home": sp})
        # Next week's lines are already on ESPN's scoreboard during this week (verified Oct 2026: week 8 had all 14
        # spreads while week 7 was still being played). Log them now so the FIRST row per game is the true opener, not
        # whatever the line had become by the time the week rolled over. The game rows are upserted (pre state only) so
        # spread_history's foreign key holds; nothing else reads a week that isn't current.
        if week < nfl_schedule.REG_SEASON_WEEKS:
            try:
                nxt = nfl_schedule.fetch_scoreboard(season, week + 1)
                nxt_odds = odds._from_scoreboard(nxt)
                for g in nxt:
                    if g.get("state") == "pre":
                        store.upsert_game({k: v for k, v in g.items() if not k.startswith("_")})
                nxt_latest = store.spread_history_latest_for_games([g["game_id"] for g in nxt])
                for gid, o in nxt_odds.items():
                    sp = o.get("spread")
                    prev = nxt_latest.get(gid)
                    if sp is not None and _opener_window_open(nxt) and (prev is None or abs(prev["spread_home"] - sp) >= 0.5):
                        new_rows.append({"game_id": gid, "week": week + 1, "spread_home": sp})
            except Exception as exc:  # noqa: BLE001 - opener logging is best-effort
                log.warning("next-week opener logging failed: %s", exc)
        store.spread_history_insert(new_rows)
        summary["spread_history"] = f"{len(new_rows)} new snapshot(s)"
    except Exception as exc:  # noqa: BLE001 - best-effort analytics; don't fail the run
        log.warning("spread history snapshot failed: %s", exc)
        summary["spread_history"] = f"skipped ({exc})"

    # 3. fantasy snapshots
    for name, mod in (("yahoo", yahoo_fantasy), ("espn", espn_fantasy)):
        try:
            snap = mod.build_snapshot(cfg, season, week, games)
            summary[name] = "ok" if snap else "skipped"
        except Exception as exc:  # noqa: BLE001
            log.exception("%s fantasy refresh failed", name)
            summary["errors"].append(f"{name}: {exc}")
            summary[name] = "error"

    # 3b. FantasyPros projections/ECR -> optimal lineup per league
    if cfg.fantasypros.enabled and cfg.fantasypros.api_key:
        try:
            _apply_fantasypros(cfg, season, week, summary)
        except fantasypros.FreeTierLimited as exc:
            log.warning("FantasyPros: %s", exc)
            summary["errors"].append(f"fantasypros: {exc}")
            summary["fantasypros"] = "free-tier-limited"
        except Exception as exc:  # noqa: BLE001
            log.exception("FantasyPros step failed")
            summary["errors"].append(f"fantasypros: {exc}")
            summary["fantasypros"] = "error"

    # 4. news + injuries, filtered to players you actually roster -- `injuries` is also
    # reused below by team_ratings.refresh()'s live QB-health gate, so it's initialized
    # here (not just inside the try) in case the fetch itself fails.
    injuries: dict = {}
    try:
        rostered = _rostered_names(week)
        injuries = nfl_schedule.fetch_injuries()
        news_items = []
        for art in nfl_schedule.fetch_news():
            hit = [n for n in art["athletes"] if n in rostered]
            blob = f"{art['headline']} {art['description']}"
            hit += [n for n in rostered if n not in hit and n and n in blob]
            if hit or not rostered:
                news_items.append(
                    {
                        "id": art["id"],
                        "published": art["published"],
                        "headline": art["headline"],
                        "description": art["description"],
                        "players": sorted(set(hit)),
                        "link": art["link"],
                    }
                )
        store.replace_news(news_items)
        store.kv_set("injuries", json.dumps(injuries))
        summary["news"] = len(news_items)
    except Exception as exc:  # noqa: BLE001
        log.exception("news refresh failed")
        summary["errors"].append(f"news: {exc}")

    # 4-log. ESPN vs nflverse QB injury statuses, side by side (research plan A8: compare the live source with the backtest source
    # after a season). Best-effort; never blocks the run.
    if injuries:
        try:
            summary["injury_source_log"] = injury_log.record(store, season, week, injuries)
        except Exception as exc:  # noqa: BLE001
            log.warning("injury source log failed: %s", exc)
            summary["injury_source_log"] = f"skipped ({exc})"

    # 4a. QB depth-chart order (index 0 = starter) -- lets the frontend tell a genuinely
    # next-man-up QB injury apart from a healthy backup's unrelated minor issue. Independent
    # try/except: unrelated to injuries/news above, shouldn't take either down.
    try:
        store.kv_set("qb_depth_chart", json.dumps(nfl_schedule.fetch_qb_depth_charts()))
        summary["qb_depth_chart"] = "ok"
    except Exception as exc:  # noqa: BLE001
        log.exception("qb depth chart refresh failed")
        summary["errors"].append(f"qb_depth_chart: {exc}")

    # 4b. historical favorite-vs-spread distribution (rebuilt once/day)
    try:
        summary["history"] = history.refresh(store)
    except Exception as exc:  # noqa: BLE001
        log.exception("history refresh failed")
        summary["errors"].append(f"history: {exc}")

    # 4b2. per-team rush/pass offense+defense EPA ratings, garbage-time excluded (rebuilt
    # once/day; descriptive context for pick decisions -- backtesting in research/ found it
    # does not beat the closing market spread, so it's not used to auto-generate picks)
    try:
        summary["team_ratings"] = team_ratings.refresh(store, injuries=injuries)
        # qb_fantasy_health is written by team_ratings.refresh() itself every time it
        # actually runs (not when "cached" -- see that function's own once-per-day skip) --
        # surfaced here into summary["errors"] because the fetch underneath soft-fails on
        # purpose (falls back to the EPA gap rather than crashing the refresh), which would
        # otherwise make a real FantasyPros outage invisible.
        health_raw = store.kv_get("qb_fantasy_health")
        if health_raw:
            health = json.loads(health_raw)
            if not health.get("healthy", True):
                summary["errors"].append(
                    f"qb_fantasy_gap: FantasyPros unavailable for {health.get('season')} "
                    f"wk{health.get('week')} -- fell back to the EPA-based QB-health gap"
                )
    except Exception as exc:  # noqa: BLE001
        log.exception("team_ratings refresh failed")
        summary["errors"].append(f"team_ratings: {exc}")

    # 4b3. every completed season's team ratings, pooled into one dataset for the
    # Historical Power tab -- independent try/except, unrelated to the live rating above
    try:
        summary["historical_power"] = team_ratings.refresh_historical(store)
    except Exception as exc:  # noqa: BLE001
        log.exception("historical power rankings refresh failed")
        summary["errors"].append(f"historical_power: {exc}")

    # 4c. freeze each game's "take N" contribution once it locks (year-end analysis).
    # ML locks by CALENDAR DAY: a Thursday night game locks every Thursday game, while
    # Sunday/Monday games keep moving on live odds/ELWAY right up until THEIR OWN day's
    # first kickoff -- grouped by local calendar date (cfg.timezone) so this works the same
    # for any day of the week without hardcoding which weekdays NFL games fall on. ATS locks
    # per GAME instead, at that game's own kickoff -- a 1pm Sunday game locks at 1pm, a 4pm
    # Sunday game on the same slate keeps moving until 4pm, regardless of what else already
    # kicked off that day.
    try:
        dist_raw = store.kv_get("hist_distribution")
        if dist_raw and games:
            dist = json.loads(dist_raw)
            now = datetime.now(timezone.utc)
            local_kickoff_by_game: dict[str, datetime] = {}
            earliest_by_date: dict[Any, datetime] = {}
            for g in games:
                k = g.get("kickoff")
                if not k:
                    continue
                try:
                    local_dt = util.to_local(k, cfg.timezone)
                except ValueError:
                    continue
                if local_dt is None:
                    continue
                local_kickoff_by_game[g["game_id"]] = local_dt
                day = local_dt.date()
                if day not in earliest_by_date or local_dt < earliest_by_date[day]:
                    earliest_by_date[day] = local_dt
            locked_ids_by_day = {
                gid for gid, dt in local_kickoff_by_game.items()
                if earliest_by_date[dt.date()] <= now
            }
            locked_ids_own_kickoff = {
                gid for gid, dt in local_kickoff_by_game.items() if dt <= now
            }

            prev_frozen = store.budget_snapshot_games(week)
            frozen_for_history = {
                "ml": {gid: g for gid, g in prev_frozen.get("ml", {}).items() if gid in locked_ids_by_day},
                "ats": {gid: g for gid, g in prev_frozen.get("ats", {}).items() if gid in locked_ids_own_kickoff},
            }

            # Prefer the cross-book average spread (Action Network, several real
            # books) over the single DK-via-ESPN line for bucket assignment — more
            # robust to one book's stale/outlier number, especially near a bucket
            # boundary. Falls back to the existing spread for any game Action
            # Network didn't cover (already final, alias mismatch, etc). Only matters
            # for still-unlocked games -- a locked game is carried forward from
            # frozen_for_history above and never touches live odds again.
            budget_odds: dict[str, Any] = {}
            for gid, o in wk_odds.items():
                avg_spread = best_price.get(gid, {}).get("avg_spread_home")
                budget_odds[gid] = {**o, "spread": avg_spread if avg_spread is not None else o.get("spread")}
            for mode, rows in history.week_budget(dist, games, budget_odds, elway_rows, frozen_for_history).items():
                store.upsert_budget_snapshot(week, mode, rows)
            summary["budget_snapshot"] = (
                f"written (ml: {len(locked_ids_by_day)} game(s) locked by day, "
                f"ats: {len(locked_ids_own_kickoff)} game(s) locked by own kickoff)"
            )
    except Exception as exc:  # noqa: BLE001 - best-effort analytics; don't fail the run
        log.warning("budget snapshot skipped: %s", exc)
        summary["budget_snapshot"] = f"skipped ({exc})"

    # 4d. pickem-edge: leverage/fade recommendations for the straight pick'em pool
    try:
        _apply_edge(cfg, season, week, games, wk_odds, summary)
    except Exception as exc:  # noqa: BLE001 - best-effort; a broken step here never
        log.exception("edge step failed")  # blocks fantasy/odds/etc. from refreshing
        summary["edge_recommendation"] = f"error ({exc})"

    # 4d2. pool Monte Carlo: expected-dollar pick recommendation per game (replaces the FADE/CHALK/
    # NO_PLAY tags on the Moneyline tab). Reads the pool sheet + market odds; soft-fails on its own.
    try:
        game_of_team: dict[str, str] = {}
        for g in games:
            for t in (g["home"], g["away"]):
                try:
                    game_of_team[normalize_team(t)] = g["game_id"]
                except UnknownTeamError:
                    pass
        live = pool_live.collect(cfg, season, week, game_of_team) if cfg.edge.sheet_id else None
        summary["pool_live"] = (
            "no live picks yet" if live is None else
            f"{len(live['picks'])} entrants, sources {sorted(k for k, v in live['sources'].items() if v['ok'])}"
            + (f", {len(live['conflicts'])} conflict(s)" if live["conflicts"] else ""))
    except Exception as exc:  # noqa: BLE001
        log.exception("pool live picks failed")
        summary["pool_live"] = f"error ({exc})"
    try:
        summary["pool_recommendation"] = pool_recommend.refresh(
            cfg, season, week, games, wk_odds, _week_first_kickoff(games), history.fetch_games)
        summary["pool_notify"] = pool_notify.maybe_notify(cfg, pool_recommend._load_stored(), games)
    except Exception as exc:  # noqa: BLE001 - best-effort; never block the rest of refresh
        log.exception("pool recommendation failed")
        summary["pool_recommendation"] = f"error ({exc})"
    # How the optimizer's point-in-time card did against the pool, one frozen record per completed week (Model Trends).
    try:
        summary["pool_backtest"] = pool_backtest.refresh(cfg, season, week, history.fetch_games)
    except Exception as exc:  # noqa: BLE001 - best-effort; never block the rest of refresh
        log.warning("pool backtest failed: %s", exc)
        summary["pool_backtest"] = f"skipped ({exc})"

    # 4e. pool leaderboard chalk/dog-pick reminder for the Upset Budget panel (rebuilt
    # once/day, same cadence as hist_distribution)
    try:
        summary["edge_leaderboard"] = _apply_edge_leaderboard(season)
    except Exception as exc:  # noqa: BLE001 - best-effort; never block the rest of refresh
        log.warning("edge leaderboard skipped: %s", exc)
        summary["edge_leaderboard"] = f"skipped ({exc})"

    # 5. bookkeeping: clear the "Refresh now" flag, stamp last_refresh
    try:
        if store.refresh_pending():
            store.mark_refresh_handled()
            summary["refresh_request"] = "handled"
        store.kv_set("last_refresh", datetime.now(timezone.utc).isoformat())
    except Exception as exc:  # noqa: BLE001
        log.warning("bookkeeping failed: %s", exc)

    # 5b. data-integrity checks (nflhub/integrity.py): game log vs nflverse, and every completed week's
    # Market/Power/ELWAY/gut grading counts. Once a day (and right after a repair, so a fix shows at once).
    # Shown on the Pipeline Health tab, not added to summary["errors"]: a known data gap shouldn't fail every
    # 10-minute run and bury real source failures.
    integrity_report: dict[str, Any] | None = None
    try:
        raw = store.kv_get(integrity.REPORT_KEY)
        integrity_report = json.loads(raw) if raw else None
        today = datetime.now(timezone.utc).date().isoformat()
        if not integrity_report or integrity_report.get("date") != today or summary.get("games_healed"):
            integrity_report = integrity.run(store, season)
            store.kv_set(integrity.REPORT_KEY, json.dumps(integrity_report))
        summary["integrity"] = f"{len(integrity_report['problems'])} problem(s)"
    except Exception as exc:  # noqa: BLE001
        log.warning("integrity check failed: %s", exc)
        summary["integrity"] = f"error ({exc})"
        integrity_report = {"checked_at": datetime.now(timezone.utc).isoformat(), "weeks": {},
                            "problems": [f"the integrity check itself failed to run: {exc}"]}

    # 6. pipeline health: one record of this run's per-source errors, appended to a rolling
    # log, for the Pipeline Health tab to read directly -- no push/email, just a page to check.
    try:
        now_iso = datetime.now(timezone.utc).isoformat()
        store.kv_set("pipeline_health", json.dumps({
            "checked_at": now_iso,
            "errors": summary["errors"],
            "ok": not summary["errors"],
            "integrity": integrity_report,
        }))
        if summary["errors"]:
            log_raw = store.kv_get("pipeline_health_log")
            log_rows = json.loads(log_raw) if log_raw else []
            log_rows.append({"checked_at": now_iso, "errors": summary["errors"]})
            store.kv_set("pipeline_health_log", json.dumps(log_rows[-PIPELINE_HEALTH_LOG_MAX:]))
    except Exception as exc:  # noqa: BLE001 -- never let health bookkeeping break refresh
        log.warning("pipeline-health bookkeeping failed: %s", exc)

    return summary


def heal_stale_games(store_mod, season: int, current_week: int, fetch_scoreboard, now: datetime) -> str | None:
    """Re-save earlier weeks that still have a game short of final hours after kickoff. current_week() rolls
    forward the moment every game is final, so the run that would have saved Monday night's final state saves
    next week instead -- every Monday game from 2026 week 7 on was stuck as "in" (ELWAY's hit rate and pick'em
    grading skip non-final games). Returns a summary line, or None when nothing was stale."""
    cutoff = (now - timedelta(hours=6)).isoformat()
    stale_weeks = sorted({int(g["week"]) for g in store_mod.stale_unfinished_games(cutoff) if g.get("week") != current_week})
    healed = 0
    for w in stale_weeks:
        for g in fetch_scoreboard(season, w):
            if g.get("state") == "post":
                store_mod.upsert_game({k: v for k, v in g.items() if not k.startswith("_")})
                healed += 1
    return f"{healed} game(s) re-saved from week(s) {stale_weeks}" if stale_weeks else None


def _week_first_kickoff(games: list[dict[str, Any]]) -> datetime | None:
    first = None
    for g in games:
        k = g.get("kickoff")
        if not k:
            continue
        try:
            dt = datetime.fromisoformat(k)
        except ValueError:
            continue
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        first = dt if first is None or dt < first else first
    return first


def _apply_edge(
    cfg: Config, season: int, week: int, games: list[dict[str, Any]], wk_odds: dict[str, Any],
    summary: dict[str, Any],
) -> None:
    """Leverage/fade recommendations for the straight moneyline pick'em pool, ported from
    github.com/squid004/pickem-edge. See SPEC.md there; nflhub/sources/edge_core.py has the
    ported math and the "why" for each formula. The season standing bucket (LEADING/EARLY/
    MIDDLE/BEHIND) is auto-derived every run from the sheet's correct-picks data
    (edge_core.derive_standing) -- an nfl-hub addition, not part of the original spec.
    """
    # opponent picks + your own standing, pulled from your pool's Google Sheet ("Week N"
    # tab). Every run, so a correction in the sheet shows up within one refresh cycle; the
    # paste box on the page writes the same table, so both sources coexist without conflict.
    if cfg.edge.sheet_id:
        # Catch-up for past weeks with no stored picks. The pool posts a week's final "Week N"
        # tab only after that week ends (mid-week it's "Week N live"), so the current-week pull
        # below usually fails -- this must not sit behind it, and it must reach back further
        # than one week or a week whose tab landed late is skipped for good. Idempotent insert.
        backfilled = []
        for past in range(1, week):
            if store.edge_picks_count(season, past) > 0:
                continue
            try:
                prev = edge_sheet.fetch_week(cfg.edge.sheet_id, past, normalize_team)
            except edge_sheet.EdgeSheetUnavailable:
                continue
            store.edge_insert_opponent_picks([
                {"season": season, "week": past, "opponent": p.opponent,
                 "team_picked": p.team_picked, "source": "sheet"}
                for p in prev.picks
            ])
            backfilled.append(f"wk{past}: {len(prev.picks)}")
        if backfilled:
            summary["edge_sheet_prev"] = "backfilled " + ", ".join(backfilled)

        try:
            sheet = edge_sheet.fetch_week(cfg.edge.sheet_id, week, normalize_team)
            store.edge_insert_opponent_picks([
                {"season": season, "week": week, "opponent": p.opponent,
                 "team_picked": p.team_picked, "source": "sheet"}
                for p in sheet.picks
            ])
            summary["edge_sheet"] = f"{len(sheet.picks)} picks, {sheet.pool_size} opponents"

            if cfg.edge.my_name:
                mine = next(
                    (s for s in sheet.standings if cfg.edge.my_name.lower() in s.opponent.lower()),
                    None,
                )
                if mine:
                    leader_correct = max((s.correct_season or 0) for s in sheet.standings)
                    bucket = edge_core.derive_standing(mine.correct_season or 0, leader_correct, week)
                    store.edge_upsert_standing(
                        season, week, bucket.value, sheet.pool_size,
                        correct_picks=mine.correct_week, total_picks=mine.correct_season,
                        rank=mine.rank,
                    )
                    summary["edge_standing_sync"] = f"rank {mine.rank}/{sheet.pool_size}, standing {bucket.value}"
                else:
                    summary["edge_standing_sync"] = f"'{cfg.edge.my_name}' not found in sheet"
        except edge_sheet.EdgeSheetUnavailable as exc:
            log.warning("edge sheet pull failed: %s", exc)
            summary["edge_sheet"] = f"unavailable ({exc})"

    # national pick % — best-effort scrape, never overwrites a manual row. Normally once/day
    # per week (picks are largely settled by midweek), but Wed/Thu UTC get refreshed every
    # EDGE_NATIONAL_FAST_BUCKET_HOURS instead -- that's when the pool's picks are actively
    # still rolling in, so the national% is moving fastest and most worth re-checking.
    # Keyed by (date, week[, bucket]) rather than date alone: the week can roll over mid-day
    # (Tuesday ~3am ET) after that day's scrape already ran for the OLD week, and a date-only
    # gate would then silently withhold the new week's data for the rest of the day even
    # though it's already sitting on Yahoo's page ready to fetch.
    EDGE_NATIONAL_FAST_WEEKDAYS = (2, 3)  # Python weekday(): Mon=0 .. Wed=2, Thu=3
    EDGE_NATIONAL_FAST_BUCKET_HOURS = 6   # -> 4 scrapes/day on those two days
    now = datetime.now(timezone.utc)
    today = now.date().isoformat()
    if now.weekday() in EDGE_NATIONAL_FAST_WEEKDAYS:
        national_gate = f"{today}:{week}:{now.hour // EDGE_NATIONAL_FAST_BUCKET_HOURS}"
    else:
        national_gate = f"{today}:{week}"
    if store.kv_get("edge_national_date") != national_gate:
        try:
            rows = edge_national.fetch_week(week, normalize_team)
            store.edge_bulk_set_national_pct(
                season, week, [{"team": r.team, "pct": r.pct} for r in rows]
            )
            store.kv_set("edge_national_date", national_gate)
            summary["edge_national"] = f"scraped {len(rows)} teams"
        except edge_national.NationalPctUnavailable as exc:
            log.warning("national pick%% scrape failed: %s", exc)
            summary["edge_national"] = f"scrape failed ({exc})"

    # recompute learned bias for every team with opponent picks (cheap; skips overridden)
    edge_bias.recompute_all_bias()

    # freeze recommendations at first kickoff, same lock pattern as budget_snapshot
    first = _week_first_kickoff(games)
    locked = first is not None and first <= datetime.now(timezone.utc)
    if locked and store.edge_has_recommendation_log(season, week):
        summary["edge_recommendation"] = "locked"
        return

    standing_row = store.edge_get_standing(season, week) or store.edge_latest_standing_before(
        season, week
    )
    if not standing_row:
        summary["edge_recommendation"] = "skipped (no season standing set yet)"
        return
    standing = edge_core.Standing(standing_row["standing_bucket"])
    pool_size = standing_row["pool_size"]
    budget_total = edge_core.deviation_budget(standing, pool_size)

    national_map = store.edge_national_pct_map()
    bias_map = {r["team"]: r["bias_value"] for r in store.edge_bias_all()}
    candidates: list[tuple[dict, str, str, edge_core.DevigResult, float]] = []
    no_data: list[tuple[dict, str, str, edge_core.DevigResult]] = []
    for g in games:
        o = wk_odds.get(g["game_id"])
        if not o or o.get("spread") is None:
            continue
        home_fav = o["spread"] <= 0
        fav_team = g["home"] if home_fav else g["away"]
        dog_team = g["away"] if home_fav else g["home"]
        ml_fav = o.get("ml_home") if home_fav else o.get("ml_away")
        ml_dog = o.get("ml_away") if home_fav else o.get("ml_home")
        if ml_fav is None or ml_dog is None:
            continue
        d = edge_core.devig_two_way(int(ml_fav), int(ml_dog))
        try:
            fav_norm = normalize_team(fav_team)
        except UnknownTeamError:
            fav_norm = fav_team
        national = national_map.get((season, week, fav_norm))
        if national is None:
            no_data.append((g, fav_team, dog_team, d))
            continue
        bias_value = bias_map.get(fav_norm, 0.0)
        f = edge_core.pool_popularity(national, bias_value)
        candidates.append((g, fav_team, dog_team, d, f))

    ranked = sorted(
        candidates,
        key=lambda c: edge_core.leverage_score(c[3].p, c[4]) or -1.0,
        reverse=True,
    )
    remaining = budget_total
    rows: list[dict[str, Any]] = []
    for g, fav, dog, d, f in ranked:
        rec = edge_core.recommend(d.p, f, budget_remaining=remaining)
        if rec.recommendation is edge_core.Recommendation.FADE:
            remaining -= 1
        rows.append({
            "game_id": g["game_id"], "favorite_team": fav, "underdog_team": dog,
            "p_favorite": round(d.p, 6), "vig": round(d.vig, 6),
            "f_estimate": round(f, 6),
            "leverage": round(rec.leverage, 6) if rec.leverage is not None else None,
            "eligible": rec.eligible, "recommendation": rec.recommendation.value,
            "budget_at_time": budget_total,
        })
    for g, fav, dog, d in no_data:
        rows.append({
            "game_id": g["game_id"], "favorite_team": fav, "underdog_team": dog,
            "p_favorite": round(d.p, 6), "vig": round(d.vig, 6),
            "f_estimate": None, "leverage": None,
            "eligible": edge_core.is_eligible(d.p), "recommendation": "NO_DATA",
            "budget_at_time": budget_total,
        })

    if rows:
        store.edge_upsert_recommendation_log(season, week, rows)
    summary["edge_recommendation"] = f"{len(rows)} games, budget {budget_total} ({standing.value})"


def _apply_edge_leaderboard(season: int) -> str:
    """Rebuild edge_core.pool_leaderboard_summary from this season's opponent picks +
    nflverse's own closing spreads/results (not the live `odds` table, which nulls out a
    game's spread once it's final -- same reason history.py/team_ratings.py use nflverse for
    anything historical). Rebuilt at most hourly, or immediately when the stored picks change (a new week's
    tab arrived) -- a once-a-day gate left the chart a day behind whenever the picks landed after that day's
    build or nflverse published results later."""
    cached = store.kv_get("edge_pool_leaderboard")
    n_picks = store.edge_picks_count(season)
    if not n_picks:
        return "no picks yet"
    fresh = False
    try:
        built_at = datetime.fromisoformat(store.kv_get("edge_leaderboard_at") or "")
        fresh = (datetime.now(timezone.utc) - built_at).total_seconds() < 3600
    except ValueError:
        pass
    # A blob from an older pool_leaderboard_summary() shape is rebuilt now, not later, or the
    # frontend reminder renders nothing until the gate rolls over.
    if (fresh and store.kv_get("edge_leaderboard_picks_n") == str(n_picks) and cached
            and json.loads(cached).get("schema_version") == edge_core.LEADERBOARD_SCHEMA_VERSION):
        return "cached"
    picks = [p for p in store.edge_all_opponent_picks() if p.get("season") == season]

    rows = history.fetch_games()
    results: dict[tuple[int, str], dict[str, bool]] = {}
    for r in rows:
        if r.get("game_type") != "REG" or r.get("season") != str(season):
            continue
        try:
            wk = int(r["week"])
            sl = float(r["spread_line"])
            home_score, away_score = float(r["home_score"]), float(r["away_score"])
        except (KeyError, ValueError, TypeError):
            continue
        if sl == 0 or home_score == away_score:
            continue  # pick'em (no favorite) or a tie (no winner) -- exclude either way
        try:
            home, away = normalize_team(r["home_team"]), normalize_team(r["away_team"])
        except UnknownTeamError:
            continue
        home_fav = sl > 0
        home_won = home_score > away_score
        results[(wk, home)] = {"fav": home_fav, "won": home_won}
        results[(wk, away)] = {"fav": not home_fav, "won": not home_won}

    summary = edge_core.pool_leaderboard_summary(picks, results)
    store.kv_set("edge_pool_leaderboard", json.dumps(summary))
    store.kv_set("edge_leaderboard_at", datetime.now(timezone.utc).isoformat())
    store.kv_set("edge_leaderboard_picks_n", str(len(picks)))
    leaders = summary.get("season_leaders") or {}
    return f"built ({len(picks)} picks, leader(s) {leaders.get('names')} at {leaders.get('correct')})"


def _apply_fantasypros(cfg: Config, season: int, week: int, summary: dict[str, Any]) -> None:
    """Enrich each fantasy snapshot with FP projections/ECR and store the optimal lineup."""
    scoring_by_league = {"yahoo": cfg.fantasypros.scoring_yahoo, "espn": cfg.fantasypros.scoring_espn}
    proj_cache: dict[str, dict] = {}
    ecr_cache: dict[str, dict] = {}
    for league, scoring in scoring_by_league.items():
        snap = store.latest_roster_snapshot(league)
        if not snap or snap.get("week") != week:
            continue
        if scoring not in proj_cache:
            proj_cache[scoring] = fantasypros.weekly_projections(cfg, season, week, scoring)
            ecr_cache[scoring] = fantasypros.weekly_ecr(cfg, season, week, scoring)
        payload = snap["payload"]
        matched = fantasypros.enrich(payload, proj_cache[scoring], ecr_cache[scoring])
        payload["fp"] = optimizer.optimize(payload)
        payload["fp_matched"] = matched
        store.save_roster_snapshot(league, week, payload)
        summary[f"{league}_fp"] = f"{matched} matched, delta {payload['fp']['delta'] if payload['fp'] else 'n/a'}"
    summary["fantasypros"] = "ok"
