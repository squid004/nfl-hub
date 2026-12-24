"""nflhub/integrity.py: the checks must flag each kind of logging/grading gap, and stay quiet on a clean week."""
from datetime import datetime, timezone
from zoneinfo import ZoneInfo

from nflhub import integrity

ET = ZoneInfo("America/New_York")
NOW = datetime(2026, 12, 24, 15, 0, tzinfo=timezone.utc)
SEASON = 2026


def nfl_game(week, away, home, away_score, home_score, kickoff, espn):
    return {"espn": espn, "week": week, "home": home, "away": away, "kickoff": kickoff,
            "home_score": home_score, "away_score": away_score}


def week7():
    """A finished two-game week: a Sunday game and a Monday night game."""
    return [
        nfl_game(7, "NYG", "WSH", 17, 24, datetime(2026, 10, 25, 13, 0, tzinfo=ET), "1"),
        nfl_game(7, "DAL", "PHI", 38, 21, datetime(2026, 10, 26, 20, 15, tzinfo=ET), "2"),
    ]


def game_rows(nfl, overrides=None):
    rows = []
    for n in nfl:
        row = {"game_id": n["espn"], "week": n["week"], "home": n["home"], "away": n["away"],
               "kickoff": n["kickoff"].astimezone(timezone.utc).isoformat(), "state": "post",
               "home_score": n["home_score"], "away_score": n["away_score"]}
        row.update((overrides or {}).get(n["espn"], {}))
        rows.append(row)
    return rows


def scatter_rows(nfl):
    # spread is home-favored positive in the scatter; make the home team the favorite everywhere
    return [{"season": SEASON, "week": n["week"], "home": n["home"], "away": n["away"], "spread": 3.0,
             "home_score": n["home_score"], "away_score": n["away_score"],
             "outcome_wf": "hit" if n["home_score"] > n["away_score"] else "miss"} for n in nfl]


def elway_rows(nfl):
    return [{"season": SEASON, "week": n["week"], "home": n["home"], "away": n["away"], "elway_favorite": n["home"],
             "winner": n["home"] if n["home_score"] > n["away_score"] else n["away"]} for n in nfl]


def test_clean_week_has_no_problems_and_full_counts():
    nfl = week7()
    assert integrity.check_game_log(nfl, game_rows(nfl), NOW) == []
    gut = {"1": {"season": SEASON, "week": 7, "home": "WSH", "away": "NYG", "pick": "WSH"}}
    table, problems = integrity.check_weekly_totals(nfl, scatter_rows(nfl), elway_rows(nfl), gut, SEASON, NOW)
    assert problems == []
    assert table[7]["decided"] == table[7]["market"] == table[7]["power"] == table[7]["elway"] == 2
    assert table[7]["gut"] == 1


def test_monday_game_stuck_in_progress_is_flagged():
    """The 2026 week 7-15 bug: the week rolled forward before Monday night's final state was saved."""
    nfl = week7()
    games = game_rows(nfl, {"2": {"state": "in", "away_score": 31}})
    problems = integrity.check_game_log(nfl, games, NOW)
    assert len(problems) == 1 and "DAL@PHI" in problems[0] and "never marked final" in problems[0]


def test_missing_elway_grade_is_flagged():
    nfl = week7()
    _table, problems = integrity.check_weekly_totals(nfl, scatter_rows(nfl), elway_rows(nfl)[:1], {}, SEASON, NOW)
    assert any("DAL@PHI" in p and "ELWAY" in p for p in problems)


def test_wrong_final_score_is_flagged():
    nfl = week7()
    problems = integrity.check_game_log(nfl, game_rows(nfl, {"2": {"away_score": 31}}), NOW)
    assert any("stored score 31-21" in p for p in problems)


def test_game_missing_from_game_table_is_flagged():
    nfl = week7()
    problems = integrity.check_game_log(nfl, game_rows(nfl)[:1], NOW)
    assert any("missing from the game table" in p for p in problems)


def test_pickem_is_an_allowed_exclusion_not_a_problem():
    nfl = week7()
    el = elway_rows(nfl)
    el[1]["elway_favorite"] = None          # ELWAY had the game at even
    sc = scatter_rows(nfl)
    sc[1]["spread"] = 0                      # and so did the market
    table, problems = integrity.check_weekly_totals(nfl, sc, el, {}, SEASON, NOW)
    assert problems == []
    assert table[7]["market"] == 1 and table[7]["market_pickem"] == 1
    assert table[7]["elway"] == 1 and table[7]["elway_pickem"] == 1


def test_ties_are_excluded_from_decided():
    nfl = week7()
    nfl[0]["home_score"] = nfl[0]["away_score"] = 20
    table, problems = integrity.check_weekly_totals(nfl, scatter_rows(nfl), elway_rows(nfl), {}, SEASON, NOW)
    assert problems == [] and table[7]["decided"] == 1


def test_gut_pick_that_matches_no_game_is_flagged():
    nfl = week7()
    gut = {"x": {"season": SEASON, "week": 7, "home": "LAR", "away": "SEA", "pick": "LAR"}}   # e.g. a team-code mismatch
    _table, problems = integrity.check_weekly_totals(nfl, scatter_rows(nfl), elway_rows(nfl), gut, SEASON, NOW)
    assert any("gut pick" in p for p in problems)


def test_game_missing_from_backtest_is_flagged():
    nfl = week7()
    _table, problems = integrity.check_weekly_totals(nfl, scatter_rows(nfl)[:1], elway_rows(nfl), {}, SEASON, NOW)
    assert any("DAL@PHI" in p and "backtest" in p for p in problems)


def test_week_too_fresh_is_skipped():
    """nflverse and the daily rebuild lag the final whistle; a just-finished week isn't judged yet."""
    nfl = week7()
    just_after = datetime(2026, 10, 27, 12, 0, tzinfo=timezone.utc)
    table, problems = integrity.check_weekly_totals(nfl, [], [], {}, SEASON, just_after)
    assert table == {} and problems == []


def test_unplayed_game_is_not_judged():
    nfl = week7()
    nfl[1]["home_score"] = nfl[1]["away_score"] = None
    assert integrity.check_game_log(nfl, game_rows(nfl[:1]), NOW) == []
    table, _ = integrity.check_weekly_totals(nfl, [], [], {}, SEASON, NOW)
    assert table == {}


def test_nflverse_rows_are_normalized():
    rows = [{"game_type": "REG", "season": "2026", "week": "7", "home_team": "WAS", "away_team": "LA", "gameday": "2026-10-25",
             "gametime": "13:00", "home_score": "24", "away_score": "17", "espn": "9"},
            {"game_type": "POST", "season": "2026", "week": "19", "home_team": "KC", "away_team": "BUF", "gameday": "2027-01-10",
             "gametime": "13:00", "home_score": "", "away_score": "", "espn": "10"}]
    out = integrity.nflverse_season(rows, 2026)
    assert len(out) == 1
    assert (out[0]["home"], out[0]["away"]) == ("WSH", "LAR")
    assert out[0]["kickoff"].astimezone(timezone.utc).hour == 17   # 1pm Eastern (EDT) = 17:00 UTC
