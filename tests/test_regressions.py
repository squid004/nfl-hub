"""Regression tests for pipeline bugs found in production. Each test names the incident it pins."""
import json
from datetime import datetime, timezone

import pytest

from nflhub import refresh
from nflhub.sources import fantasypros, pool_mc


# --- stuck Monday night games (2026 weeks 7-15) ------------------------------------------------------------

class FakeStore:
    def __init__(self, stale):
        self.stale, self.saved = stale, []

    def stale_unfinished_games(self, cutoff):
        return self.stale

    def upsert_game(self, g):
        self.saved.append(g)


def test_heal_stale_games_resaves_final_state_of_earlier_week():
    store = FakeStore([{"game_id": "401873009", "week": 7}])
    board = {7: [{"game_id": "401873009", "state": "post", "home_score": 21, "away_score": 38, "_odds": {}},
                 {"game_id": "401873010", "state": "post", "home_score": 10, "away_score": 13, "_odds": {}}]}
    msg = refresh.heal_stale_games(store, 2026, 16, lambda season, w: board[w], datetime(2026, 12, 24, tzinfo=timezone.utc))
    assert msg and "[7]" in msg
    assert {g["game_id"] for g in store.saved} == {"401873009", "401873010"}
    assert all(not any(k.startswith("_") for k in g) for g in store.saved)   # private keys never reach the game table


def test_heal_stale_games_ignores_the_current_week_and_quiet_weeks():
    store = FakeStore([{"game_id": "x", "week": 16}])   # a live game this week is not stale
    called = []
    assert refresh.heal_stale_games(store, 2026, 16, lambda s, w: called.append(w) or [],
                                    datetime(2026, 12, 24, tzinfo=timezone.utc)) is None
    assert called == [] and store.saved == []


# --- tiebreaker picked the Thursday game (2026-12-24) --------------------------------------------------------

def test_tiebreaker_is_the_last_game_even_without_a_posted_total():
    games = [pool_mc.PoolGame("thu", "PHI", "HOU", 0.7, "2026-12-24", 35.5),
             pool_mc.PoolGame("sun", "KC", "SF", 0.5, "2026-12-27", 47.5),
             pool_mc.PoolGame("mon", "DET", "NYG", 0.75, "2026-12-28", None)]
    sim = pool_mc.Sim(games, [pool_mc.Entrant("a")], pool_mc.Entrant("me"), n=200)
    assert sim.tb_game == "mon"
    assert sim.line == 45.0   # documented fallback until the total is posted


# --- FantasyPros 429s from re-fetching every week (2026-12-10) -----------------------------------------------

class FakeResp:
    def __init__(self, code, week):
        self.status_code, self.headers, self.week = code, ({"Retry-After": "0"} if code == 429 else {}), week

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(self.status_code)

    def json(self):
        return {"players": [{"fpid": 1, "stats": {"points_half": 10.0 + self.week}}]}


class KvStore:
    def __init__(self):
        self.kv = {}

    def kv_get(self, k):
        return self.kv.get(k)

    def kv_set(self, k, v):
        self.kv[k] = v


@pytest.fixture
def fp(monkeypatch, tmp_path):
    calls, refuse_once, failing = [], set(), set()

    def get(url, params, headers, timeout):
        w = params["week"]
        calls.append(w)
        if w in failing:
            return FakeResp(500, w)
        if w in refuse_once:
            refuse_once.discard(w)
            return FakeResp(429, w)
        return FakeResp(200, w)

    monkeypatch.setattr(fantasypros.requests, "get", get)
    monkeypatch.setattr(fantasypros, "_API_KEY_ENV", "test-key")
    monkeypatch.setattr(fantasypros, "_DATA_DIR", str(tmp_path))
    monkeypatch.setattr(fantasypros.time, "sleep", lambda s: None)
    store = KvStore()
    fantasypros.use_store(store)

    def new_run():
        fantasypros._run_memo.clear()
        fantasypros._live_week.clear()
        calls.clear()

    new_run()
    yield {"calls": calls, "refuse_once": refuse_once, "failing": failing, "store": store, "new_run": new_run}
    fantasypros.use_store(None)
    new_run()


def test_fp_current_week_first_and_429_retried(fp):
    fp["refuse_once"].update({5, 2})
    out = fantasypros.qb_projections_by_season(2026, 2026, 5)
    assert fp["calls"][:2] == [5, 5]                       # current week first, retried after the 429
    assert sorted({w for w, _ in out}) == [1, 2, 3, 4, 5]


def test_fp_two_rebuilds_in_one_run_share_fetches(fp):
    fantasypros.qb_projections_by_season(2026, 2026, 5)    # team_ratings.refresh
    fantasypros.qb_projections_by_season(2026, 2026, 5)    # refresh_historical, same run
    assert sorted(fp["calls"]) == [1, 2, 3, 4, 5]


def test_fp_later_runs_fetch_only_the_current_week(fp):
    fantasypros.qb_projections_by_season(2026, 2026, 5)
    fp["new_run"]()
    fantasypros.qb_projections_by_season(2026, 2026, 5)
    fantasypros.qb_projections_by_season(2026, 2026, 3)    # a frozen past-week snapshot reads kv, not the API
    assert fp["calls"] == [5]
    fp["new_run"]()
    fantasypros.qb_projections_by_season(2026, 2026, 6)
    assert fp["calls"] == [6]
    assert sorted(json.loads(fp["store"].kv["fantasypros_qb_proj_2026"])) == ["1", "2", "3", "4", "5", "6"]


def test_fp_failed_current_week_is_reported_missing_not_filled_from_kv(fp):
    fantasypros.qb_projections_by_season(2026, 2026, 5)
    fp["new_run"]()
    fp["failing"].add(5)
    out = fantasypros.qb_projections_by_season(2026, 2026, 5)
    assert 5 not in {w for w, _ in out}                    # keeps qb_fantasy_health honest
