"""Research model R: lineup value per offense and defense per game, from PFF WAR and weekly snaps. Groundwork for using roster
information in the Kalman filter (r_drive_kalman.py). Descriptive building block.

Definitions
  * Player value (season S) = the player's WAR rate from season S-1 on that side of the ball:
        rate = WAR(S-1) / (snaps(S-1) + K)        K = 200 pseudo-snaps at replacement level (WAR 0)
    K keeps a 40-snap cameo from producing an extreme rate; it pulls low-snap players toward replacement, which is where backups
    mostly sit. No S-1 WAR (rookies, players new to the league, players without a WAR row) -> 0 (replacement level).
    Only prior-season values are used: a player's grades in the game being rated are scored on the same plays that produce the
    drive points, so same-season values would be partly circular.
  * Lineup value (team-game-side) = 1000 * sum over players of (player snaps / unit snaps) * rate, i.e. the WAR the players on
    the field would produce per 1000 snaps at last season's rates. Unit snaps = the most snaps any one player had for that unit
    in that game (the QB/OL or the every-down defenders).
  * valued_share: snap-weighted share of the lineup with a prior-season WAR row (coverage of the value measure).
  * returning_share: snap-weighted share of the lineup who played for the same team on the same side the season before
    (roster retention; for the between-season block).
  * qb_value (offense): the QB component of value.
Sources: research/cache/pff/ (pff_fetch.py): weekly offense/defense reports (snaps, team) and season passing, rushing,
receiving, blocking, defense reports (WAR; identical across a player's reports). Team codes: PFF franchise ids mapped to
nflverse codes; checked against the nflverse schedule (every team-week must be a game in the drive data).
PFF-derived output stays private: research/cache/pff/derived/ (gitignored).

Run: PYTHONPATH=. python research/r_pff_lineup_value.py -> research/cache/pff/derived/lineup_value.csv, player_value.csv
"""
from __future__ import annotations

import glob
import json
import os
import re
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
import pff_api  # noqa: E402
import r_drive_ep_baseline as base  # noqa: E402

K = 200
SEASONS = list(range(2016, 2026))
REPORTS = os.path.join(pff_api.CACHE, "v2", "nfl", "positions", "reports")
DERIVED = os.path.join(pff_api.CACHE, "derived")
SNAP_COL = {"offense": "snapCountsTotal", "defense": "snapCountsDefense"}
# PFF team codes that differ from nflverse's (nflverse uses current codes for every season).
CODE = {"ARZ": "ARI", "BLT": "BAL", "CLV": "CLE", "HST": "HOU", "OAK": "LV", "SD": "LAC", "SL": "LA", "STL": "LA"}


def _params(fp: str) -> dict:
    """Cache file name 'season=2016_week=3_weekGroup=REG.json' -> {'season': '2016', 'week': '3', 'weekGroup': 'REG'}."""
    return dict(re.findall(r"([A-Za-z]+)=([^_.]+)", os.path.basename(fp)))


def _season_files(rep: str) -> list[str]:
    """Season-level cache files of a report. The weekly files share the folder (offense/defense), so exclude 'week='."""
    return [fp for fp in glob.glob(os.path.join(REPORTS, rep, "season=*_weekGroup=REG.json")) if "week=" not in fp]


def weekly() -> pd.DataFrame:
    """Player-game rows: season, week, side, playerId, position, team (nflverse code), franchiseId, snaps."""
    frames = []
    for side in ("offense", "defense"):
        for fp in glob.glob(os.path.join(REPORTS, side, "*week=*.json")):
            p = _params(fp)
            with open(fp, encoding="utf-8") as f:
                rows = json.load(f)["rows"]
            df = pd.DataFrame(rows)
            if df.empty:
                continue
            df = df[["playerId", "position", "team", "franchiseId", SNAP_COL[side]]].rename(columns={SNAP_COL[side]: "snaps"})
            frames.append(df.assign(season=int(p["season"]), week=int(p["week"]), side=side))
    w = pd.concat(frames, ignore_index=True)
    w = w[w["snaps"].fillna(0) > 0].copy()
    w["team"] = w["team"].replace(CODE)
    return w


def season_war() -> pd.DataFrame:
    """Player-season WAR by side (defense report -> defense; passing/rushing/receiving/blocking -> offense)."""
    frames = []
    for rep, side in [("passing", "offense"), ("rushing", "offense"), ("receiving", "offense"), ("blocking", "offense"),
                      ("defense", "defense")]:
        for fp in _season_files(rep):
            with open(fp, encoding="utf-8") as f:
                df = pd.DataFrame(json.load(f)["rows"])
            if "war" in df:
                frames.append(df[["playerId", "war"]].dropna().assign(season=int(_params(fp)["season"]), side=side))
    return pd.concat(frames, ignore_index=True).drop_duplicates(["season", "side", "playerId"])


def season_snaps() -> pd.DataFrame:
    """Player-season snaps from the season reports (blocking: snapCountsOffense, defense: snapCountsDefense). These match the
    summed weekly snaps exactly (checked on 2016) and also exist for 2015, which has no weekly pull."""
    frames = []
    for rep, side, col in [("blocking", "offense", "snapCountsOffense"), ("defense", "defense", "snapCountsDefense")]:
        for fp in _season_files(rep):
            with open(fp, encoding="utf-8") as f:
                df = pd.DataFrame(json.load(f)["rows"])
            frames.append(df[["playerId", col]].rename(columns={col: "season_snaps"})
                          .assign(season=int(_params(fp)["season"]), side=side))
    return pd.concat(frames, ignore_index=True).drop_duplicates(["season", "side", "playerId"])


def player_values(war: pd.DataFrame, snaps: pd.DataFrame) -> pd.DataFrame:
    """Value for season S from season S-1: rate = WAR / (snaps + K)."""
    v = war.merge(snaps, on=["season", "side", "playerId"], how="left")
    v["season_snaps"] = v["season_snaps"].fillna(0)
    v["rate"] = v["war"] / (v["season_snaps"] + K)
    v["season"] = v["season"] + 1                     # applies to the following season
    return v.rename(columns={"war": "war_prev", "season_snaps": "snaps_prev"})


def lineup_value(w: pd.DataFrame, v: pd.DataFrame) -> pd.DataFrame:
    """Team-game-side table."""
    w = w.merge(v[["season", "side", "playerId", "rate"]], on=["season", "side", "playerId"], how="left")
    w["valued"] = w["rate"].notna()
    w["rate"] = w["rate"].fillna(0.0)
    prev = w[["season", "side", "team", "playerId"]].drop_duplicates().assign(season=lambda x: x["season"] + 1, returning=True)
    w = w.merge(prev, on=["season", "side", "team", "playerId"], how="left")
    w["returning"] = w["returning"].notna()
    key = ["season", "week", "team", "side"]
    w["unit_snaps"] = w.groupby(key)["snaps"].transform("max")
    w["share"] = w["snaps"] / w["unit_snaps"]
    w["contrib"] = 1000 * w["share"] * w["rate"]
    out = w.groupby(key).agg(unit_snaps=("unit_snaps", "first"), n_players=("playerId", "size"), value=("contrib", "sum"),
                             valued_share=("share", lambda s: (s * w.loc[s.index, "valued"]).sum() / s.sum()),
                             returning_share=("share", lambda s: (s * w.loc[s.index, "returning"]).sum() / s.sum()))
    qb = w[w["position"] == "QB"].groupby(key)["contrib"].sum().rename("qb_value")
    out = out.join(qb).reset_index()
    out.loc[out["side"] == "offense", "qb_value"] = out.loc[out["side"] == "offense", "qb_value"].fillna(0.0)
    return out


def check_schedule(lv: pd.DataFrame) -> None:
    """Every PFF team-week should be a game in the nflverse drive data, and vice versa."""
    d = base.drives(eligible_only=False)
    d["week"] = d["game_id"].str.split("_").str[1].astype(int)
    games = pd.concat([d[["season", "week", "team"]], d[["season", "week", "opp"]].rename(columns={"opp": "team"})])
    games = games.drop_duplicates()
    games = games[games["season"].isin(SEASONS)]
    pff = lv.loc[lv["season"].isin(base.SEASONS), ["season", "week", "team"]].drop_duplicates()   # drive data starts 2018
    m = pff.merge(games, how="outer", indicator=True)
    print(f"schedule check: {int((m['_merge'] == 'both').sum())} team-weeks matched, "
          f"{int((m['_merge'] == 'left_only').sum())} PFF-only, {int((m['_merge'] == 'right_only').sum())} nflverse-only")
    if (m["_merge"] != "both").any():
        print(m[m["_merge"] != "both"].head(10).to_string(index=False))


def main() -> None:
    w = weekly()
    print(f"weekly player-game rows: {len(w)}; seasons {sorted(w['season'].unique())}; PFF team codes after mapping: "
          f"{w['team'].nunique()}")
    fr = w.groupby("franchiseId")["team"].nunique()
    print(f"franchise ids mapping to more than one code: {list(fr[fr > 1].index)}")
    war = season_war()
    print(f"season WAR rows: {len(war)}; seasons {sorted(war['season'].unique())}")
    v = player_values(war, season_snaps())
    lv = lineup_value(w, v)
    lv = lv[lv["season"].isin(SEASONS)]
    check_schedule(lv)

    os.makedirs(DERIVED, exist_ok=True)
    lv.round(4).to_csv(os.path.join(DERIVED, "lineup_value.csv"), index=False)
    v.round(6).to_csv(os.path.join(DERIVED, "player_value.csv"), index=False)

    print("\nby side and season: mean value, sd across team-games, mean valued share, mean returning share")
    print(lv.groupby(["side", "season"]).agg(value=("value", "mean"), sd=("value", "std"), valued=("valued_share", "mean"),
                                             returning=("returning_share", "mean"), unit_snaps=("unit_snaps", "mean"))
          .round(3).to_string())
    o = lv[lv["side"] == "offense"]
    print(f"\noffense: QB share of value {o['qb_value'].sum() / o['value'].sum():.2f}; "
          f"sd within team-season (game to game) {o.groupby(['season', 'team'])['value'].std().mean():.3f} vs "
          f"between team-seasons {o.groupby(['season', 'team'])['value'].mean().std():.3f}")
    dd = lv[lv["side"] == "defense"]
    print(f"defense: sd within team-season {dd.groupby(['season', 'team'])['value'].std().mean():.3f} vs "
          f"between team-seasons {dd.groupby(['season', 'team'])['value'].mean().std():.3f}")
    print("\nlargest single-game drops in offensive value vs the team's season median (injury / QB-change check):")
    o = o.assign(dev=o["value"] - o.groupby(["season", "team"])["value"].transform("median"))
    print(o.nsmallest(8, "dev")[["season", "week", "team", "value", "qb_value", "dev"]].round(2).to_string(index=False))


if __name__ == "__main__":
    main()
