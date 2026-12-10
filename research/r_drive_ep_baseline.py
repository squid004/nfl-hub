"""Research model R: baseline expected points per drive (EPD baseline) by yard line, with time taken out. Research only, descriptive.

Question (owner, 2026-11-23): with no time pressure, how many points does an average drive score from each yard line?

Definitions (fixed before the first run):
  * Drive: nflverse (game_id, fixed_drive), regular season 2018-2025 (nflfastR's current era, era4), offensive plays only.
  * No time pressure: the drive begins in Q1 or Q3 (see the 2026-12-07 revision for Q2) (15:00 or more left in the half), so the clock cannot end it and no team is
    protecting a lead late. Garbage-time drives are discarded (any snap with win probability under 5% or over 95%), as in v83.
  * Drive points, offense's perspective (owner, 2026-11-23: place kicking counts for the offense, a punt is 0):
      offensive TD on a run/pass play = 6 + the try's actual result (PAT good 1, two-point success 2, else 0), FG made = 3,
      interception/fumble returned for a TD by the defense = -6 minus that team's try result, safety on a run/pass play or offensive
      penalty = -2, everything else 0 (punts, missed FGs, turnovers, end of half).
    Points scored on punt or FG plays by the other side (return TDs, blocked kicks) are punt/return special teams and count 0 here.
    pts7 keeps the earlier flat-7 TD convention for comparison.
  * Outcomes are derived from play-level flags and cross-checked against nflverse's own fixed_drive_result.

Revision 2026-11-24 (owner: "do it", after r_drive_series_dependence.py found no first-down momentum):
  * Observations are every FRESH SERIES of an eligible drive, not only the drive's first snap: the first snap of an nflfastR series
    that is 1st-and-10 or 1st-and-goal (ydstogo == yardline_100), snapped in Q1/Q3. Its value is the drive's remaining points (all
    drive points come at the end of the drive). A series's prospects depend on spot, not on first downs already earned.
  * Curve per yard line: local-linear Gaussian kernel on per-yard means (weighted by series count) whose bandwidth narrows toward
    either goal line (1.5 yards within 10 of it, rising linearly to 5 yards 30 from it), then a weighted monotone fit forcing
    value to never rise as distance to the goal line grows.
  * Intervals: Poisson bootstrap resampling whole drives (one drive contributes several series), refitting the curve each time.
  * The previous drive-start-only curve (5-yard kernel, no monotone step) is kept in the output as start_only for comparison.
Revision 2026-12-07 (owner): eligible drives also include Q2 drives starting with more than 4:00 left in the half (Q2 drives from
4:00 up scored like Q1/Q3 drives: residual ~0, end-of-half rate under 0.5%), and every drive containing a qb_kneel is excluded (a
kneel is a clock decision, not offense or defense performance). Q4 and overtime drives stay excluded entirely (play-calling shifts
with score from the start of Q4: r_drive_game_state.py, r_drive_situation_index.py); they are for a separate late-game block. Fresh series no longer need a Q1/Q3 snap: a series inside an
eligible drive inherits the drive's time-free status (a Q2 drive starting at 4:01 can reach the 2:00 warning; accepted).
Revision 2026-12-07b (owner): garbage time is judged at the drive's first snap only (win probability 5-95%), replacing the earlier
every-snap rule, which dropped drives that crossed the threshold during the drive (disproportionately successful drives by strong
teams).
Diagnostics only (not part of the baseline): nflverse ep on the same snaps, home vs away, and roof (open -> outdoors, closed -> dome).

Run: PYTHONPATH=. python research/r_drive_ep_baseline.py  -> research/output/r_drive_ep_baseline.csv
"""
from __future__ import annotations

import os
import sys
import time

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression

HERE = os.path.dirname(__file__)
CACHE = os.path.join(HERE, "cache")
OUT = os.path.join(HERE, "output")
PBP_URL = "https://github.com/nflverse/nflverse-data/releases/download/pbp/play_by_play_{season}.csv.gz"
SEASONS = list(range(2018, 2026))
WP_LO, WP_HI = 0.05, 0.95
OFF_PLAYS = ["run", "pass", "no_play", "punt", "field_goal", "qb_kneel", "qb_spike", "extra_point"]
SCRIMMAGE = {"run", "pass", "qb_kneel", "qb_spike"}
SERIES_PLAYS = {"run", "pass", "no_play", "qb_kneel", "qb_spike"}
WANT = {"game_id", "play_id", "fixed_drive", "fixed_drive_result", "posteam", "defteam", "home_team", "location", "roof", "play_type",
        "yardline_100", "qtr", "half_seconds_remaining", "wp", "ep", "down", "ydstogo", "touchdown", "td_team", "field_goal_result",
        "safety", "season_type", "play_deleted", "extra_point_result", "two_point_attempt", "two_point_conv_result",
        "series", "series_success", "series_result", "score_differential", "posteam_timeouts_remaining",
        "defteam_timeouts_remaining", "xpass", "no_huddle"}
YARDS = np.arange(1, 100)


def _load(season: int) -> pd.DataFrame:
    """Offensive plays (and PAT/two-point tries) of the season's regular-season games, cached per season (gitignored)."""
    path = os.path.join(CACHE, f"drive_v3_{season}.parquet")
    if os.path.exists(path):
        return pd.read_parquet(path)
    for attempt in range(6):
        try:
            df = pd.read_csv(PBP_URL.format(season=season), compression="gzip", low_memory=False, usecols=lambda c: c in WANT)
            break
        except Exception as exc:  # noqa: BLE001
            if attempt == 5:
                raise
            print(f"    {season}: download failed ({exc}); retry {attempt + 1}/5", file=sys.stderr)
            time.sleep(15 * (attempt + 1))
    df = df[(df["season_type"] == "REG") & (df["play_deleted"].fillna(0) != 1)]
    df = df[df["play_type"].isin(OFF_PLAYS) & df["posteam"].notna() & df["fixed_drive"].notna()].sort_values(["game_id", "play_id"])
    df["season"] = season
    os.makedirs(CACHE, exist_ok=True)
    df.to_parquet(path)
    return df


def _drive_points(plays: pd.DataFrame) -> pd.DataFrame:
    """Per-play points from the posteam's perspective (see module docstring). Try rows (PAT / two-point) carry their own result in
    try_pts; drives() signs them against the drive's offense, since after a pick-six the try belongs to the other team."""
    is_try = (plays["play_type"] == "extra_point") | (plays["two_point_attempt"].fillna(0) == 1)
    scrim = plays["play_type"].isin(SCRIMMAGE) & ~is_try
    td = plays["touchdown"].fillna(0) == 1
    pts = np.where(scrim & td & (plays["td_team"] == plays["posteam"]), 6, 0)
    pts = np.where(scrim & td & (plays["td_team"] == plays["defteam"]), -6, pts)
    pts = np.where((plays["play_type"] == "field_goal") & (plays["field_goal_result"] == "made"), 3, pts)
    # Safeties on no_play rows are offensive penalties in the end zone, so they belong to the offense too.
    pts = np.where(((scrim | (plays["play_type"] == "no_play")) & ~is_try) & (plays["safety"].fillna(0) == 1), -2, pts)
    try_pts = np.where(plays["extra_point_result"] == "good", 1, 0)
    try_pts = np.where(plays["two_point_conv_result"] == "success", 2, try_pts)
    return plays.assign(pts=pts, is_try=is_try, try_pts=np.where(is_try, try_pts, 0))


def eligible(d: pd.DataFrame) -> pd.Series:
    """Time-free, non-garbage, non-kneel drives: start in Q1/Q3, or in Q2 with more than 4:00 left in the half (owner, 2026-12-07);
    no qb_kneel play on the drive; win probability 5-95% at the drive's first snap (owner, 2026-12-07: only drives that START in
    garbage time are removed; a drive that crosses 95% on its way to scoring is kept, otherwise strong teams lose the drives that
    built their lead). Q4 and overtime drives are excluded by design (owner,
    2026-12-07): from the start of Q4 the situation index splits by score (68% of Q4 10-15:00 drives move expected pass rate by more
    than 5 pp), so late-game drives are left for a separate metric or model."""
    timed_ok = d["qtr"].isin([1, 3]) | ((d["qtr"] == 2) & (d["hsr0"] > 240))
    return timed_ok & ~d["kneel"] & d["wp0"].between(WP_LO, WP_HI)


def drives(eligible_only: bool = True) -> pd.DataFrame:
    """One row per drive: start spot, points, outcome, first-snap nflverse ep / wp / clock, home flag, roof group. By default only the
    baseline's eligible drives (Q1/Q3 start, no garbage time); eligible_only=False keeps every single-offense drive for callers that
    apply their own filter."""
    frames = []
    for s in SEASONS:
        print(f"  loading {s}", file=sys.stderr)
        p = _drive_points(_load(s))
        off = p[~p["is_try"]].assign(td_off=lambda x: x["pts"] == 6, td_def=lambda x: x["pts"] == -6)
        g = off.groupby(["game_id", "fixed_drive"], sort=False)
        d = g.agg(season=("season", "first"), team=("posteam", "first"), opp=("defteam", "first"), wp0=("wp", "first"),
                  hsr0=("half_seconds_remaining", "first"), sd0=("score_differential", "first"),
                  kneel=("play_type", lambda s: bool((s == "qb_kneel").any())), n_off=("posteam", "nunique"), start=("yardline_100", "first"),
                  qtr=("qtr", "first"), down=("down", "first"), ydstogo=("ydstogo", "first"), ep0=("ep", "first"),
                  wp_min=("wp", "min"), wp_max=("wp", "max"), base=("pts", "sum"), n_td_off=("td_off", "sum"), n_td_def=("td_def", "sum"),
                  nv_result=("fixed_drive_result", "first"), home_team=("home_team", "first"), location=("location", "first"),
                  roof=("roof", "first")).reset_index()
        # Try results, signed against the drive's offense (a pick-six's try belongs to the other team).
        tries = p[p["is_try"]].merge(d[["game_id", "fixed_drive", "team"]], on=["game_id", "fixed_drive"])
        tries["signed"] = np.where(tries["posteam"] == tries["team"], tries["try_pts"], -tries["try_pts"])
        tsum = tries.groupby(["game_id", "fixed_drive"])["signed"].sum()
        d["try_pts"] = d.set_index(["game_id", "fixed_drive"]).index.map(tsum).fillna(0).to_numpy()
        d["pts"] = d["base"] + d["try_pts"]
        d["pts7"] = d["base"] + d["n_td_off"] - d["n_td_def"]
        frames.append(d)
    d = pd.concat(frames, ignore_index=True)
    n_all = len(d)
    d = d[(d["n_off"] == 1) & d["start"].between(1, 99)]
    if eligible_only:
        d = d[eligible(d)]
        print(f"  drives: {n_all} total, {len(d)} eligible (Q1/Q3, or Q2 with > 4:00 left; no kneels; no garbage time)", file=sys.stderr)
    d = d.assign(home=np.where(d["location"] == "Neutral", np.nan, (d["team"] == d["home_team"]).astype(float)),
                 roof_grp=d["roof"].map({"outdoors": "outdoors", "open": "outdoors", "dome": "dome", "closed": "dome"}))
    return d


def series_table(d: pd.DataFrame) -> pd.DataFrame:
    """One row per series of an eligible drive whose first snap is a 1st down by the drive's offense: spot, down/distance, k (series
    number within the drive), conversion, drive points, first-snap ep. `fresh` marks 1st-and-10 / 1st-and-goal snapped in Q1/Q3."""
    frames = []
    for s in SEASONS:
        p = _load(s)
        p = p[p["play_type"].isin(SERIES_PLAYS) & p["series"].notna()]
        first = p.groupby(["game_id", "series"], sort=False).first().reset_index()
        frames.append(first[["game_id", "fixed_drive", "series", "season", "posteam", "defteam", "down", "ydstogo", "yardline_100",
                             "qtr", "ep", "series_success", "series_result"]])
    sr = pd.concat(frames, ignore_index=True)
    keep = ["game_id", "fixed_drive", "team", "pts", "pts7", "n_td_off", "home", "roof_grp"]
    sr = sr.merge(d[keep], on=["game_id", "fixed_drive"])
    sr = sr[(sr["posteam"] == sr["team"]) & (sr["down"] == 1)].sort_values(["game_id", "series"])
    sr["k"] = sr.groupby(["game_id", "fixed_drive"]).cumcount() + 1
    goal = sr["ydstogo"] == sr["yardline_100"]
    sr = sr.assign(spot=sr["yardline_100"].astype(int), goal_to_go=goal,
                   fresh=((sr["ydstogo"] == 10) | goal) & sr["yardline_100"].between(1, 99),
                   drive_id=sr.groupby(["game_id", "fixed_drive"]).ngroup())
    return sr


def _bw(x0: float) -> float:
    """Kernel bandwidth: 1.5 yards within 10 of either goal line, linear to 5 yards 30 from it, 5 in between. The own-goal end was
    added after the first run of this revision showed the 5-yard kernel lifting the own 1 from a raw 0.25 (safety risk) to 0.85."""
    return float(np.interp(min(x0, 100 - x0), [10, 30], [1.5, 5.0]))


def _fit(sums: np.ndarray, counts: np.ndarray, monotone: bool = True, bw: float | None = None) -> np.ndarray:
    """Curve over yard lines 1..99 from per-yard sums and counts (index 0 = the 1). Local-linear Gaussian kernel on per-yard means
    weighted by count (variable bandwidth unless bw is fixed), then optionally a count-weighted fit forcing value to never rise with
    distance to the goal line."""
    has = counts > 0
    x, y, n = YARDS[has].astype(float), sums[has] / counts[has], counts[has]
    out = np.empty(len(YARDS))
    for i, x0 in enumerate(YARDS):
        w = n * np.exp(-0.5 * ((x - x0) / (bw or _bw(x0))) ** 2)
        X = np.column_stack([np.ones_like(x), x - x0])
        out[i] = np.linalg.solve(X.T @ (w[:, None] * X), X.T @ (w * y))[0]
    if monotone:
        out = IsotonicRegression(increasing=False).fit_transform(YARDS, out, sample_weight=np.maximum(counts, 1))
    return out


def _per_yard(spot: np.ndarray, val: np.ndarray, w: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Per-yard (1..99) weighted sums and counts."""
    w = np.ones(len(spot)) if w is None else w
    return np.bincount(spot - 1, weights=val * w, minlength=99), np.bincount(spot - 1, weights=w, minlength=99)


def _check_outcomes(d: pd.DataFrame) -> None:
    """Cross-check derived outcomes (flat-7 version) against nflverse fixed_drive_result, and report try results on TD drives."""
    expect = {"Touchdown": 7, "Field goal": 3, "Opp touchdown": -7, "Safety": -2}
    e = d["nv_result"].map(expect).fillna(0)
    agree = (e == d["pts7"]).mean()
    print(f"  outcome check vs fixed_drive_result: {agree:.4f} agree", file=sys.stderr)
    tdd = d[d["n_td_off"] == 1]
    print(f"  offensive TD drives: {len(tdd)}; try points {tdd['try_pts'].value_counts().sort_index().to_dict()}; "
          f"mean TD drive value {tdd['pts'].mean():.3f}", file=sys.stderr)


def main() -> None:
    d = drives()
    _check_outcomes(d)
    sr = series_table(d)
    f = sr[sr["fresh"]].copy()
    print(f"  fresh series: {len(f)} from {f['drive_id'].nunique()} drives ({int(f['goal_to_go'].sum())} 1st-and-goal)", file=sys.stderr)

    spot, pts = f["spot"].to_numpy(), f["pts"].to_numpy(float)
    s, c = _per_yard(spot, pts)
    curve = _fit(s, c)
    curve_nomono = _fit(s, c, monotone=False)
    curve7 = _fit(*_per_yard(spot, f["pts7"].to_numpy(float)))
    st = d[d["start"].between(1, 99)]
    start_only = _fit(*_per_yard(st["start"].astype(int).to_numpy(), st["pts"].to_numpy(float)), monotone=False, bw=5.0)

    # Poisson bootstrap over drives: each drive gets one Poisson(1) weight shared by all its series.
    rng = np.random.default_rng(20261124)
    drive_idx = f["drive_id"].to_numpy()
    n_drives = drive_idx.max() + 1
    boots = np.empty((500, 99))
    for b in range(500):
        w = rng.poisson(1.0, n_drives)[drive_idx].astype(float)
        boots[b] = _fit(*_per_yard(spot, pts, w))
    lo, hi = np.percentile(boots, [2.5, 97.5], axis=0)

    f = f.assign(is_td=f["n_td_off"] == 1, is_fg=(f["pts"] == 3) & (f["n_td_off"] == 0))
    by = f.groupby("spot").agg(n_series=("pts", "size"), n_goal_to_go=("goal_to_go", "sum"), raw=("pts", "mean"),
                               p_td=("is_td", "mean"), p_fg=("is_fg", "mean"), p_opp=("pts", lambda v: (v < 0).mean()),
                               nflverse_ep=("ep", "mean")).reindex(YARDS)
    by.index.name = "yardline_100"
    by["n_starts"] = st["start"].astype(int).value_counts().reindex(YARDS).fillna(0).astype(int).to_numpy()
    by = by.assign(epd=curve, ci_lo=lo, ci_hi=hi, epd_no_monotone=curve_nomono, epd_flat7=curve7, start_only=start_only)
    os.makedirs(OUT, exist_ok=True)
    by.round(4).to_csv(os.path.join(OUT, "r_drive_ep_baseline.csv"))

    # Readable table: every yard inside the 10, then 5-yard steps.
    show = list(range(1, 11)) + [15, 20, 25, 30, 35, 40, 45, 50, 55, 60, 65, 70, 75, 80, 85, 90, 95, 99]
    t = by.loc[show].copy()
    t.insert(0, "field", [f"own {100 - y}" if y > 50 else ("midfield" if y == 50 else f"opp {y}") for y in show])
    t["ci95"] = [f"{a:.2f} to {z:.2f}" for a, z in zip(t["ci_lo"], t["ci_hi"])]
    cols = ["field", "n_series", "n_starts", "raw", "epd_no_monotone", "epd", "ci95", "start_only", "p_td", "p_fg"]
    print(t[cols].round(2).to_string())

    # Diagnostics (not part of the baseline).
    print("\nnflverse next-score ep vs drive-points baseline, fresh series, by 10-yard band:")
    band = (f["spot"] - 1) // 10 * 10 + 1
    print(f.groupby(band).agg(n=("pts", "size"), drive_pts=("pts", "mean"), nflverse_ep=("ep", "mean")).round(2).to_string())
    resid = f["pts"].to_numpy() - curve[spot - 1]
    print("\nmean residual vs the baseline curve (points per series):")
    print("  home minus away (neutral excluded): "
          f"{resid[f['home'] == 1].mean() - resid[f['home'] == 0].mean():+.3f}")
    print("  dome minus outdoors (open->outdoors, closed->dome): "
          f"{resid[f['roof_grp'] == 'dome'].mean() - resid[f['roof_grp'] == 'outdoors'].mean():+.3f}")
    print("  by season: " + ", ".join(f"{s_} {resid[f['season'] == s_].mean():+.2f}" for s_ in SEASONS))


if __name__ == "__main__":
    main()
