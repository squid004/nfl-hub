"""v89 (research model R): does measuring drives against the expected-points-per-drive curve make early-season team signal more reliable?

Question (owner, 2026-11-29): the drive-start curve (r_drive_ep_baseline.py) should let us judge teams on small samples, especially
early in the season, by removing where their drives started (kickoffs, punts, turnovers) from what their offense and defense did.
Test: does a team's weeks 1-4 drive residual (points minus the curve's value at each drive's start) predict the rest of its season
better than raw points per drive does?

PRE-REGISTERED (fixed before the first run; do not edit after seeing results, add a revision note instead):
  * Evaluation seasons 2019-2025, regular season. For season S the curve is fitted only on seasons 2018..S-1 (walk-forward), with
    the baseline's method (all fresh series of eligible drives, per-yard variable-bandwidth fit, monotone step).
  * Drives (primary population): the baseline's eligible drives (Q1/Q3 start, no garbage time, single offense). Drive points as in
    the baseline (TD 6 + actual try, FG 3, punt 0, pick-six -6 - try, safety -2).
  * Units: offense (drives a team had) and defense (drives a team faced), one value per team-season per unit.
  * Early metric, weeks 1..W (primary W = 4), mean over the team's drives of:
      raw = drive points (the BASELINE metric: plain points per drive)
      adj = drive points - curve(start spot)  (the candidate)
  * Target (primary): rest of season (weeks > W) mean of adj, i.e. the unit's field-position-free drive scoring. Secondary target:
    rest-of-season raw points per drive (reported, not part of the rule).
  * Statistic: Pearson r across team-seasons between early metric and target, per unit; dr = r(adj) - r(raw). Pooled dr = mean of
    the offense and defense dr. 95% interval from a paired bootstrap over team-seasons (2,000 draws, seed 20261129).
  * ADOPTION RULE: adopt the curve as R's drive-start yardstick for team drive metrics if the pooled dr has a 95% interval whose
    lower bound is above 0 AND neither unit's dr is below -0.02. Otherwise NO-GO (keep raw points per drive / revisit).
  * Secondary, reported only: W = 2, 6, 8; nflverse first-snap ep as the yardstick instead of the curve (does the bespoke curve beat
    the existing EP model?); a wider population (any quarter, drive start with >= 2:00 left in the half and start win probability
    5-95%; the Q1/Q3 curve applied unchanged); dr per season.

Run: PYTHONPATH=. python research/edge_signal_test_v89_drive_curve_early_season_reliability.py
  -> research/output/v89_drive_curve_early_reliability.csv
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
import r_drive_ep_baseline as base  # noqa: E402

EVAL = list(range(2019, 2026))
W_PRIMARY, W_ALL = 4, [2, 4, 6, 8]
N_BOOT, SEED = 2000, 20261129
OUT = os.path.join(os.path.dirname(__file__), "output", "v89_drive_curve_early_reliability.csv")


def walk_forward_curves(elig: pd.DataFrame) -> dict[int, np.ndarray]:
    """Curve (index 0 = yardline_100 1) for each evaluation season, fitted on fresh series from earlier seasons only."""
    sr = base.series_table(elig)
    f = sr[sr["fresh"]]
    curves = {}
    for s in EVAL:
        prior = f[f["season"] < s]
        curves[s] = base._fit(*base._per_yard(prior["spot"].to_numpy(), prior["pts"].to_numpy(float)))
    return curves


def add_yardsticks(d: pd.DataFrame, curves: dict[int, np.ndarray]) -> pd.DataFrame:
    """Per-drive residuals against the walk-forward curve and against nflverse first-snap ep; week parsed from game_id."""
    d = d[d["season"].isin(EVAL)].copy()
    d["week"] = d["game_id"].str.split("_").str[1].astype(int)
    spot = d["start"].astype(int).to_numpy() - 1
    d["exp_curve"] = [curves[s][i] for s, i in zip(d["season"], spot)]
    d["raw"] = d["pts"]
    d["adj"] = d["pts"] - d["exp_curve"]
    d["adj_ep"] = d["pts"] - d["ep0"]
    return d


def team_table(d: pd.DataFrame, w: int) -> pd.DataFrame:
    """One row per team-season-unit: early means (weeks <= w) of raw/adj/adj_ep, rest-of-season targets, early drive count."""
    rows = []
    for unit, key in [("offense", "team"), ("defense", "opp")]:
        g = d.assign(early=d["week"] <= w)
        e = g[g["early"]].groupby(["season", key])[["raw", "adj", "adj_ep"]].agg(["mean"]).droplevel(1, axis=1)
        e["n_early"] = g[g["early"]].groupby(["season", key]).size()
        late = g[~g["early"]].groupby(["season", key]).agg(t_adj=("adj", "mean"), t_raw=("raw", "mean"))
        t = e.join(late, how="inner").reset_index().rename(columns={key: "team"})
        rows.append(t.assign(unit=unit))
    return pd.concat(rows, ignore_index=True)


def corr_set(t: pd.DataFrame, target: str = "t_adj") -> dict[str, float]:
    """r of each early metric with the target, per unit."""
    out = {}
    for unit, g in t.groupby("unit"):
        for m in ["raw", "adj", "adj_ep"]:
            out[f"{unit}_{m}"] = g[m].corr(g[target])
    return out


def boot_dr(t: pd.DataFrame, a: str, b: str, target: str = "t_adj") -> tuple[dict[str, float], np.ndarray]:
    """Point estimates of dr = r(a) - r(b) per unit and pooled, plus pooled bootstrap draws (resampling team-seasons, both units)."""
    def dr(tt: pd.DataFrame) -> dict[str, float]:
        c = corr_set(tt, target)
        res = {u: c[f"{u}_{a}"] - c[f"{u}_{b}"] for u in ["offense", "defense"]}
        res["pooled"] = (res["offense"] + res["defense"]) / 2
        return res
    keys = t[["season", "team"]].drop_duplicates().reset_index(drop=True)
    idx = t.set_index(["season", "team"])
    rng = np.random.default_rng(SEED)
    draws = np.empty(N_BOOT)
    for i in range(N_BOOT):
        pick = keys.iloc[rng.integers(0, len(keys), len(keys))]
        tt = idx.loc[pd.MultiIndex.from_frame(pick)].reset_index()
        draws[i] = dr(tt)["pooled"]
    return dr(t), draws


def main() -> None:
    all_d = base.drives(eligible_only=False)
    elig = all_d[all_d["qtr"].isin([1, 3]) & (all_d["wp_min"] >= base.WP_LO) & (all_d["wp_max"] <= base.WP_HI)]
    print(f"  drives: {len(all_d)} single-offense, {len(elig)} eligible", file=sys.stderr)
    curves = walk_forward_curves(elig)
    prim = add_yardsticks(elig, curves)
    wide = add_yardsticks(all_d[(all_d["hsr0"] >= 120) & all_d["wp0"].between(base.WP_LO, base.WP_HI)], curves)

    # Primary test.
    t = team_table(prim, W_PRIMARY)
    est, draws = boot_dr(t, "adj", "raw")
    lo, hi = np.percentile(draws, [2.5, 97.5])
    c = corr_set(t)
    print(f"\nPRIMARY: weeks 1-{W_PRIMARY} -> rest of season, target = rest-of-season drive residual vs curve")
    print(f"  team-seasons: {t['season'].nunique()} seasons, {len(t) // 2} per unit; early drives per team-unit: "
          f"median {t['n_early'].median():.0f} (range {t['n_early'].min()}-{t['n_early'].max()})")
    for u in ["offense", "defense"]:
        print(f"  {u:8s} r(raw) {c[f'{u}_raw']:.3f}  r(adj) {c[f'{u}_adj']:.3f}  dr {est[u]:+.3f}")
    print(f"  pooled dr {est['pooled']:+.3f}  95% CI [{lo:+.3f}, {hi:+.3f}]")
    adopt = lo > 0 and min(est["offense"], est["defense"]) >= -0.02
    print(f"  VERDICT: {'ADOPT' if adopt else 'NO-GO'}")

    # Secondary: other targets, windows, yardsticks, population.
    rows = []
    for pop_name, pop in [("primary", prim), ("wide", wide)]:
        for w in W_ALL:
            tt = team_table(pop, w)
            for target in ["t_adj", "t_raw"]:
                cc = corr_set(tt, target)
                for u in ["offense", "defense"]:
                    rows.append({"population": pop_name, "weeks": w, "target": target, "unit": u, "n_teams": int((tt["unit"] == u).sum()),
                                 "median_early_drives": float(tt.loc[tt["unit"] == u, "n_early"].median()),
                                 "r_raw": cc[f"{u}_raw"], "r_adj_curve": cc[f"{u}_adj"], "r_adj_nflverse_ep": cc[f"{u}_adj_ep"]})
    res = pd.DataFrame(rows)
    res["dr_curve_vs_raw"] = res["r_adj_curve"] - res["r_raw"]
    res["dr_curve_vs_ep"] = res["r_adj_curve"] - res["r_adj_nflverse_ep"]
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    res.round(4).to_csv(OUT, index=False)
    print("\nSECONDARY (r with rest-of-season target):")
    print(res.round(3).to_string(index=False))

    # Secondary: dr per season for the primary setup.
    per = []
    for s, g in t.groupby("season"):
        cs = corr_set(g)
        per.append(f"{s} {((cs['offense_adj'] - cs['offense_raw']) + (cs['defense_adj'] - cs['defense_raw'])) / 2:+.3f}")
    print("\nprimary pooled dr by season: " + ", ".join(per))
    est_ep, draws_ep = boot_dr(t, "adj", "adj_ep")
    lo2, hi2 = np.percentile(draws_ep, [2.5, 97.5])
    print(f"curve vs nflverse ep yardstick (primary setup): pooled dr {est_ep['pooled']:+.3f} [{lo2:+.3f}, {hi2:+.3f}]")


if __name__ == "__main__":
    main()
