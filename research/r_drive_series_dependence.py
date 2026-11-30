"""Research model R: do first downs beget first downs? Tests whether a mid-drive 1st-and-10 is a fair stand-in for a drive start
when building the expected-points-per-drive baseline. Research only, descriptive.

Question (owner, 2026-11-24): if every fresh set of downs (not just the drive's first) were used as a "start" for the EPD curve we
would have far more data. That is fair only if a series' prospects depend on field position alone, not on how many first downs
the drive has already earned.

Definitions (fixed before the first run):
  * Same population as r_drive_ep_baseline.py: regular season 2018-2025, drive starts in Q1/Q3, no garbage time (all snaps of the
    drive at win probability 5-95%), single-offense drives. Series snaps are further restricted to Q1/Q3 so time stays out.
  * Series = nflfastR `series` (a fresh set of downs). k = its number within the drive (1 = the drive's first series). A series
    "converts" when nflfastR series_success = 1 (it ended in a first down or touchdown).
  * Only fresh series are used: first snap is 1st-and-10 or 1st-and-goal (ydstogo == yardline_100), snapped in Q1/Q3
    (definition shared with r_drive_ep_baseline.series_table). Revised 2026-11-24: the first run required ydstogo 10 and so
    silently dropped 1st-and-goal series inside the 10.
  * Test 1 (conversion): P(convert) by k within 10-yard field-position bands, then a logistic model
      convert ~ C(spot band) + C(k capped at 5) [+ offense-season and defense-season fixed effects]
    The fixed effects separate "momentum" (a hot drive) from selection (good offenses reach k=3 more often).
  * Test 2 (stand-in): remaining drive points from the series' first snap (drive points as in the baseline: TD 6+try, FG 3, punt 0)
    compared between k=1 and k>=2 1st-and-10 snaps at the same spot, as a mean residual against the k=1 smoothed curve, raw and
    with an offense-season adjustment.

Run: PYTHONPATH=. python research/r_drive_series_dependence.py
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

sys.path.insert(0, os.path.dirname(__file__))
import r_drive_ep_baseline as base  # noqa: E402


def series_table() -> pd.DataFrame:
    """Fresh series of eligible drives (shared definition in r_drive_ep_baseline.series_table), plus band, k cap and team-season keys."""
    sr = base.series_table(base.drives())
    sr = sr[sr["fresh"]]
    return sr.assign(band=(sr["yardline_100"].clip(1, 99) // 10 * 10).astype(int), kcap=sr["k"].clip(upper=5),
                     off=sr["posteam"] + sr["season"].astype(str), dfn=sr["defteam"] + sr["season"].astype(str))


def main() -> None:
    sr = series_table()
    print(f"\nfresh series: {len(sr)} (1st-and-goal: {int(sr['goal_to_go'].sum())}); drives: {sr.groupby(['game_id', 'fixed_drive']).ngroups}; "
          f"series per drive {len(sr) / sr.groupby(['game_id', 'fixed_drive']).ngroups:.2f}")
    print("series_result mix:", sr["series_result"].value_counts().head(8).to_dict())

    # Test 1a: raw conversion by k within field-position bands (1st-and-10 and 1st-and-goal).
    f10 = sr
    tab = f10.pivot_table(index="band", columns="kcap", values="series_success", aggfunc="mean").round(3)
    cnt = f10.pivot_table(index="band", columns="kcap", values="series_success", aggfunc="size")
    print("\nP(series converts), fresh series, by yards-to-goal band (rows) and series number k (cols, 5 = 5+):")
    print(tab.to_string())
    print("counts:")
    print(cnt.to_string())

    # Test 1b: logistic models. k effect net of spot, then net of offense/defense quality.
    m0 = smf.logit("series_success ~ C(band) + C(kcap)", data=f10).fit(disp=0)
    m1 = smf.logit("series_success ~ C(band) + C(kcap) + C(off) + C(dfn)", data=f10).fit(disp=0, maxiter=200)
    print("\nlogit coefficients on k (vs k=1), log-odds [95% CI]:")
    for name, m in [("spot only", m0), ("+ offense/defense-season FE", m1)]:
        ci = m.conf_int()
        terms = [t for t in m.params.index if t.startswith("C(kcap)")]
        print(f"  {name}: " + "; ".join(f"k={t[-2]} {m.params[t]:+.3f} [{ci.loc[t, 0]:+.3f}, {ci.loc[t, 1]:+.3f}]" for t in terms))
    # Translate to probability at the average conversion rate.
    p_bar = f10["series_success"].mean()
    for name, m in [("spot only", m0), ("+ FE", m1)]:
        terms = [t for t in m.params.index if t.startswith("C(kcap)")]
        lo = np.log(p_bar / (1 - p_bar))
        print(f"  {name}, as P at league avg {p_bar:.3f}: " + ", ".join(
            f"k={t[-2]} {1 / (1 + np.exp(-(lo + m.params[t]))) - p_bar:+.3f}" for t in terms))

    # Test 2: remaining drive points from the series' first snap, k=1 curve vs k>=2 snaps at the same spot.
    k1s = f10[f10["k"] == 1]
    curve = pd.Series(base._fit(*base._per_yard(k1s["spot"].to_numpy(), k1s["pts"].to_numpy(float))), index=base.YARDS)
    f10 = f10.assign(resid=f10["pts"] - curve.reindex(f10["spot"]).to_numpy())
    # Offense-season adjustment: subtract the offense-season's mean k=1 residual over its OTHER drives (leave-one-drive-out), since a
    # drive that reaches k=5 also has a large k=1 residual and would otherwise bias its own adjustment.
    k1 = f10[f10["k"] == 1][["game_id", "fixed_drive", "off", "resid"]].rename(columns={"resid": "r1"})
    tot = k1.groupby("off")["r1"].agg(["sum", "size"])
    f10 = f10.merge(k1[["game_id", "fixed_drive", "r1"]], on=["game_id", "fixed_drive"], how="left")
    own = f10["r1"].fillna(0)
    n_other = f10["off"].map(tot["size"]) - f10["r1"].notna()
    f10 = f10.assign(resid_adj=f10["resid"] - (f10["off"].map(tot["sum"]) - own) / n_other)
    print("\nremaining drive points vs the k=1 (drive-start) curve, fresh-series snaps, mean residual by k (se):")
    agg = f10.groupby("kcap").agg(n=("resid", "size"), raw=("resid", "mean"), raw_se=("resid", "sem"),
                                  off_adj=("resid_adj", "mean"), adj_se=("resid_adj", "sem"))
    print(agg.round(3).to_string())
    print("\nk>=2 minus k=1 residual by band (raw, se):")
    rows = []
    for b, g in f10.groupby("band"):
        a, z = g.loc[g["k"] == 1, "resid"], g.loc[g["k"] >= 2, "resid"]
        if len(a) > 30 and len(z) > 30:
            rows.append({"band": b, "n_start": len(a), "n_late": len(z), "diff": z.mean() - a.mean(),
                         "se": np.sqrt(a.var() / len(a) + z.var() / len(z))})
    print(pd.DataFrame(rows).round(3).to_string(index=False))

    # What pooling buys: the baseline fit on drive starts (k=1) only vs on every fresh series.
    pooled = pd.Series(base._fit(*base._per_yard(f10["spot"].to_numpy(), f10["pts"].to_numpy(float))), index=base.YARDS)
    print("\nfitted remaining drive points, drive starts only vs all fresh series (n = series within +/-2 yards):")
    for c in [90, 80, 75, 70, 60, 50, 40, 30, 20, 15, 10, 5, 3, 1]:
        print(f"  {c:>2} to goal: starts {curve[c]:.2f} (n {int((f10['k'].eq(1) & f10['spot'].between(c - 2, c + 2)).sum())}), "
              f"all {pooled[c]:.2f} (n {int(f10['spot'].between(c - 2, c + 2).sum())})")


if __name__ == "__main__":
    main()
