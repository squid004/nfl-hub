"""Research model R: situation index, how far a drive's starting situation pushes play-calling away from neutral. Descriptive.

Question (owner, 2026-12-07): can "playing differently" (draining clock, hurrying) be identified from the situation alone, using
nflverse's expected-pass model (xpass: the chance of a pass given down, distance, field position, score, clock, timeouts, win
probability)?

Definition:
  * First snap: the drive's first run/pass play with an xpass value.
  * Neutral expectation: mean xpass on snaps in neutral situations (drive starts in Q1/Q3, score within 3) with the same down,
    distance bucket (1-3, 4-6, 7-10, 11+) and field-position band (10 yards).
  * Index = xpass(first snap) - neutral expectation, in percentage points. Positive: the situation calls for more passing than
    usual (trailing, hurrying); negative: more running (protecting a lead, draining clock).
It uses only the situation at the start (nflverse's model output, not the team's actual calls), so filtering on it does not
select on what happened on the drive.
Population: single-offense drives with no kneel, win probability 5-95% at the first snap.

Run: PYTHONPATH=. python research/r_drive_situation_index.py -> research/output/r_drive_situation_index.png and .csv
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
import r_drive_ep_baseline as base  # noqa: E402
from r_drive_game_state import SCORE_BINS, SCORE_LABELS  # noqa: E402

DIST_BINS = [0, 3, 6, 10, 99]
CLOCK_ORDER = ["Q1/Q3", "Q2 >4:00", "Q2 <=4:00", "Q4 10-15", "Q4 6-10", "Q4 <6"]


def situation_index() -> pd.DataFrame:
    """One row per drive: state at the start, first-snap xpass, neutral expectation, index (pp), eligibility in the baseline."""
    d = base.drives(eligible_only=False)
    d = d.assign(in_baseline=base.eligible(d))
    d = d[~d["kneel"] & d["wp0"].between(base.WP_LO, base.WP_HI)]
    frames = []
    for s in base.SEASONS:
        p = base._load(s)
        frames.append(p[p["play_type"].isin(["run", "pass"]) & p["xpass"].notna() & p["down"].notna()]
                      [["game_id", "fixed_drive", "play_id", "down", "ydstogo", "yardline_100", "xpass"]])
    p = pd.concat(frames, ignore_index=True).sort_values(["game_id", "play_id"])
    p = p.assign(dist=pd.cut(p["ydstogo"], DIST_BINS, labels=False), band=(p["yardline_100"] - 1) // 10)
    first = p.groupby(["game_id", "fixed_drive"]).first()
    d = d.join(first[["down", "dist", "band", "xpass"]].rename(columns={"down": "down1"}), on=["game_id", "fixed_drive"])
    d = d[d["xpass"].notna()]
    neutral = d[d["qtr"].isin([1, 3]) & d["sd0"].abs().le(3)]
    # Neutral expectation from all neutral snaps (not only first snaps) for stable cells.
    pn = p.merge(neutral[["game_id", "fixed_drive"]], on=["game_id", "fixed_drive"])
    ref = pn.groupby(["down", "dist", "band"])["xpass"].mean().rename("xpass_neutral")
    d = d.join(ref, on=["down1", "dist", "band"])
    d["index_pp"] = 100 * (d["xpass"] - d["xpass_neutral"])
    mins = d["hsr0"] / 60
    d["clock"] = np.select(
        [d["qtr"].isin([1, 3]), (d["qtr"] == 2) & (mins > 4), d["qtr"] == 2,
         (d["qtr"] == 4) & (mins >= 10), (d["qtr"] == 4) & (mins >= 6), d["qtr"] == 4],
        CLOCK_ORDER, "OT")
    d["score"] = pd.cut(d["sd0"], SCORE_BINS, labels=SCORE_LABELS)
    return d


def plot(d: pd.DataFrame, path: str) -> None:
    """Small multiples: index distribution per clock state, shared x axis, +/-5 pp guides."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    blue, ink, ink2, grid, surf = "#2a78d6", "#0b0b0b", "#52514e", "#e6e5e1", "#fcfcfb"
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": grid, "xtick.color": ink2, "ytick.color": ink2})
    fig, axes = plt.subplots(2, 3, figsize=(13, 6.5), sharex=True, facecolor=surf)
    bins = np.arange(-40, 41, 2)
    for ax, c in zip(axes.flat, CLOCK_ORDER):
        x = d.loc[d["clock"] == c, "index_pp"].clip(-40, 40)
        ax.set_facecolor(surf)
        ax.hist(x, bins=bins, color=blue, edgecolor=surf, linewidth=1, weights=np.full(len(x), 100 / max(len(x), 1)))
        for v in (-5, 5):
            ax.axvline(v, color=ink2, lw=0.8, ls=(0, (3, 3)))
        out = (x.abs() > 5).mean()
        ax.set_title(f"{c}  (n {len(x):,}; {out:.0%} beyond +/-5 pp)", loc="left", color=ink, fontsize=10)
        ax.grid(axis="y", color=grid, lw=0.8); ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    for ax in axes[1]:
        ax.set_xlabel("Situation index: first-snap expected pass rate minus neutral (pp)", color=ink2)
    for ax in axes[:, 0]:
        ax.set_ylabel("% of drives", color=ink2)
    fig.suptitle("How far the starting situation pushes play-calling from neutral (2018-2025, start win prob 5-95%)",
                 x=0.01, ha="left", color=ink, fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=140, facecolor=surf)


def main() -> None:
    d = situation_index()
    q = d.groupby("clock")["index_pp"].describe(percentiles=[.05, .25, .5, .75, .95]).reindex(CLOCK_ORDER)
    q["beyond_5pp"] = d.groupby("clock")["index_pp"].apply(lambda s: (s.abs() > 5).mean()).reindex(CLOCK_ORDER)
    q["beyond_10pp"] = d.groupby("clock")["index_pp"].apply(lambda s: (s.abs() > 10).mean()).reindex(CLOCK_ORDER)
    print("index (pp) by clock state at drive start:")
    print(q.drop(columns=["std"]).round(2).to_string())
    print("\nmean index by clock state and score (offense perspective):")
    print(d.pivot_table(index="clock", columns="score", values="index_pp", aggfunc="mean", observed=True).reindex(CLOCK_ORDER).round(1).to_string())
    b = d[d["in_baseline"]]
    print(f"\nbaseline-eligible drives: {len(b)}; |index| > 5 pp: {(b['index_pp'].abs() > 5).mean():.1%}, > 10 pp: "
          f"{(b['index_pp'].abs() > 10).mean():.1%}")
    print("  largest |index| cells inside the baseline (clock x score, mean index, n):")
    cell = b.groupby(["clock", "score"], observed=True)["index_pp"].agg(["mean", "size"])
    print(cell.reindex(cell["mean"].abs().sort_values(ascending=False).index).head(6).round(1).to_string())
    os.makedirs(base.OUT, exist_ok=True)
    d[["game_id", "fixed_drive", "season", "team", "opp", "qtr", "hsr0", "sd0", "clock", "score", "xpass", "xpass_neutral",
       "index_pp", "in_baseline"]].round(4).to_csv(os.path.join(base.OUT, "r_drive_situation_index.csv"), index=False)
    plot(d, os.path.join(base.OUT, "r_drive_situation_index.png"))


if __name__ == "__main__":
    main()
