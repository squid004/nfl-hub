"""Research model R: where does game state (score and clock) change how teams play a drive? Research only, descriptive.

Question (owner, 2026-12-07): garbage time removes lopsided games, but some drives are still played differently, e.g. a team up 7
with 7:00 left in the 4th drains clock. Are score and time at the drive's start enough to identify these drives?

Approach: classify each drive by its state AT THE START (quarter / minutes left in the half, offense score differential). Then
measure behaviour on that drive against a neutral reference and see which states depart from it. Exclusion would be decided by
state, not by the drive's own behaviour: excluding drives because they ran a lot or played slowly would select on what happened
on the drive (and on how it went), which biases the remaining sample.

Behaviour measures (per drive, offense):
  * pass_vs_neutral: share of 1st/2nd-down run/pass snaps that were passes, minus the share expected in the neutral reference at
    the same down and distance bucket (neutral = drives starting in Q1/Q3 with the score within 3).
  * sec_per_snap: game-clock seconds used per scrimmage snap (drive duration / snaps). Confounded by play mix (runs keep the clock
    running), so read together with pass_vs_neutral.
  * no_huddle: share of snaps in no-huddle.
  * resid: drive points minus the baseline curve at the start spot.
Population: single-offense drives with no kneel, win probability 5-95% at the drive's first snap (state still varies).

Run: PYTHONPATH=. python research/r_drive_game_state.py
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
import r_drive_ep_baseline as base  # noqa: E402

SCORE_BINS = [-99, -9, -4, -1, 0, 3, 8, 99]
SCORE_LABELS = ["trail 9+", "trail 4-8", "trail 1-3", "tied", "lead 1-3", "lead 4-8", "lead 9+"]
DIST_BINS = [0, 3, 6, 10, 99]


def drive_behaviour() -> pd.DataFrame:
    """Per-drive behaviour measures joined to the drive table."""
    d = base.drives(eligible_only=False)
    d = d[~d["kneel"] & d["wp0"].between(base.WP_LO, base.WP_HI)]
    frames = []
    for s in base.SEASONS:
        p = base._load(s)
        p = p[p["play_type"].isin(["run", "pass"]) & p["down"].notna()]
        frames.append(p[["game_id", "fixed_drive", "down", "ydstogo", "play_type", "no_huddle", "half_seconds_remaining"]])
    p = pd.concat(frames, ignore_index=True).merge(d[["game_id", "fixed_drive", "qtr", "sd0"]], on=["game_id", "fixed_drive"])
    p["is_pass"] = p["play_type"] == "pass"
    p["dist"] = pd.cut(p["ydstogo"], DIST_BINS, labels=False)
    early = p[p["down"].isin([1, 2])]
    neutral = early[early["qtr"].isin([1, 3]) & early["sd0"].abs().le(3)]
    ref = neutral.groupby(["down", "dist"])["is_pass"].mean().rename("exp_pass")
    early = early.join(ref, on=["down", "dist"])
    g_early = early.groupby(["game_id", "fixed_drive"]).agg(pass_rate=("is_pass", "mean"), exp_pass=("exp_pass", "mean"))
    g_all = p.groupby(["game_id", "fixed_drive"]).agg(snaps=("is_pass", "size"), no_huddle=("no_huddle", "mean"),
                                                      t0=("half_seconds_remaining", "max"), t1=("half_seconds_remaining", "min"))
    d = d.join(g_early, on=["game_id", "fixed_drive"]).join(g_all, on=["game_id", "fixed_drive"])
    d["pass_vs_neutral"] = d["pass_rate"] - d["exp_pass"]
    d["sec_per_snap"] = (d["t0"] - d["t1"]) / (d["snaps"] - 1).where(d["snaps"] > 1)
    curve = pd.read_csv(os.path.join(base.OUT, "r_drive_ep_baseline.csv"), index_col=0)["epd"]
    d["resid"] = d["pts"] - curve.reindex(d["start"].astype(int)).to_numpy()
    d["score"] = pd.cut(d["sd0"], SCORE_BINS, labels=SCORE_LABELS)
    mins = d["hsr0"] / 60
    d["clock"] = np.select(
        [d["qtr"].isin([1, 3]), (d["qtr"] == 2) & (mins > 4), d["qtr"] == 2,
         (d["qtr"] == 4) & (mins >= 10), (d["qtr"] == 4) & (mins >= 6), (d["qtr"] == 4) & (mins >= 4), d["qtr"] == 4],
        ["Q1/Q3", "Q2 >4:00", "Q2 <=4:00", "Q4 10-15", "Q4 6-10", "Q4 4-6", "Q4 <4"], "OT")
    return d


def main() -> None:
    d = drive_behaviour()
    ref_sps = d.loc[(d["clock"] == "Q1/Q3") & d["sd0"].abs().le(3), "sec_per_snap"].mean()
    ref_nh = d.loc[(d["clock"] == "Q1/Q3") & d["sd0"].abs().le(3), "no_huddle"].mean()
    print(f"neutral reference (Q1/Q3, score within 3): {ref_sps:.1f} sec per snap, no-huddle {ref_nh:.1%}\n")
    order = ["Q1/Q3", "Q2 >4:00", "Q4 10-15", "Q4 6-10", "Q4 4-6"]
    t = d[d["clock"].isin(order)].groupby(["clock", "score"], observed=True).agg(
        n=("pts", "size"), pass_vs_neutral=("pass_vs_neutral", "mean"), sec_per_snap=("sec_per_snap", "mean"),
        no_huddle=("no_huddle", "mean"), resid=("resid", "mean"), resid_se=("resid", "sem"))
    t = t.reindex(order, level=0)
    t["sec_per_snap"] = t["sec_per_snap"] - ref_sps
    t = t.rename(columns={"sec_per_snap": "sec_per_snap_vs_neutral"})
    print("behaviour by state at drive start (pass and pace relative to neutral; resid = drive points minus curve):")
    print(t.round(3).to_string())


if __name__ == "__main__":
    main()
