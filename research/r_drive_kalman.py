"""Research model R: Kalman-filter ratings for every offense and defense from drive deltas. Research building block, descriptive.

Idea (owner, 2026-12-08): rate each offense and defense like Elo, game by game, so opponent strength is built in without fitting a
whole season. A Kalman filter is used instead of fixed-K Elo, so each unit carries an uncertainty that sets how far a game moves it.

Model
  * Drive expectation: curve(start spot) + L + O[offense] + D[defense]. O = offense points per drive above the curve, D = points
    per drive the defense allows above the curve (lower is better), L = league scoring level (absorbs season-to-season shifts so
    they don't pile into all 64 units). Home/dome/weather terms are not in yet.
  * Observation, once per team-game per side: mean (drive points - curve) over that offense's eligible drives against that defense,
    with noise variance sigma2 / n_drives. Updated once per game, not per drive (drives within a game share conditions).
  * Weekly drift: each unit's variance grows by q * tau2[side] per week (true strength moves during the season).
  * Offseason: ratings revert toward 0 by rho, and variance goes to rho^2 P + (1 - rho^2) tau2, so the long-run spread stays tau.
  * After every week O and D are re-centred to league mean 0 with the means moved into L. Predictions are unchanged by this; the
    covariance is not adjusted (approximation).
Settings
  * sigma2 = variance of per-drive residuals; tau2 per side = between-team variance of season means net of sampling noise. Both
    are measured from the eligible drives.
  * q and rho chosen by one-step-ahead Gaussian log-likelihood of each team-game observation over 2019-2025 (2018 is warm-up). This
    estimates the filter's settings, it is not an adoption test.
Known simplifications: the curve is the full-sample baseline (not walk-forward); 2018 starts every unit at 0 with variance tau2;
no roster/injury information yet (uniform reversion); preseason and playoff games are not used.

Run: PYTHONPATH=. python research/r_drive_kalman.py -> research/output/r_drive_kalman_ratings.csv
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
import r_drive_ep_baseline as base  # noqa: E402

Q_GRID = [0.0, 0.005, 0.01, 0.02, 0.04]   # weekly drift as a fraction of tau2
RHO_GRID = [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
L_VAR0, L_DRIFT = 0.05, 0.0005            # league level: prior variance, weekly drift


def observations() -> tuple[pd.DataFrame, list[str], float, dict[str, float]]:
    """Team-game-side observations (mean drive residual, drive count) in time order, plus sigma2 and tau2 per side."""
    d = base.drives()
    curve = pd.read_csv(os.path.join(base.OUT, "r_drive_ep_baseline.csv"), index_col=0)["epd"]
    d["r"] = d["pts"] - curve.reindex(d["start"].astype(int)).to_numpy()
    d["week"] = d["game_id"].str.split("_").str[1].astype(int)
    sigma2 = float(d["r"].var())
    tau2 = {}
    for side, key in [("off", "team"), ("def", "opp")]:
        g = d.groupby(["season", key])["r"].agg(["mean", "size"])
        tau2[side] = float(g["mean"].var() - (sigma2 / g["size"]).mean())
    obs = d.groupby(["season", "week", "game_id", "team", "opp"], sort=True)["r"].agg(["mean", "size"]).reset_index()
    teams = sorted(d["team"].unique())
    return obs, teams, sigma2, tau2


def run_filter(obs: pd.DataFrame, teams: list[str], sigma2: float, tau2: dict[str, float], q: float, rho: float,
               record: bool = False) -> tuple[float, pd.DataFrame | None]:
    """Run the filter through every observation. Returns the 2019+ one-step-ahead log-likelihood and, if record, the ratings
    after every week (mean and sd per unit)."""
    nt = len(teams)
    ti = {t: i for i, t in enumerate(teams)}
    n = 2 * nt + 1                                   # O[0..nt), D[nt..2nt), L
    prior_var = np.r_[np.full(nt, tau2["off"]), np.full(nt, tau2["def"]), L_VAR0]
    drift = np.r_[np.full(nt, q * tau2["off"]), np.full(nt, q * tau2["def"]), L_DRIFT]
    x, P = np.zeros(n), np.diag(prior_var)
    ll, rows = 0.0, []
    prev_season = None
    for (season, week), wk in obs.groupby(["season", "week"], sort=True):
        if prev_season is not None and season != prev_season:
            # Offseason: revert O and D toward 0; keep L.
            R = np.r_[np.full(2 * nt, rho), 1.0]
            x = R * x
            P = (R[:, None] * P * R[None, :])
            P[np.arange(2 * nt), np.arange(2 * nt)] += (1 - rho ** 2) * prior_var[: 2 * nt]
        prev_season = season
        for _, o in wk.iterrows():
            h = np.zeros(n)
            h[ti[o["team"]]] = 1.0
            h[nt + ti[o["opp"]]] = 1.0
            h[-1] = 1.0
            Ph = P @ h
            s = h @ Ph + sigma2 / o["size"]
            resid = o["mean"] - h @ x
            if season >= 2019:
                ll += -0.5 * (np.log(2 * np.pi * s) + resid ** 2 / s)
            k = Ph / s
            x = x + k * resid
            P = P - np.outer(k, Ph)
        # Re-centre O and D to mean 0, moving the means into L (predictions unchanged).
        mo, md = x[:nt].mean(), x[nt:2 * nt].mean()
        x[:nt] -= mo
        x[nt:2 * nt] -= md
        x[-1] += mo + md
        if record:
            sd = np.sqrt(np.diag(P))
            for t, i in ti.items():
                rows.append({"season": season, "week": week, "team": t, "off": x[i], "off_sd": sd[i], "def": x[nt + i],
                             "def_sd": sd[nt + i], "league": x[-1]})
        P = P + np.diag(drift)
    return ll, (pd.DataFrame(rows) if record else None)


def main() -> None:
    obs, teams, sigma2, tau2 = observations()
    print(f"observations: {len(obs)} team-game-sides; sigma2 {sigma2:.3f} (drive sd {np.sqrt(sigma2):.2f}); "
          f"tau offense {np.sqrt(tau2['off']):.3f}, defense {np.sqrt(tau2['def']):.3f}")

    # Settings: one-step-ahead log-likelihood over 2019-2025.
    grid = pd.DataFrame([(q, r, run_filter(obs, teams, sigma2, tau2, q, r)[0]) for q in Q_GRID for r in RHO_GRID],
                        columns=["q", "rho", "loglik"])
    print("\nlog-likelihood by weekly drift q (rows) and offseason carry-over rho (cols):")
    print(grid.pivot(index="q", columns="rho", values="loglik").round(1).to_string())
    best = grid.loc[grid["loglik"].idxmax()]
    q, rho = float(best["q"]), float(best["rho"])
    print(f"chosen: q {q} (weekly drift sd offense {np.sqrt(q * tau2['off']):.3f}, defense {np.sqrt(q * tau2['def']):.3f}), rho {rho}")

    _, r = run_filter(obs, teams, sigma2, tau2, q, rho, record=True)
    os.makedirs(base.OUT, exist_ok=True)
    r.round(4).to_csv(os.path.join(base.OUT, "r_drive_kalman_ratings.csv"), index=False)

    # Sanity checks.
    end = r.sort_values(["season", "week"]).groupby(["season", "team"]).last().reset_index()
    print("\nend-of-season spread (sd across teams) and typical uncertainty:")
    print(end.groupby("season").agg(off_sd_teams=("off", "std"), def_sd_teams=("def", "std"), off_unc=("off_sd", "mean"),
                                    def_unc=("def_sd", "mean"), league=("league", "first")).round(3).to_string())
    r = r.sort_values(["team", "season", "week"])
    chg = r.groupby(["team", "season"])[["off", "def"]].diff().abs()
    print(f"\nmean weekly move: offense {chg['off'].mean():.3f}, defense {chg['def'].mean():.3f} points per drive")
    print(f"corr(offense, defense) across team-seasons at season end: {end['off'].corr(end['def']):+.2f} "
          "(near 0 expected; strongly negative would mean the split is drifting)")
    d = base.drives()
    curve = pd.read_csv(os.path.join(base.OUT, "r_drive_ep_baseline.csv"), index_col=0)["epd"]
    d["r"] = d["pts"] - curve.reindex(d["start"].astype(int)).to_numpy()
    raw_o = d.groupby(["season", "team"])["r"].mean().rename("raw_off")
    raw_d = d.groupby(["season", "opp"])["r"].mean().rename("raw_def")
    e = end.join(raw_o, on=["season", "team"]).join(raw_d, on=["season", "team"])
    print(f"corr with plain season deltas: offense {e['off'].corr(e['raw_off']):.2f}, defense {e['def'].corr(e['raw_def']):.2f}")
    last = end[end["season"] == end["season"].max()].copy()
    last["net"] = last["off"] - last["def"]
    cols = ["team", "off", "off_sd", "def", "def_sd", "net"]
    print(f"\n{int(last['season'].iloc[0])} end of season, by net (offense minus defense), points per drive above the curve:")
    print(last.sort_values("net", ascending=False)[cols].round(2).to_string(index=False))


if __name__ == "__main__":
    main()
