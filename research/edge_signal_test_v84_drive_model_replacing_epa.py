"""v84: a research model built on drive metrics instead of EPA (model R, drive version). Research only: production and the EPA stats are untouched.

Owner direction (2026-11-05): use expected points per drive (EPD, offense and defense, garbage-time drives discarded, 3-minute drives separate) and
drives per game to form a model, replacing EPA for now.

A team's points = (drives it gets) x (points per drive), so there are two parts:
  pace   how many drives the team will run: own and opposing drives-per-game ratings (every drive counted, nothing excluded)
  ppd    points per drive = own offense EPD + opponent defense EPD allowed (+ 3-minute EPD where noted) + the non-EPA inputs of R0
         (turnover stats, pre-snap penalty yards, Elo difference, home/away) as noted per variant; fit by weighted ridge (weight = the team's drives)
Predicted points = predicted drives x predicted points per drive; margin = home minus away; P(home win) = Phi(margin / sigma), sigma from training residuals.
Ratings are R's production-style pre-game EWMAs (alpha 0.08, bias-corrected, 8-game prior); walk-forward by season from 2011; ridge lambda 300 for ppd
and 30 for pace on standardized features.

Variants (fixed before running), each judged against B = v77's one-stage points model on the EPA stat set (R0 stats, lambda 300):
  D1  one-stage, EPD swapped in for the four rush/pass EPA stats (v83's E3, re-run here for a like-for-like comparison)
  D2  two-stage: pace x ppd with the R0 non-EPA inputs kept                        (the full drive model)
  D3  two-stage, pure: ppd from EPD offense/defense + Elo + home/away only; pace as in D2
  D4  D2 plus the 3-minute EPD (offense and defense roles)
Pre-registered rule (v57+) vs B: AUC and log loss of the win probability both better in BOTH halves (<=2018 / >2018), paired-bootstrap P(dLL <= 0) <= 0.01,
better log loss in >= 60% of seasons; four looks. Also reported: points MAE, drives MAE and the implied margin's correlation with the actual margin.

Run: PYTHONPATH=. python research/edge_signal_test_v84_drive_model_replacing_epa.py
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import norm

sys.path.insert(0, os.path.dirname(__file__))
import edge_signal_test_v53_walkforward_extra_terms as v53  # noqa: E402
import edge_signal_test_v75_research_model_no_points_sweep as v75  # noqa: E402
import edge_signal_test_v77_team_points_target as v77  # noqa: E402
import edge_signal_test_v78_points_model_new_families as v78  # noqa: E402
import edge_signal_test_v83_expected_points_per_drive as v83  # noqa: E402
import r_drive_features as rd  # noqa: E402
from nflhub.sources.edge_teams import UnknownTeamError, normalize_team  # noqa: E402

LAM_PPD, LAM_PACE = 300.0, 30.0
TEST_START = 2011
SWAP_OUT = v83.SWAP_OUT


def _norm(code):
    try:
        return normalize_team(code)
    except UnknownTeamError:
        return None


def drive_counts() -> pd.DataFrame:
    parts = []
    for s in rd.SEASONS:
        print(f"  all drives {s}...", file=sys.stderr)
        a = rd.all_drives(s)
        a = a.assign(team=a["team"].map(_norm)).dropna(subset=["team"])
        parts.append(a.groupby(["game_id", "team"]).size().rename("drives").reset_index())
    return pd.concat(parts, ignore_index=True)


def wridge(X: np.ndarray, y: np.ndarray, w: np.ndarray, lam: float) -> np.ndarray:
    A = np.c_[np.ones(len(X)), X]
    P = np.eye(A.shape[1]) * lam
    P[0, 0] = 0.0
    sw = w[:, None]
    return np.linalg.solve(A.T @ (A * sw) + P, A.T @ (y * w))


def standardize(Xtr, Xte):
    mu, sd = Xtr.mean(0), Xtr.std(0)
    sd[sd == 0] = 1.0
    return (Xtr - mu) / sd, (Xte - mu) / sd


def walk_two_stage(m: pd.DataFrame, Xp: pd.DataFrame, Xd: pd.DataFrame):
    """Returns (win frame like v77.walk_points, drives MAE, points MAE)."""
    out, pts_err, drv_err = [], [], []
    for s in sorted(m.season.unique()):
        if s < TEST_START:
            continue
        tri, tei = (m.season < s).to_numpy(), (m.season == s).to_numpy()
        pts, drv = m["pts"].to_numpy(float), m["drives"].to_numpy(float)
        ppd = pts / drv
        Ztr, Zte = standardize(Xp.loc[tri].to_numpy(float), Xp.loc[tei].to_numpy(float))
        wp = wridge(Ztr, ppd[tri], drv[tri], LAM_PPD)
        Ptr, Pte = standardize(Xd.loc[tri].to_numpy(float), Xd.loc[tei].to_numpy(float))
        wd = wridge(Ptr, drv[tri], np.ones(tri.sum()), LAM_PACE)
        pred = lambda W, Z: np.c_[np.ones(len(Z)), Z] @ W  # noqa: E731
        ppd_tr, ppd_te = pred(wp, Ztr), pred(wp, Zte)
        d_tr, d_te = pred(wd, Ptr), pred(wd, Pte)
        pts_tr, pts_te = d_tr * ppd_tr, d_te * ppd_te
        key_tr = m.loc[tri, ["game_id", "is_home"]].assign(pred=pts_tr, pts=pts[tri])
        h, a = key_tr[key_tr.is_home == 1].set_index("game_id"), key_tr[key_tr.is_home == 0].set_index("game_id")
        j = h.join(a, lsuffix="_h", rsuffix="_a", how="inner")
        sig = float(((j.pts_h - j.pts_a) - (j.pred_h - j.pred_a)).std())
        te = m.loc[tei, ["game_id", "is_home"]].assign(pred=pts_te, pts=pts[tei])
        h, a = te[te.is_home == 1].set_index("game_id"), te[te.is_home == 0].set_index("game_id")
        j = h.join(a, lsuffix="_h", rsuffix="_a", how="inner")
        margin = j.pred_h - j.pred_a
        out.append(pd.DataFrame({"game_id": j.index, "season": s, "p": np.clip(norm.cdf(margin / sig).astype(float), 1e-4, 1 - 1e-4),
                                 "y": (j.pts_h > j.pts_a).astype(int).to_numpy(), "margin_pred": margin.to_numpy(),
                                 "margin": (j.pts_h - j.pts_a).to_numpy()}))
        pts_err.append(np.abs(pts[tei] - pts_te))
        drv_err.append(np.abs(drv[tei] - d_te))
    return pd.concat(out, ignore_index=True), float(np.concatenate(drv_err).mean()), float(np.concatenate(pts_err).mean())


def main() -> None:
    pd.set_option("display.width", 250)
    v53.L2 = v77.L2_WIN
    d = v75.build_diffs()
    d = d[d.margin != 0].reset_index(drop=True)
    base_win, _ = v53.walk_forward(d, v75.R0)
    elo_diff = d.set_index("game_id")["elo_b"]

    tg = v83.build_tg()
    tg = tg.merge(drive_counts(), on=["game_id", "team"], how="left")
    smooth = sorted(set(v77.OWN_OFF + v77.OPP_DEF + v77.DIFFS + v83.OFF + v83.DEF))
    m = v78.team_rows(tg, smooth, ["drives"])        # `drives` raw (this game's count, the pace target) ; `drives` smoothed would clash, so the rating is added below
    # pace rating = pre-game EWMA of the team's own drives per game (own and the opponent's enter as separate features)
    pre_pace = v75.pregame_prod(tg, ["drives"]).rename(columns={"drives": "pace"})
    tg2 = pd.concat([tg[["game_id", "team", "is_home"]], pre_pace], axis=1)
    mp = m.merge(tg2[["game_id", "team", "pace"]], on=["game_id", "team"], how="left")
    opp_pace = tg2.rename(columns={"team": "team_o", "pace": "pace_o"})[["game_id", "team_o", "pace_o"]]
    # the opponent row's team is already in m as team_o? (v78.team_rows keeps only `team` for the own side), so map via game_id + is_home
    side = tg2.assign(is_home=1 - tg2["is_home"])[["game_id", "is_home", "pace"]].rename(columns={"pace": "pace_o"})
    mp = mp.merge(side, on=["game_id", "is_home"], how="left")
    m = mp[mp.game_id.isin(elo_diff.index)].reset_index(drop=True)
    drv_cols = m["drives"].notna()
    m = m[drv_cols].reset_index(drop=True)

    def one_stage_frame():
        X, _ = v77.features(m, [], elo_diff)
        return X

    def build_X(variant: str):
        X = one_stage_frame()
        keep_other = variant in ("D1", "D2", "D4")
        X = X.drop(columns=SWAP_OUT)
        X["own_epd_off_c"], X["opp_epd_def_c"] = m["epd_off_c"], m["epd_def_c_o"]
        if variant == "D4":
            X["own_epd3_off_c"], X["opp_epd3_def_c"] = m["epd3_off_c"], m["epd3_def_c_o"]
            for c in ("own_epd3_off_c", "opp_epd3_def_c"):
                X[c] = X[c].fillna(0.0)
        if variant == "D3":
            X = X[["own_epd_off_c", "opp_epd_def_c", "elo_diff", "hfa"]]
        elif not keep_other:
            pass
        return X

    Xd = pd.DataFrame({"own_pace": m["pace"], "opp_pace": m["pace_o"], "hfa": np.where(m["is_home"] == 1, 1.0, -1.0)})
    rng = np.random.default_rng(84)

    # baseline B on the same games
    XB, _ = v77.features(m, [], elo_diff)
    okB = XB.notna().all(axis=1)
    resB, rpB = v77.walk_points(m[okB].reset_index(drop=True), XB[okB].reset_index(drop=True), list(XB.columns), v77.LAM if hasattr(v77, "LAM") else 300.0)
    resB = resB[resB.game_id.isin(base_win.game_id)]
    b = base_win[base_win.game_id.isin(resB.game_id)].reset_index(drop=True)
    r0 = resB.set_index("game_id").loc[b.game_id].reset_index()
    s0 = v53.summarize(r0)
    print(f"B (one-stage points model, EPA stats): AUC={s0['auc']:.4f} LL={s0['ll']:.4f} acc={s0['acc']:.4f} MAE={(rpB.pts - rpB.pred).abs().mean():.3f} ({len(r0)} games)\n")

    rows = []
    for name, v in (("D1 one-stage, EPD swapped in", "D1"), ("D2 two-stage pace x ppd", "D2"), ("D3 two-stage pure (EPD+Elo+home)", "D3"),
                    ("D4 D2 + 3-minute EPD", "D4")):
        X = build_X(v)
        if v == "D1":
            ok = X.notna().all(axis=1)
            res, rp = v77.walk_points(m[ok].reset_index(drop=True), X[ok].reset_index(drop=True), list(X.columns), 300.0)
            drv_mae, pts_mae = float("nan"), float((rp.pts - rp.pred).abs().mean())
        else:
            ok = X.notna().all(axis=1) & Xd.notna().all(axis=1)
            res, drv_mae, pts_mae = walk_two_stage(m[ok].reset_index(drop=True), X[ok].reset_index(drop=True), Xd[ok].reset_index(drop=True))
        res = res[res.game_id.isin(base_win.game_id)]
        bb = r0[r0.game_id.isin(res.game_id)].reset_index(drop=True)
        res = res.set_index("game_id").loc[bb.game_id].reset_index()
        c = v53.compare("x", bb, res, rng)
        sb = bb.groupby("season").apply(lambda g: v53.summarize(g)["ll"], include_groups=False)
        sa = res.groupby("season").apply(lambda g: v53.summarize(g)["ll"], include_groups=False)
        c["seasons"] = float(np.mean(sa < sb))
        rep = all(c[f"dAUC_{h}"] > 0 and c[f"dLL_{h}"] > 0 for h in ("select", "confirm"))
        s = v53.summarize(res)
        rows.append({"variant": name, "AUC": s["auc"], "LL": s["ll"], "acc": s["acc"], "dAUC": c["dAUC_all"], "dLL": c["dLL_all"],
                     "dAUC_sel": c["dAUC_select"], "dAUC_con": c["dAUC_confirm"], "dLL_sel": c["dLL_select"], "dLL_con": c["dLL_confirm"],
                     "p": c["p_ll_le0"], "seasons": c["seasons"], "ptsMAE": pts_mae, "drvMAE": drv_mae,
                     "margin_r": float(np.corrcoef(res.margin_pred, res.margin)[0, 1]),
                     "verdict": "ADOPT" if rep and c["p_ll_le0"] <= 0.01 and c["seasons"] >= 0.6 else "DO NOT ADOPT"})
    print(pd.DataFrame(rows).set_index("variant").to_string(float_format=lambda v: f"{v:+.4f}" if isinstance(v, float) else v))


if __name__ == "__main__":
    main()
