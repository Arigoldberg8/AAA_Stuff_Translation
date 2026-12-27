"""Step 4a: context adjustment for results (park factors and friends).

A stat line mixes what the pitcher did with where and against whom he did it.
For every level and rate this script estimates the parts he doesn't control:

    rate ~ season x month x strike-zone system
         + platoon mix, relative to what is normal for the pitcher's throwing hand
         + home/road
         + batter-season + pitcher-season
         + park, one effect per venue across seasons

Rates: K, BB (per PA), HR and xwOBA per ball in play, xwOBA per PA, whiffs per
swing, CSW per pitch, zone rate and edge rate per pitch (analysis plan, s. 4).

Solved exactly, in two stages; pitchers and batters are absorbed season by
season, which leaves a small system in the remaining effects.
  1. Parks, with pitcher and batter FIXED effects, so parks are compared only
     through the same pitchers and batters elsewhere. (With random effects a good
     home staff leaks into its park factor.)
  2. Everything else given the parks, with batters and pitchers shrunk as random
     effects.
  * Batter and pitcher variances = covariance between the odd- and even-game
    halves of the same player-season, after removing everything else.
  * Park variance = maximum likelihood from the raw park effects and their
    standard errors; park effects are shrunk with it.

Time rule: the adjustment for season t uses seasons through t only.
Exclusions: study pitchers are left out of the MLB fits; both levels drop
neutral-site games, position players and (Triple-A) rehab outings.

Also classifies every Triple-A game as full ABS or human umpire from its calls.

Outputs (data/processed/results/):
  pa_<level>_<season>.parquet   one row per plate appearance, with rate parts
  abs_games.csv                 zone system of every Triple-A game
  context_parks.csv             park effects by level, cutoff season and rate
  context_batters.parquet       batter effects, by season and rate
  context_fixed.csv             month/zone-system, platoon, home effects
  context_variance.csv          variance components and shrinkage constants k
  park_single_season.csv        unshrunk park effects from each season alone (stability check)

Usage (from the repo root):
    python -m src.features.results_context
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize_scalar

from ..data.common import INTERIM, PROCESSED, load_config
from ..models.stuff_model import BUNTS, FOUL, WHIFF
from .clean import K_EVENTS, NON_PA_EVENTS

OUT = PROCESSED / "results"
SEASONS = {"aaa": range(2023, 2027), "mlb": range(2020, 2027)}
# rate -> (numerator, denominator)
METRICS = {
    "k": ("k_n", "pa"), "bb": ("bb_n", "pa"),
    "hr_bip": ("hr_n", "bip"), "xwobacon": ("xwcon_n", "xwcon_d"), "xwoba": ("xw_n", "xw_d"),
    "whiff": ("whiff_n", "swings"), "csw": ("csw_n", "pitches"),
    "zone": ("zone_n", "located"), "edge": ("edge_n", "located"),
}
PARTS = sorted({c for pair in METRICS.values() for c in pair})
FULL_ABS_SEASONS = {2023, 2024}  # league policy: challenges only from late June 2024 on
BALL_R = 1.45 / 12
PLATE_HALF = 8.5 / 12


def study_pitchers() -> set:
    s = pd.read_parquet(PROCESSED / "study_sample.parquet", columns=["pitcher", "split"])
    return set(s.loc[s["split"].isin(["lock", "forward"]), "pitcher"])


# ------------------------------------------------------------------ strike-zone system
def team_league() -> pd.Series:
    """Home team -> IL or PCL (the 2021 East/West names are folded in)."""
    t = pd.read_parquet(INTERIM / "statsapi_teams.parquet")
    t = t[(t["level"] == "aaa") & t["season"].ge(2021)].drop_duplicates("team_id", keep="last")
    pcl = t["league"].fillna("").str.contains("Pacific|West")
    return pd.Series(np.where(pcl, "PCL", "IL"), index=t["team_id"])


def classify_abs(d: pd.DataFrame, edge_ft: float) -> pd.DataFrame:
    """Which Triple-A games used full ABS, read from the calls themselves.

    Takes near the side edges (and well inside top/bottom) match the rulebook
    zone almost perfectly under full ABS and about 4 times in 5 with an umpire.
    The system was set by league and day, so games are judged together:
      * league-day match rate of 96%+ (60+ takes) -> full ABS
      * otherwise, league-week block (Mon-Thu or Fri-Sun) at 90%+ and the day
        itself at 88%+ -> full ABS (April 2023 PCL, when the zone's edges differed)
    """
    t = d[d["description"].isin(["called_strike", "ball"])].dropna(subset=["plate_x", "plate_z", "sz_top", "sz_bot"])
    dx = PLATE_HALF + BALL_R - t["plate_x"].abs()
    dz = np.minimum(t["plate_z"] - (t["sz_bot"] - BALL_R), t["sz_top"] + BALL_R - t["plate_z"])
    m = (dz > 0.4) & (dx.abs() < edge_ft)
    e = t.loc[m, ["game_pk"]].assign(ok=((dx[m] > 0) == t.loc[m, "description"].eq("called_strike")))
    g = d[["game_pk", "game_date", "home_team_id"]].drop_duplicates("game_pk")
    g = g.merge(e.groupby("game_pk")["ok"].agg(takes="size", match="sum").reset_index(), on="game_pk", how="left")
    g[["takes", "match"]] = g[["takes", "match"]].fillna(0)
    g["league"] = g["home_team_id"].map(team_league()).fillna("IL")
    date = pd.to_datetime(g["game_date"])
    g["block"] = date.dt.strftime("%G-%V") + np.where(date.dt.dayofweek <= 3, "_midweek", "_weekend")

    def rate(keys):
        s = g.groupby(keys)[["takes", "match"]].transform("sum")
        return s["match"] / s["takes"], s["takes"]

    day, n_day = rate(["league", "game_date"])
    blk, n_blk = rate(["league", "block"])
    g["day_match"], g["block_match"] = day, blk
    policy = date.dt.year.isin(FULL_ABS_SEASONS)
    g["full_abs"] = policy & (((day >= 0.96) & (n_day >= 60)) | ((blk >= 0.90) & (n_blk >= 60) & (day >= 0.88)))
    return g.drop(columns="home_team_id")


# ------------------------------------------------------------------ plate-appearance table
def build_pa(level: str, season: int, cfg: dict) -> tuple[pd.DataFrame, pd.DataFrame | None]:
    cols = ["game_pk", "game_date", "at_bat_number", "pitcher", "batter", "stand", "p_throws", "inning_topbot",
            "venue_id", "venue", "home_team_id", "events", "description", "plate_x", "plate_z", "sz_top", "sz_bot",
            "estimated_woba_using_speedangle", "woba_value", "woba_denom",
            "neutral_site", "position_player", "rehab", "game_started"]
    d = pd.read_parquet(PROCESSED / f"pitches_{level}_{season}.parquet", columns=cols)
    d = d[~d["neutral_site"]]
    abs_games = classify_abs(d, cfg["abs_edge_ft"]) if level == "aaa" else None
    d = d[~d["position_player"] & ~d["rehab"].astype(bool)].copy()

    ev, desc = d["events"].fillna("").astype(str), d["description"].astype(str)
    d["pa"] = ev.ne("") & ~ev.isin(NON_PA_EVENTS)
    d["k_n"], d["bb_n"] = ev.isin(K_EVENTS), ev.eq("walk")
    bip = desc.eq("hit_into_play")
    est = d["estimated_woba_using_speedangle"]
    d["bip"], d["hr_n"] = bip, ev.eq("home_run") & bip
    has = bip & est.notna()
    d["xwcon_d"], d["xwcon_n"] = has, est.where(has, 0.0)
    # xwOBA per PA: contact at its expected value, everything else at its actual value
    other = d["woba_denom"].eq(1) & ~bip
    d["xw_d"] = has | other
    d["xw_n"] = est.where(has, d["woba_value"].where(other, 0.0)).fillna(0.0)
    d["swings"] = (desc.isin(WHIFF | FOUL) | bip) & ~desc.isin(BUNTS)
    d["whiff_n"] = desc.isin(WHIFF)
    d["pitches"] = True
    d["csw_n"] = desc.isin(WHIFF) | desc.eq("called_strike")
    x = d["plate_x"].abs() * 12 / cfg["plate_half_width_in"]
    half = (d["sz_top"] - d["sz_bot"]) / 2
    z = (d["plate_z"] - (d["sz_top"] + d["sz_bot"]) / 2).abs() / half
    dist = pd.concat([x, z], axis=1).max(axis=1, skipna=False)
    d["located"] = dist.notna()
    d["zone_n"] = dist.le(1)
    d["edge_n"] = dist.gt(cfg["edge_inner"]) & dist.le(cfg["edge_outer"])

    d[PARTS] = d[PARTS].astype("float64")
    keys = ["game_pk", "at_bat_number", "pitcher"]
    first = ["game_date", "batter", "stand", "p_throws", "inning_topbot", "venue_id", "venue", "game_started"]
    pa = d.groupby(keys, sort=False).agg({**{c: "first" for c in first}, **{c: "sum" for c in PARTS}}).reset_index()
    date = pd.to_datetime(pa["game_date"])
    pa["season"], pa["level"] = season, level
    pa["month"] = date.dt.month.clip(4, 9)
    # platoon mix relative to the norm for the pitcher's hand: a left-hander always faces
    # fewer same-hand batters, which is part of who he is, not context
    same = (pa["stand"].astype(str) == pa["p_throws"].astype(str)).astype(float)
    pa["same_hand"] = same - same.groupby(pa["p_throws"].astype(str)).transform("mean")
    pa["home"] = pa["inning_topbot"].eq("Top").astype(float)  # home team pitches in the top half
    pa["full_abs"] = False
    if abs_games is not None:
        abs_games.insert(0, "season", season)
        pa["full_abs"] = pa["game_pk"].map(abs_games.set_index("game_pk")["full_abs"]).fillna(False).astype(bool)
    pa["cell"] = pa["month"].astype(str) + np.where(pa["full_abs"], "_abs", "")
    for who in ["pitcher", "batter"]:
        g = pa[[who, "game_date", "game_pk"]].drop_duplicates().sort_values([who, "game_date", "game_pk"])
        g[f"{who}_even"] = g.groupby(who).cumcount() % 2 == 1
        pa = pa.merge(g[[who, "game_pk", f"{who}_even"]], on=[who, "game_pk"])
    for c in PARTS:
        pa[c] = pa[c].astype("float32")
    return pa.drop(columns=["inning_topbot"]), abs_games


# ------------------------------------------------------------------ mixed model
class Season:
    """One season's design, with pitchers and batters coded for absorption."""

    def __init__(self, pa: pd.DataFrame, venues: list):
        self.pa = pa
        self.season = int(pa["season"].iloc[0])
        self.pit, self.pits = pd.factorize(pa["pitcher"])
        self.bat, self.bats = pd.factorize(pa["batter"])
        self.cell, self.cells = pd.factorize(pa["cell"], sort=True)
        self.park = pd.Categorical(pa["venue_id"], categories=venues).codes.astype(int)
        n = len(pa)
        nc, nv = len(self.cells), len(venues)
        r = np.arange(n)
        self.P = sp.csr_matrix((np.ones(n), (r, self.pit)), shape=(n, len(self.pits)))
        self.B = sp.csr_matrix((np.ones(n), (r, self.bat)), shape=(n, len(self.bats)))
        C = sp.csr_matrix((np.ones(n), (r, self.cell)), shape=(n, nc))
        V = sp.csr_matrix((np.ones(n), (r, self.park)), shape=(n, nv))
        hh = sp.csr_matrix(np.column_stack([pa["same_hand"], pa["home"]]))
        self.Z = sp.hstack([C, hh, V]).tocsr()  # cells | same_hand, home | parks
        self.nc = nc

    def wy(self, metric):
        num, den = METRICS[metric]
        w = self.pa[den].to_numpy(float)
        return w, np.divide(self.pa[num].to_numpy(float), w, out=np.zeros_like(w), where=w > 0)

    def absorb(self, metric, lam_p, lam_b):
        """Eliminate pitchers (diagonal block), then batters. Returns the season's
        contribution to the [cells, hand, home, parks] system and what is needed
        to solve back for the player effects."""
        w, y = self.wy(metric)
        W = sp.diags(w)
        PW, BW = self.P.T @ W, self.B.T @ W
        dp = np.asarray(PW.sum(1)).ravel() + lam_p
        Npb = (PW @ self.B).toarray()
        Npz, Nbz = (PW @ self.Z).toarray(), (BW @ self.Z).toarray()
        rp, rb = PW @ y, BW @ y
        Nzz, rz = (self.Z.T @ W @ self.Z).toarray(), self.Z.T @ (w * y)
        A = Npb / dp[:, None]
        S = np.diag(np.asarray(BW.sum(1)).ravel() + lam_b) - Npb.T @ A
        Sz, Sr = Nbz - A.T @ Npz, rb - A.T @ rp
        cf = cho_factor(S)
        SiSz, SiSr = cho_solve(cf, Sz), cho_solve(cf, Sr)
        M = Nzz - Npz.T @ (Npz / dp[:, None]) - Sz.T @ SiSz
        q = rz - Npz.T @ (rp / dp) - Sz.T @ SiSr

        def back(zeta):
            b = SiSr - SiSz @ zeta
            p = (rp - Npb @ b - Npz @ zeta) / dp
            return p, b

        return M, q, back


FIXED = 1e-3  # near-zero penalty: players are effectively fixed effects in stage 1


def fit(seasons: list[Season], metric: str, var: dict, n_venues: int):
    """Two-stage solution over the given seasons. `var` maps season ->
    (var_e, var_p, var_b). Player effects are returned for the last season."""
    parts = [s.absorb(metric, FIXED, FIXED) for s in seasons]
    nc = [s.nc for s in seasons]
    off = np.concatenate([[0], np.cumsum(nc)]).astype(int)
    nf = off[-1] + 2
    N = nf + n_venues
    M, q = np.zeros((N, N)), np.zeros(N)
    for i, (Mi, qi, _) in enumerate(parts):
        ix = np.concatenate([np.arange(off[i], off[i + 1]), np.arange(off[-1], N)])
        M[np.ix_(ix, ix)] += Mi
        q[ix] += qi
    F, V = slice(0, nf), slice(nf, N)
    FiV, Fiq = np.linalg.solve(M[F, F], M[F, V]), np.linalg.solve(M[F, F], q[F])
    J = M[V, V] - M[V, F] @ FiV      # information about parks after everything else
    J = (J + J.T) / 2
    qv = q[V] - M[V, F] @ Fiq
    ve = np.average([var[s.season][0] for s in seasons], weights=[len(s.pa) for s in seasons])
    seen = np.diag(M[V, V]) > 1e-6
    lam, U = np.linalg.eigh(J[np.ix_(seen, seen)])
    keep = lam > lam.max() * 1e-8
    lam, U = lam[keep], U[:, keep]
    uq = U.T @ qv[seen]

    def nll(log_tau2):
        v = ve * lam + np.exp(log_tau2) * lam ** 2
        return 0.5 * np.sum(np.log(v) + uq ** 2 / v)

    raw = U @ (uq / lam)
    hi = np.log(max(raw.var(), 1e-12)) + 2
    tau2 = float(np.exp(minimize_scalar(nll, bounds=(hi - 18, hi), method="bounded").x))
    eff, rawf, se = np.zeros(n_venues), np.full(n_venues, np.nan), np.full(n_venues, np.nan)
    eff[seen] = U @ (uq / (lam + ve / tau2))
    rawf[seen] = raw
    se[seen] = np.sqrt(ve * np.einsum("ij,j,ij->i", U, 1 / lam, U))
    # stage 2: parks fixed at their estimates, players as random effects
    last = seasons[-1]
    v = var[last.season]
    M2, q2, back = last.absorb(metric, v[0] / v[1], v[0] / v[2])
    c = last.nc + 2
    zeta = np.concatenate([np.linalg.solve(M2[:c, :c], q2[:c] - M2[:c, c:] @ eff), eff])
    sols = {last.season: (zeta, *back(zeta))}
    return {"park": eff, "park_raw": rawf, "park_se": se, "tau2": tau2, "sols": sols}


def half_cov(codes, even, w, r):
    """Covariance between a player's odd- and even-game means."""
    n = codes.max() + 1
    W = [np.bincount(codes[m], w[m], n) for m in (~even, even)]
    S = [np.bincount(codes[m], (w * r)[m], n) for m in (~even, even)]
    ok = (W[0] > 0) & (W[1] > 0)
    a, b = S[0][ok] / W[0][ok], S[1][ok] / W[1][ok]
    h = W[0][ok] * W[1][ok] / (W[0][ok] + W[1][ok])
    a, b = a - np.average(a, weights=h), b - np.average(b, weights=h)
    return float(np.average(a * b, weights=h))


def variance_components(s: Season, metric: str, n_venues: int, passes: int) -> tuple:
    w, y = s.wy(metric)
    use = w > 0
    v0 = float(np.mean(w[use] * (y[use] - np.average(y[use], weights=w[use])) ** 2))
    var = (v0, v0 / 100, v0 / 100)
    pe, be = s.pa["pitcher_even"].to_numpy(bool), s.pa["batter_even"].to_numpy(bool)
    for _ in range(passes):
        zeta, p, b = fit([s], metric, {s.season: var}, n_venues)["sols"][s.season]
        zpart = s.Z @ zeta
        e = y - zpart - p[s.pit] - b[s.bat]
        wp, wb = np.bincount(s.pit, w), np.bincount(s.bat, w)
        edf = (wp / (wp + var[0] / var[1])).sum() + (wb / (wb + var[0] / var[2])).sum() + s.nc + 2
        ve = float((w * e ** 2).sum() / (use.sum() - edf))
        vp = half_cov(s.pit, pe, w, e + p[s.pit])
        vb = half_cov(s.bat, be, w, e + b[s.bat])
        var = (ve, max(vp, ve / 1e5), max(vb, ve / 1e5))
    return var


# ------------------------------------------------------------------ applying the adjustment
def load_context(level: str) -> dict:
    parks = pd.read_csv(OUT / "context_parks.csv")
    fixed = pd.read_csv(OUT / "context_fixed.csv")
    bats = pd.read_parquet(OUT / "context_batters.parquet")
    var = pd.read_csv(OUT / "context_variance.csv")
    return {"parks": parks[parks["level"] == level], "fixed": fixed[fixed["level"] == level],
            "bats": bats[bats["level"] == level], "var": var[var["level"] == level]}


def adjusted_parts(pa: pd.DataFrame, ctx: dict, metrics=tuple(METRICS)) -> pd.DataFrame:
    """For rows of one season: `<metric>_adj` = denominator x (rate - context - league),
    so sum(adj) / sum(denominator) is the adjusted rate relative to league average."""
    season = int(pa["season"].iloc[0])
    out = pa.copy()
    for m in metrics:
        num, den = METRICS[m]
        f = ctx["fixed"]
        f = f[(f["season"] == season) & (f["metric"] == m)].set_index("term")["effect"]
        pk = ctx["parks"]
        pk = pk[(pk["cutoff"] == season) & (pk["metric"] == m)].set_index("venue_id")["effect"]
        b = ctx["bats"]
        b = b[(b["season"] == season) & (b["metric"] == m)].set_index("batter")["effect"]
        c = (pa["cell"].map(f).to_numpy(float) + f["same_hand"] * pa["same_hand"].to_numpy()
             + f["home"] * pa["home"].to_numpy() + pa["venue_id"].map(pk).fillna(0).to_numpy()
             + pa["batter"].map(b).fillna(0).to_numpy() + f["league_shift"])
        out[f"{m}_adj"] = pa[num].to_numpy(float) - pa[den].to_numpy(float) * c
    return out


# ------------------------------------------------------------------ main
def main(argv=None):
    argparse.ArgumentParser(description=__doc__).parse_args(argv)
    cfg = load_config()["results_context"]
    OUT.mkdir(parents=True, exist_ok=True)
    exclude = study_pitchers()
    park_rows, bat_rows, fix_rows, var_rows, abs_all, solo = [], [], [], [], [], []
    for level, seasons in SEASONS.items():
        tables = {}
        for s in seasons:
            pa, ab = build_pa(level, s, cfg)
            pa.to_parquet(OUT / f"pa_{level}_{s}.parquet", index=False)
            if ab is not None:
                abs_all.append(ab)
            if level == "mlb":
                pa = pa[~pa["pitcher"].isin(exclude)].reset_index(drop=True)
            tables[s] = pa
            print(f"[{level} {s}] {len(pa):,} plate appearances in the fit", flush=True)
        names = pd.concat([t[["venue_id", "venue"]].drop_duplicates() for t in tables.values()]).drop_duplicates("venue_id", keep="last")
        venues = sorted(names["venue_id"])
        names = names.set_index("venue_id")["venue"]
        S = {s: Season(t, venues) for s, t in tables.items()}
        for m, (num, den) in METRICS.items():
            comp = {s: variance_components(S[s], m, len(venues), cfg["variance_passes"]) for s in seasons}
            for t in seasons:
                past = [s for s in seasons if s <= t]
                wt = [float(S[s].pa[den].sum()) for s in past]
                pooled = tuple(np.average([comp[s][i] for s in past], weights=wt) for i in range(3))
                f = fit([S[s] for s in past], m, {s: pooled for s in past}, len(venues))
                zeta, _, b = f["sols"][t]
                cur = S[t]
                w, y = cur.wy(m)
                shift = float(np.average(y - cur.Z @ zeta - b[cur.bat], weights=w))
                league = float(np.average(y, weights=w))
                n_by_park = sum(np.bincount(S[s].park, S[s].pa[den].to_numpy(float), len(venues)) for s in past)
                in_t = np.bincount(cur.park, minlength=len(venues)) > 0
                for i, v in enumerate(venues):
                    if n_by_park[i] > 0:
                        park_rows.append({"level": level, "cutoff": t, "metric": m, "venue_id": v, "venue": names[v],
                                          "in_season": bool(in_t[i]), "n": n_by_park[i], "raw": f["park_raw"][i],
                                          "se": f["park_se"][i], "effect": f["park"][i], "league": league})
                terms = list(cur.cells) + ["same_hand", "home"]
                fix_rows += [{"level": level, "season": t, "metric": m, "term": k, "effect": v}
                             for k, v in [*zip(terms, zeta[: len(terms)]), ("league_shift", shift), ("league", league)]]
                bat_rows.append(pd.DataFrame({"level": level, "season": t, "metric": m, "batter": cur.bats, "effect": b}))
                var_rows.append({"level": level, "season": t, "metric": m, "var_e": pooled[0], "var_pitcher": pooled[1],
                                 "var_batter": pooled[2], "var_park": f["tau2"], "k": pooled[0] / pooled[1],
                                 "sd_pitcher": np.sqrt(pooled[1]), "sd_park": np.sqrt(f["tau2"]), "league": league,
                                 "season_var_pitcher": comp[t][1]})
                one = f if len(past) == 1 else fit([cur], m, {t: pooled}, len(venues))
                solo.append(pd.DataFrame({"level": level, "season": t, "metric": m, "venue_id": venues,
                                          "raw": one["park_raw"], "se": one["park_se"]}).dropna())
            print(f"[{level}] {m}: k = {var_rows[-1]['k']:.0f}, park SD = {var_rows[-1]['sd_park']:.4f} "
                  f"(league {var_rows[-1]['league']:.3f})", flush=True)
    pd.concat(abs_all).to_csv(OUT / "abs_games.csv", index=False)
    pd.DataFrame(park_rows).to_csv(OUT / "context_parks.csv", index=False)
    pd.DataFrame(fix_rows).to_csv(OUT / "context_fixed.csv", index=False)
    pd.concat(bat_rows, ignore_index=True).to_parquet(OUT / "context_batters.parquet", index=False)
    pd.DataFrame(var_rows).to_csv(OUT / "context_variance.csv", index=False)
    pd.concat(solo, ignore_index=True).to_csv(OUT / "park_single_season.csv", index=False)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
