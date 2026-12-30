"""
qbpredict.py - predict a QB's passing yards and test whether the inputs actually help.

Self-contained (no other file needed). Uses free nflverse data cached in ./data.

What it does
  1. Builds, for every QB game since 2021, features that were KNOWN BEFORE kickoff:
       - QB form: his career-to-date average and his last-5 average
       - opponent: pass-defense rank, net yards allowed per game, "yards over
         expectation" (what they let QBs do vs those QBs' own averages), and the
         most they allowed to any single QB (your "who they let do it" idea)
       - game script: spread, total, home/away
  2. Walk-forward backtest: for every week, train only on earlier games, predict that
     week, move on. Compares models by average error (MAE) so you can see which
     inputs earn their place.
  3. Wind check: does wind change yards and attempts in past games (nflverse weather)?
  4. --player: predicts his next game and, with --threshold, gives the probability he exceeds it.

Usage
  python qbpredict.py                                   # backtest + wind check
  python qbpredict.py --player "Patrick Mahomes" --threshold 234.5 --gust 30
  python qbpredict.py --refresh                         # re-download stats

NOTE: this data has no outside benchmark (such as published projections), so the backtest
measures whether the model predicts yards better than simple baselines. It does not show
that the model beats other forecasters.
"""
import argparse
import math
import time
from pathlib import Path

import nflreadpy as nfl
import numpy as np
import pandas as pd

CACHE_DIR = Path(__file__).parent / "data"
FIRST_SEASON = 2021
MIN_ATT = 10          # a "QB game" needs at least 10 attempts
MIN_PRIOR = 4         # need 4 earlier games of history to make a prediction
SHRINK_K = 4          # opponent yards-over-expectation is shrunk like 4 average games
RIDGE = 10.0          # mild regularization (features are standardized)
TEST_FROM = 2023      # backtest predictions start in this season (2021-22 = warm-up)

FEATURE_SETS = {
    "C  QB form (career avg + last 5)":        ["prior_mean", "last5"],
    "D  + opponent rank":                      ["prior_mean", "last5", "opp_rank_pct"],
    "E  + yards allowed + yds-over-expected":  ["prior_mean", "last5", "opp_ypg_c", "opp_yoe"],
    "F  + 'most allowed to a QB' (worst game)":    ["prior_mean", "last5", "opp_max_c"],
    "G  E + game script (spread/total/home)":  ["prior_mean", "last5", "opp_ypg_c", "opp_yoe",
                                                "team_spread", "total_line", "is_home"],
    "H  G + opponent rank":                    ["prior_mean", "last5", "opp_ypg_c", "opp_yoe",
                                                "team_spread", "total_line", "is_home",
                                                "opp_rank_pct"],
}
FINAL_MODEL = "G  E + game script (spread/total/home)"
WIND_KNEE, WIND_CAP = 10.0, 30.0   # wind below 10 mph is treated as no effect
_SCRIPT = ["prior_mean", "last5", "team_spread", "total_line", "is_home"]
WEATHER_CACHE = CACHE_DIR / "weather_cache.csv"      # written by backfill_weather.py
OM_WIND_KNEES = (5, 8, 11)    # Open-Meteo wind reads ~2-3 mph below nflverse, so knees sit lower
OM_GUST_KNEES = (15, 20, 25)
GUST_KNEE = 20                                   # gusts below ~20 mph are treated as no effect
GUST_MODEL = f"G{GUST_KNEE} Open-Meteo gusts above {GUST_KNEE}"
OM_MODELS = {"S  no wind": _SCRIPT,
             "N  nflverse wind above 10": _SCRIPT + ["wind_hinge"]}
for _k in OM_WIND_KNEES:
    OM_MODELS[f"W{_k:<2d} Open-Meteo wind above {_k}"] = _SCRIPT + [f"omw_{_k}"]
for _k in OM_GUST_KNEES:
    OM_MODELS[f"G{_k} Open-Meteo gusts above {_k}"] = _SCRIPT + [f"omg_{_k}"]
WIND_SETS = {   # trained/tested only on games where weather is known
    "S  form + game script":           _SCRIPT,
    "X  form + game script + wind":    _SCRIPT + ["wind_hinge"],
}


# --------------------------------------------------------------------------- #
# Data
# --------------------------------------------------------------------------- #
def _cached(name, loader, refresh, expires):
    path = CACHE_DIR / f"{name}.parquet"
    ok = path.exists() and (expires is None or time.time() - path.stat().st_mtime < expires * 3600)
    if ok and not refresh:
        return pd.read_parquet(path)
    try:
        df = loader().to_pandas()
    except Exception as e:
        if path.exists():
            print(f"! download failed ({e}); using older cached {path.name}")
            return pd.read_parquet(path)
        raise
    CACHE_DIR.mkdir(exist_ok=True)
    df.to_parquet(path)
    return df


def load_all(last_season, refresh):
    stats, sched = [], []
    for yr in range(FIRST_SEASON, last_season + 1):
        exp = 6 if yr == last_season else None   # finished seasons never change
        stats.append(_cached(f"player_stats_{yr}", lambda yr=yr: nfl.load_player_stats([yr]), refresh, exp))
        sched.append(_cached(f"schedule_{yr}", lambda yr=yr: nfl.load_schedules([yr]), refresh, exp))
    stats = pd.concat(stats, ignore_index=True)
    sched = pd.concat(sched, ignore_index=True)
    return (stats[stats["season_type"] == "REG"].copy(),
            sched[sched["game_type"] == "REG"].copy())


def long_schedule(sched):
    cols = ["season", "week", "roof", "temp", "wind", "total_line", "home_team",
            "away_team", "spread_line", "gameday", "gametime", "home_score", "location"]
    s = sched[cols].copy()
    s["stadium"] = s["home_team"].where(s["location"] != "Neutral")   # neutral sites: no stadium
    home = s.assign(team=s["home_team"], opp=s["away_team"], is_home=1.0, team_spread=s["spread_line"])
    away = s.assign(team=s["away_team"], opp=s["home_team"], is_home=0.0, team_spread=-s["spread_line"])
    return pd.concat([home, away]).drop(columns=["home_team", "away_team", "spread_line", "location"])


# --------------------------------------------------------------------------- #
# Features (everything uses only information from BEFORE the game)
# --------------------------------------------------------------------------- #
def defense_pre_game(stats):
    """Net pass yds allowed per game + rank, as of the start of each (season, week)."""
    s = stats.assign(net=stats["passing_yards"] + stats["sack_yards_lost"].fillna(0))
    team = (s.groupby(["season", "week", "opponent_team"])["net"].sum()
            .rename("allowed").reset_index().rename(columns={"opponent_team": "defense"}))
    parts = []
    for yr, g in team.groupby("season"):
        grid = g.pivot(index="week", columns="defense", values="allowed")
        grid = grid.reindex(range(1, int(grid.index.max()) + 2))   # +1 = "as of now"
        avg = grid.expanding().mean().shift(1)
        rank = avg.rank(axis=1, method="min")
        n_teams = avg.notna().sum(axis=1).clip(lower=2)
        rank_pct = (rank.sub(1)).div(n_teams.sub(1), axis=0) - 0.5      # -0.5 best .. +0.5 worst
        ypg_c = avg.sub(avg.mean(axis=1), axis=0)
        for name, frame in (("opp_ypg", avg), ("opp_rank", rank),
                            ("opp_rank_pct", rank_pct), ("opp_ypg_c", ypg_c)):
            parts.append(frame.reset_index().melt(id_vars="week", var_name="defense",
                                                  value_name=name).assign(season=yr, _k=name))
    out = None
    for name in ("opp_ypg", "opp_rank", "opp_rank_pct", "opp_ypg_c"):
        sub = pd.concat([p.drop(columns="_k") for p in parts if p["_k"].iloc[0] == name])
        out = sub if out is None else out.merge(sub, on=["season", "week", "defense"], how="outer")
    return out


def load_open_meteo():
    """Weather saved by backfill_weather.py (None if the file does not exist yet)."""
    if not WEATHER_CACHE.exists():
        return None
    w = pd.read_csv(WEATHER_CACHE, dtype={"gametime": str, "gameday": str})
    w = w.drop_duplicates(["stadium", "gameday", "gametime"], keep="last")
    w = w.rename(columns={"wind_mph": "om_wind", "gust_mph": "om_gust", "temp_f": "om_temp"})
    return w[["stadium", "gameday", "gametime", "om_wind", "om_gust", "om_temp"]]


def qb_games(stats):
    q = stats[(stats["position"] == "QB") & (stats["attempts"] >= MIN_ATT)].copy()
    q = q.sort_values(["player_id", "season", "week"]).reset_index(drop=True)
    g = q.groupby("player_id")
    q["prior_n"] = g.cumcount()
    q["prior_mean"] = g["passing_yards"].transform(lambda s: s.expanding().mean().shift(1))
    q["last5"] = g["passing_yards"].transform(lambda s: s.rolling(5, min_periods=3).mean().shift(1))
    q["prior_att"] = g["attempts"].transform(lambda s: s.expanding().mean().shift(1))
    q["resid"] = q["passing_yards"] - q["prior_mean"]
    q.loc[q["prior_n"] < MIN_PRIOR, "resid"] = np.nan
    q = q.rename(columns={"opponent_team": "defense"})
    return q


def opponent_history(q):
    """Per (season, defense, week): running totals AVAILABLE FROM THE NEXT WEEK ON."""
    agg = (q.dropna(subset=["resid"]).groupby(["season", "defense", "week"])
           .agg(s=("resid", "sum"), n=("resid", "count"), mx=("passing_yards", "max"))
           .reset_index().sort_values(["season", "defense", "week"]))
    grp = agg.groupby(["season", "defense"])
    agg["cum_s"], agg["cum_n"], agg["cum_mx"] = grp["s"].cumsum(), grp["n"].cumsum(), grp["mx"].cummax()
    agg["avail_week"] = agg["week"] + 1
    return agg[["season", "defense", "avail_week", "cum_s", "cum_n", "cum_mx"]]


def build_table(stats, sched):
    q = qb_games(stats)
    dp = defense_pre_game(stats)
    q = q.merge(dp, on=["season", "week", "defense"], how="left")
    hist = opponent_history(q)
    q = q.sort_values("week")
    q = pd.merge_asof(q, hist.sort_values("avail_week"), left_on="week", right_on="avail_week",
                      by=["season", "defense"], direction="backward")
    q["cum_n"] = q["cum_n"].fillna(0)
    q["opp_yoe"] = (q["cum_s"].fillna(0)) / (q["cum_n"] + SHRINK_K)
    q["opp_max"] = q["cum_mx"]
    q["opp_max_c"] = q["opp_max"] - q.groupby(["season", "week"])["opp_max"].transform("mean")
    ctx = long_schedule(sched)
    q = q.merge(ctx, left_on=["season", "week", "team", "defense"],
                right_on=["season", "week", "team", "opp"], how="left")
    for c in ("opp_rank_pct", "opp_ypg_c", "opp_max_c", "team_spread", "total_line", "is_home"):
        q[c] = q[c].fillna(0.0)    # neutral value when unknown (e.g. week 1)
    indoor = q["roof"].isin(["dome", "closed"])
    q["weather_known"] = indoor | q["wind"].notna()
    q["wind_eff"] = np.clip(np.where(indoor, 0.0, q["wind"].fillna(0.0)), 0, WIND_CAP)
    q["wind_hinge"] = np.clip(q["wind_eff"] - WIND_KNEE, 0, None)   # only wind above ~10 mph
    # --- Open-Meteo wind and gusts (from the backfill cache) ---
    q["gameday"], q["gametime"] = q["gameday"].astype(str), q["gametime"].astype(str)
    om = load_open_meteo()
    if om is not None:
        q = q.merge(om, on=["stadium", "gameday", "gametime"], how="left")
    else:
        q["om_wind"] = q["om_gust"] = q["om_temp"] = np.nan
    indoor = q["roof"].isin(["dome", "closed"])
    q["om_known"] = indoor | q["om_wind"].notna()
    q["om_wind_eff"] = np.clip(np.where(indoor, 0.0, q["om_wind"].fillna(0.0)), 0, WIND_CAP)
    q["om_gust_eff"] = np.clip(np.where(indoor, 0.0, q["om_gust"].fillna(0.0)), 0, 60)
    for k in OM_WIND_KNEES:
        q[f"omw_{k}"] = np.clip(q["om_wind_eff"] - k, 0, None)
    for k in OM_GUST_KNEES:
        q[f"omg_{k}"] = np.clip(q["om_gust_eff"] - k, 0, None)
    return q.sort_values(["season", "week"]).reset_index(drop=True)


# --------------------------------------------------------------------------- #
# Ridge regression (numpy only)
# --------------------------------------------------------------------------- #
def ridge_fit(X, y, lam=RIDGE):
    mu, sd = X.mean(0), X.std(0)
    sd[sd == 0] = 1.0
    Z = (X - mu) / sd
    ym = y.mean()
    beta = np.linalg.solve(Z.T @ Z + lam * np.eye(Z.shape[1]), Z.T @ (y - ym))
    return dict(mu=mu, sd=sd, beta=beta, ym=ym)


def ridge_predict(m, X):
    return ((X - m["mu"]) / m["sd"]) @ m["beta"] + m["ym"]


# --------------------------------------------------------------------------- #
# Backtest
# --------------------------------------------------------------------------- #
def walk_forward(tbl):
    ok = tbl[(tbl["prior_n"] >= MIN_PRIOR) & tbl["last5"].notna()].copy()
    ok["pA"], ok["pB"] = ok["prior_mean"], ok["last5"]
    for name in FEATURE_SETS:
        ok[name] = np.nan
    for name in WIND_SETS:
        ok["w_" + name[0]] = np.nan
    blocks = ok[ok["season"] >= TEST_FROM][["season", "week"]].drop_duplicates().values.tolist()
    for season, week in blocks:
        train = ok[(ok["season"] < season) | ((ok["season"] == season) & (ok["week"] < week))]
        test_idx = ok.index[(ok["season"] == season) & (ok["week"] == week)]
        for name, feats in FEATURE_SETS.items():
            m = ridge_fit(train[feats].values, train["passing_yards"].values)
            ok.loc[test_idx, name] = ridge_predict(m, ok.loc[test_idx, feats].values)
        trk = train[train["weather_known"]]
        tk_idx = ok.index[(ok["season"] == season) & (ok["week"] == week) & ok["weather_known"]]
        if len(tk_idx):
            for name, feats in WIND_SETS.items():
                m = ridge_fit(trk[feats].values, trk["passing_yards"].values)
                ok.loc[tk_idx, "w_" + name[0]] = ridge_predict(m, ok.loc[tk_idx, feats].values)
    return ok[ok["season"] >= TEST_FROM].copy()


def report_backtest(res):
    y = res["passing_yards"].values
    models = {"A  career avg only (no model)": res["pA"].values,
              "B  last 5 only (no model)": res["pB"].values}
    models.update({k: res[k].values for k in FEATURE_SETS})
    base_name = "C  QB form (career avg + last 5)"
    rng = np.random.default_rng(0)
    idx = rng.integers(0, len(y), size=(2000, len(y)))
    base_err = np.abs(y - models[base_name])
    print(f"\n=== Walk-forward backtest: {len(y)} QB-games, seasons {TEST_FROM}+ ===")
    print(f"{'model':45s} {'MAE':>6s} {'RMSE':>6s}   MAE vs C (95% CI)")
    for name, p in models.items():
        err = np.abs(y - p)
        rmse = math.sqrt(np.mean((y - p) ** 2))
        if name == base_name or name.startswith(("A ", "B ")):
            ci = ""
        else:
            d = (err - base_err)[idx].mean(axis=1)
            ci = f"{err.mean() - base_err.mean():+.2f}  [{np.percentile(d, 2.5):+.2f}, {np.percentile(d, 97.5):+.2f}]"
        print(f"{name:45s} {err.mean():6.1f} {rmse:6.1f}   {ci}")
    print("(MAE = average miss in yards. Lower is better. A CI that excludes 0 means the "
          "change is real, not luck.)")


def walk_forward_om(tbl):
    """Same walk-forward test, but every model sees only games with BOTH weather sources."""
    ok = tbl[(tbl["prior_n"] >= MIN_PRIOR) & tbl["last5"].notna()
             & tbl["weather_known"] & tbl["om_known"]].copy()
    for name in OM_MODELS:
        ok[name] = np.nan
    blocks = ok[ok["season"] >= TEST_FROM][["season", "week"]].drop_duplicates().values.tolist()
    for season, week in blocks:
        train = ok[(ok["season"] < season) | ((ok["season"] == season) & (ok["week"] < week))]
        if len(train) < 100:
            continue
        idx = ok.index[(ok["season"] == season) & (ok["week"] == week)]
        for name, feats in OM_MODELS.items():
            m = ridge_fit(train[feats].values, train["passing_yards"].values)
            ok.loc[idx, name] = ridge_predict(m, ok.loc[idx, feats].values)
    return ok[(ok["season"] >= TEST_FROM) & ok["S  no wind"].notna()].copy()


def report_om(res):
    base = "S  no wind"
    y = res["passing_yards"].values
    rng = np.random.default_rng(0)
    subsets = [("all games", np.ones(len(res), bool)),
               ("Open-Meteo gusts >= 25 mph", (res["om_gust_eff"] >= 25).values),
               ("nflverse wind >= 15 mph", (res["wind_eff"] >= 15).values)]
    for label, mask in subsets:
        n = int(mask.sum())
        print(f"\n--- {label}: n={n} ---")
        if n < 15:
            print("  too few games to say anything")
            continue
        yy, eS = y[mask], np.abs(y[mask] - res.loc[mask, base].values)
        ix = rng.integers(0, n, size=(2000, n))
        print(f"{'model':38s} {'MAE':>6s} {'vs no-wind (95% CI)':>24s} {'avg miss':>9s}")
        for name in OM_MODELS:
            p = res.loc[mask, name].values
            e = np.abs(yy - p)
            ci = ""
            if name != base:
                d = (e - eS)[ix].mean(axis=1)
                ci = f"{e.mean() - eS.mean():+.2f} [{np.percentile(d, 2.5):+.2f}, {np.percentile(d, 97.5):+.2f}]"
            print(f"{name:38s} {e.mean():6.1f} {ci:>24s} {(yy - p).mean():+9.1f}")
    print("\n(avg miss = actual minus predicted; negative = model too high. A CI that includes 0 "
          "means the change could be luck.)")


def report_wind_model(res):
    r = res[res["weather_known"] & res["w_S"].notna()]
    rng = np.random.default_rng(0)
    print(f"\n=== Does wind add anything? walk-forward, games with known weather (n={len(r)}) ===")
    print(f"{'subset':22s} {'n':>5s} {'MAE no-wind':>12s} {'MAE +wind':>10s}   diff (95% CI)     avg miss no-wind -> +wind")
    for label, sub in (("all games", r), ("wind >= 15 mph", r[r["wind_eff"] >= 15])):
        y = sub["passing_yards"].values
        eS, eX = np.abs(y - sub["w_S"].values), np.abs(y - sub["w_X"].values)
        idx = rng.integers(0, len(y), size=(2000, len(y)))
        d = (eX - eS)[idx].mean(axis=1)
        print(f"{label:22s} {len(y):5d} {eS.mean():12.1f} {eX.mean():10.1f}   "
              f"{eX.mean() - eS.mean():+.2f} [{np.percentile(d, 2.5):+.2f}, {np.percentile(d, 97.5):+.2f}]   "
              f"{(y - sub['w_S']).mean():+.1f} -> {(y - sub['w_X']).mean():+.1f}")
    print("(avg miss = actual minus predicted; negative means the model was too high.)")


def fit_gust_final(tbl):
    """Final projection model: form + game script + Open-Meteo gusts above GUST_KNEE."""
    ok = tbl[(tbl["prior_n"] >= MIN_PRIOR) & tbl["last5"].notna() & tbl["om_known"]]
    feats = OM_MODELS[GUST_MODEL]
    return ridge_fit(ok[feats].values, ok["passing_yards"].values), feats


def report_cases(res, names):
    """Per-QB breakdown of the walk-forward results, plus the QBs averaged together."""
    full = FINAL_MODEL
    form = "C  QB form (career avg + last 5)"
    rows = []
    for n in names:
        d = res[res["player_display_name"] == n]
        if d.empty:
            print(f"! no backtest games found for '{n}' (check the spelling)")
            continue
        mae = lambda col: float(np.abs(d["passing_yards"] - d[col]).mean())
        rows.append(dict(QB=n, games=len(d), career_avg=mae("pA"), last5=mae("pB"),
                         form=mae(form), full=mae(full)))
    if not rows:
        return
    t = pd.DataFrame(rows)
    t["gain"] = t["career_avg"] - t["full"]
    avg = t[["career_avg", "last5", "form", "full", "gain"]].mean()
    print("\n=== Case studies: average miss in yards per QB (walk-forward) ===")
    print(t.round(1).to_string(index=False))
    print(f"\nSum of the {len(t)} QBs / {len(t)} (simple average):")
    print("  career avg {career_avg:.1f} | last 5 {last5:.1f} | QB form {form:.1f} | "
          "full model {full:.1f} | gain {gain:+.1f} yds".format(**avg.to_dict()))
    d = res[res["player_display_name"].isin(t["QB"])]
    ea = np.abs(d["passing_yards"] - d["pA"]).values
    eg = np.abs(d["passing_yards"] - d[full]).values
    idx = np.random.default_rng(0).integers(0, len(d), size=(3000, len(d)))
    g = (ea - eg)[idx].mean(axis=1)
    print(f"Pooled over all {len(d)} of their games: gain over career avg {ea.mean() - eg.mean():+.1f} yds, "
          f"95% CI [{np.percentile(g, 2.5):+.1f}, {np.percentile(g, 97.5):+.1f}]")
    print("(A CI that includes 0 means the gain could be luck.)")


def fit_final(tbl):
    ok = tbl[(tbl["prior_n"] >= MIN_PRIOR) & tbl["last5"].notna()]
    feats = FEATURE_SETS[FINAL_MODEL]
    m = ridge_fit(ok[feats].values, ok["passing_yards"].values)
    print("\n=== Final model weights (standardized: yards per 1 SD of each input) ===")
    for f, b in sorted(zip(feats, m["beta"]), key=lambda t: -abs(t[1])):
        print(f"  {f:14s} {b:+6.1f}")
    return m, feats, ok


def wind_check(tbl):
    t = tbl[(tbl["prior_n"] >= MIN_PRIOR) & tbl["wind"].notna() | tbl["roof"].isin(["dome", "closed"])]
    t = t[t["prior_n"] >= MIN_PRIOR].copy()
    t["att_resid"] = t["attempts"] - t["prior_att"]
    t["ypa_resid"] = t["passing_yards"] / t["attempts"] - t["passing_yards"].div(t["attempts"]).groupby(t["player_id"]).transform(
        lambda s: s.expanding().mean().shift(1))
    bins = [-1, 4.99, 9.99, 14.99, 19.99, 100]
    labels = ["0-4 mph", "5-9 mph", "10-14 mph", "15-19 mph", "20+ mph"]
    t["bucket"] = np.where(t["roof"].isin(["dome", "closed"]), "indoors",
                           pd.cut(t["wind"], bins=bins, labels=labels).astype(str))
    out = t.groupby("bucket").agg(games=("resid", "count"), yds_vs_own_avg=("resid", "mean"),
                                  att_vs_own_avg=("att_resid", "mean"),
                                  ypa_vs_own_avg=("ypa_resid", "mean"),
                                  se=("resid", lambda s: s.std() / math.sqrt(s.count())))
    order = ["indoors"] + labels
    out = out.reindex([o for o in order if o in out.index])
    print("\n=== Wind check (nflverse wind, games with data; effect = actual minus QB's prior average) ===")
    print(out.round(2).to_string())
    print("(se = standard error of the yards number; differences smaller than ~2 se are noise.)")


# --------------------------------------------------------------------------- #
# Predict the next game
# --------------------------------------------------------------------------- #
def predict_next(stats, sched, tbl, name, threshold, model, feats, rmse, min_conf, last_season,
                 gust=None, gmodel=None, gfeats=None, grmse=None):
    q = tbl[tbl["player_display_name"].str.contains(name, case=False, na=False)]
    if q["player_id"].nunique() != 1:
        raise SystemExit(f"'{name}' matched {q['player_id'].nunique()} QBs.")
    qb = q.sort_values(["season", "week"])
    team = qb["team"].iloc[-1]
    s = sched[sched["season"] == last_season]
    nxt = s[((s["home_team"] == team) | (s["away_team"] == team)) & s["home_score"].isna()].sort_values("week")
    if nxt.empty:
        raise SystemExit(f"No upcoming game found for {team}.")
    g = nxt.iloc[0]
    home = g["home_team"] == team
    opp = g["away_team"] if home else g["home_team"]
    wk = int(g["week"])

    dp = defense_pre_game(stats)
    d = dp[(dp["season"] == last_season) & (dp["defense"] == opp)]
    d = d[d["week"] == min(wk, d["week"].max())].iloc[0]
    qq = qb_games(stats)
    qq = qq.merge(defense_pre_game(stats), on=["season", "week", "defense"], how="left")
    hist = opponent_history(qq)
    h = hist[(hist["season"] == last_season) & (hist["defense"] == opp)].sort_values("avail_week")
    cum_s, cum_n = (h["cum_s"].iloc[-1], h["cum_n"].iloc[-1]) if len(h) else (0.0, 0.0)
    yoe = cum_s / (cum_n + SHRINK_K)
    all_mx = hist[hist["season"] == last_season].groupby("defense")["cum_mx"].last()
    opp_max_c = (all_mx.get(opp, np.nan) - all_mx.mean()) if opp in all_mx.index else 0.0

    spread = g["spread_line"] if home else -g["spread_line"]
    row = {
        "prior_mean": qb["passing_yards"].mean(), "last5": qb["passing_yards"].tail(5).mean(),
        "opp_ypg_c": d["opp_ypg_c"], "opp_yoe": yoe, "opp_rank_pct": d["opp_rank_pct"],
        "opp_max_c": 0.0 if pd.isna(opp_max_c) else opp_max_c,
        "team_spread": 0.0 if pd.isna(spread) else spread,
        "total_line": 0.0 if pd.isna(g["total_line"]) else g["total_line"],
        "is_home": 1.0 if home else 0.0,
    }
    pred = float(ridge_predict(model, np.array([[row[f] for f in feats]]))[0])
    if gust is not None:
        row[f"omg_{GUST_KNEE}"] = max(min(gust, 60.0) - GUST_KNEE, 0.0)
    print(f"\n=== {qb['player_display_name'].iloc[0]} ({team}) {'vs' if home else '@'} {opp}, "
          f"week {wk}, {g['gameday']} ===")
    print(f"  career avg {row['prior_mean']:.1f} | last 5 avg {row['last5']:.1f} | "
          f"{opp} net pass yds/g allowed rank {int(d['opp_rank'])} ({d['opp_ypg']:.1f}) | "
          f"yds over expectation allowed {yoe:+.1f}")
    print(f"  spread {row['team_spread']:+.1f}, total {row['total_line']}")
    if gust is not None:
        pred_nogust = pred
        pred = float(ridge_predict(gmodel, np.array([[row[f] for f in gfeats]]))[0])
        rmse = grmse
        print(f"  MODEL PROJECTION: {pred_nogust:.0f} yards ignoring weather, "
              f"{pred:.0f} yards with {gust:g} mph gusts (typical miss about {rmse:.0f})")
    else:
        print(f"  MODEL PROJECTION: {pred:.0f} yards (typical miss about {rmse:.0f}; "
              f"no weather input - rerun with --gust MPH)")
    if threshold is not None:
        z = (threshold - pred) / rmse
        p_above = 1 - 0.5 * (1 + math.erf(z / math.sqrt(2)))
        side = ("ABOVE" if p_above >= min_conf else "BELOW" if p_above <= 1 - min_conf
                else "NO CLEAR DIRECTION")
        print(f"  threshold {threshold}: P(above) ~ {p_above:.0%}, P(below) ~ {1 - p_above:.0%}  ->  {side}")
        print(f"  (a direction needs at least {min_conf:.0%}; this model ignores injuries "
              f"and has not been compared with outside projections)")
        if gust is not None:
            print("  gust effect was learned from Open-Meteo's estimate of past conditions; a forecast made "
                  "days ahead is noisier, so check gusts again near kickoff")


# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--season", type=int, default=2026, help="latest season to load")
    ap.add_argument("--player")
    ap.add_argument("--cases", help='comma-separated QB names for a per-QB breakdown, '
                                    'e.g. "Josh Allen,Patrick Mahomes"')
    ap.add_argument("--threshold", type=float,
                    help="passing-yards number to compare the projection against, e.g. 234.5")
    ap.add_argument("--gust", type=float,
                    help="expected wind gusts (mph) at kickoff, e.g. from `qbyards.py --weather`")
    ap.add_argument("--min-conf", type=float, default=0.60,
                    help="probability needed before the output names a direction")
    ap.add_argument("--om-compare", action="store_true",
                    help="compare nflverse wind vs Open-Meteo wind/gusts (needs backfill_weather.py first)")
    ap.add_argument("--refresh", action="store_true")
    a = ap.parse_args()
    pd.set_option("display.width", 200)

    stats, sched = load_all(a.season, a.refresh)
    tbl = build_table(stats, sched)
    res = walk_forward(tbl)
    report_backtest(res)
    if a.cases:
        report_cases(res, [n.strip() for n in a.cases.split(",")])
    model, feats, _ = fit_final(tbl)
    wind_check(tbl)
    report_wind_model(res)
    if a.om_compare:
        n_om = int((tbl["om_wind"].notna()).sum())
        if n_om == 0:
            print("\n! No Open-Meteo weather found in data/weather_cache.csv - run backfill_weather.py first.")
        else:
            res_om = walk_forward_om(tbl)
            print(f"\n=== Open-Meteo vs nflverse wind: walk-forward on {len(res_om)} games that have both "
                  f"({n_om} QB-games have Open-Meteo data) ===")
            report_om(res_om)
    rmse = math.sqrt(np.mean((res["passing_yards"] - res[FINAL_MODEL]) ** 2))
    gmodel = gfeats = grmse = None
    if a.player and a.gust is not None:
        if int(tbl["om_wind"].notna().sum()) < 200:
            raise SystemExit("--gust needs the Open-Meteo history: run backfill_weather.py first.")
        gmodel, gfeats = fit_gust_final(tbl)
        res_om = walk_forward_om(tbl)
        rg = res_om[res_om[GUST_MODEL].notna()]
        grmse = math.sqrt(np.mean((rg["passing_yards"] - rg[GUST_MODEL]) ** 2))
    if a.player:
        predict_next(stats, sched, tbl, a.player, a.threshold, model, feats, rmse, a.min_conf, a.season,
                     a.gust, gmodel, gfeats, grmse)


if __name__ == "__main__":
    main()