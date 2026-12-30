"""
qbyards.py - QB passing-yards report (game log, next game, opponent profile, weather).

From free nflverse data (cached locally in ./data) it prints:
  1. A QB's last N games with context: opponent, PRE-GAME defense rank (no look-ahead),
     weather, spread/total, and yards vs the QB's own average.
  2. The QB's next scheduled game (opponent, spread/total, forecast with --weather).
  3. A profile of that opponent's pass defense: what it allowed to each QB relative to
     that QB's usual output ("who they let do it").
  4. (optional) A naive baseline for a passing-yards threshold: the chance he exceeds it,
     assuming a normal spread around his season average. This is the bar a real model
     has to beat, NOT a prediction.

Single self-contained file (weather code included). Usage:
  pip install nflreadpy pandas pyarrow requests
  python qbyards.py --player "Patrick Mahomes"
  python qbyards.py --player "Patrick Mahomes" --weather --threshold 234.5
  python qbyards.py --player "Patrick Mahomes" --opp NE      # override the opponent
  python qbyards.py --player "Patrick Mahomes" --refresh     # force re-download

With --weather, temp/wind/gusts come from Open-Meteo for ALL games (past + upcoming),
so they are comparable. Without it, the table shows nflverse's temp/wind, which is
missing for many 2026 games and has no gusts.
"""
import argparse
import datetime as dt
import math
import time
from pathlib import Path

import nflreadpy as nfl
import pandas as pd
import requests


PRIOR_STRENGTH = 4  # shrinkage: acts like 4 "average" games pulling the metric to 0
MIN_ATTEMPTS = 10   # ignore backup cameos / trick plays when treating someone as a QB
CACHE_DIR = Path(__file__).parent / "data"


# --------------------------------------------------------------------------- #
# Weather (Open-Meteo, free non-commercial use - "Weather data by Open-Meteo.com")
# --------------------------------------------------------------------------- #
CACHE_FILE = Path(__file__).parent / "data" / "weather_cache.csv"

ENDPOINTS = {
    "forecast": "https://api.open-meteo.com/v1/forecast",
    "past_forecast": "https://historical-forecast-api.open-meteo.com/v1/forecast",
    "archive": "https://archive-api.open-meteo.com/v1/archive",
}
HOURLY = ("temperature_2m,apparent_temperature,wind_speed_10m,"
          "wind_gusts_10m,precipitation")
GAME_HOURS = 4  # kickoff hour + the next 3 hourly readings
MAX_FORECAST_DAYS = 16

# (latitude, longitude) of each home stadium, nflverse team abbreviations.
STADIUMS = {
    "ARI": (33.5276, -112.2626), "ATL": (33.7554, -84.4010),
    "BAL": (39.2780, -76.6227),  "BUF": (42.7738, -78.7870),
    "CAR": (35.2258, -80.8528),  "CHI": (41.8623, -87.6167),
    "CIN": (39.0955, -84.5161),  "CLE": (41.5061, -81.6995),
    "DAL": (32.7473, -97.0945),  "DEN": (39.7439, -105.0201),
    "DET": (42.3400, -83.0456),  "GB":  (44.5013, -88.0622),
    "HOU": (29.6847, -95.4107),  "IND": (39.7601, -86.1639),
    "JAX": (30.3239, -81.6373),  "KC":  (39.0489, -94.4839),
    "LA":  (33.9535, -118.3392), "LAC": (33.9535, -118.3392),
    "LV":  (36.0909, -115.1833), "MIA": (25.9580, -80.2389),
    "MIN": (44.9740, -93.2577),  "NE":  (42.0909, -71.2643),
    "NO":  (29.9511, -90.0812),  "NYG": (40.8135, -74.0745),
    "NYJ": (40.8135, -74.0745),  "PHI": (39.9008, -75.1675),
    "PIT": (40.4468, -80.0158),  "SEA": (47.5952, -122.3316),
    "SF":  (37.4033, -121.9694), "TB":  (27.9759, -82.5033),
    "TEN": (36.1665, -86.7713),  "WAS": (38.9076, -76.8645),
}

NAN = float("nan")
BLANK = dict(indoors=False, temp_f=NAN, feels_f=NAN, wind_mph=NAN,
             gust_mph=NAN, precip_in=NAN, source=None)


def _kickoff_keys(gameday: str, gametime) -> tuple[list[str], str, str]:
    """Hourly timestamps (US Eastern, as Open-Meteo returns them) covering the game."""
    hh = 13
    if isinstance(gametime, str) and ":" in gametime:
        hh = int(gametime.split(":")[0])
    start = dt.datetime.combine(dt.date.fromisoformat(gameday), dt.time(hour=hh))
    stamps = [start + dt.timedelta(hours=i) for i in range(GAME_HOURS)]
    keys = [s.strftime("%Y-%m-%dT%H:00") for s in stamps]
    return keys, stamps[0].date().isoformat(), stamps[-1].date().isoformat()


def _read_cache() -> pd.DataFrame:
    if CACHE_FILE.exists():
        return pd.read_csv(CACHE_FILE, dtype={"gametime": str})
    return pd.DataFrame()


def _write_cache(row: dict):
    CACHE_FILE.parent.mkdir(exist_ok=True)
    df = pd.concat([_read_cache(), pd.DataFrame([row])], ignore_index=True)
    df.drop_duplicates(["stadium", "gameday", "gametime", "source"], keep="last") \
      .to_csv(CACHE_FILE, index=False)


def _fetch(stadium: str, gameday: str, gametime, source: str) -> dict:
    lat, lon = STADIUMS[stadium]
    keys, start_date, end_date = _kickoff_keys(gameday, gametime)
    params = {
        "latitude": lat, "longitude": lon, "hourly": HOURLY,
        "start_date": start_date, "end_date": end_date,
        "timezone": "America/New_York",
        "temperature_unit": "fahrenheit", "wind_speed_unit": "mph",
        "precipitation_unit": "inch",
    }
    r = requests.get(ENDPOINTS[source], params=params, timeout=20)
    r.raise_for_status()
    payload = r.json()
    if payload.get("error"):
        raise RuntimeError(payload.get("reason", "Open-Meteo returned an error"))
    hourly = pd.DataFrame(payload["hourly"])
    hourly = hourly[hourly["time"].isin(keys)].copy()
    if hourly.empty:
        raise RuntimeError(f"No hourly data for {stadium} {gameday} {gametime}")
    cols = ["temperature_2m", "apparent_temperature", "wind_speed_10m",
            "wind_gusts_10m", "precipitation"]
    hourly[cols] = hourly[cols].apply(pd.to_numeric, errors="coerce")
    if hourly[["temperature_2m", "wind_speed_10m"]].isna().all().all():
        raise RuntimeError(f"{source} returned no values for {stadium} {gameday}")
    time.sleep(0.15)  # be polite to the free API
    return dict(
        indoors=False,
        temp_f=float(round(hourly["temperature_2m"].mean(), 1)),
        feels_f=float(round(hourly["apparent_temperature"].mean(), 1)),
        wind_mph=float(round(hourly["wind_speed_10m"].mean(), 1)),
        gust_mph=float(round(hourly["wind_gusts_10m"].max(), 1)),
        precip_in=float(round(hourly["precipitation"].sum(), 2)),
        source=source,
    )


def game_weather(stadium, gameday, gametime=None, roof=None, source="auto") -> dict:
    """
    stadium: HOME team abbreviation (None/NaN for neutral-site games -> skipped).
    gameday: 'YYYY-MM-DD'.  gametime: 'HH:MM' US Eastern.  roof: nflverse roof value.
    source:  'auto' | 'forecast' | 'past_forecast' | 'archive'.
    Never raises on network problems; returns NaNs with source='error: ...' instead.
    """
    if stadium is None or pd.isna(stadium) or stadium not in STADIUMS:
        return {**BLANK, "source": "no stadium (neutral site?)"}
    if roof in ("dome", "closed"):
        return {**BLANK, "indoors": True, "source": "indoors"}

    today = dt.date.today()
    game_date = dt.date.fromisoformat(str(gameday)[:10])
    gameday = game_date.isoformat()
    if source == "auto":
        source = "forecast" if game_date >= today else "past_forecast"
    if source == "forecast" and (game_date - today).days > MAX_FORECAST_DAYS:
        return {**BLANK, "source": f"forecast not available >{MAX_FORECAST_DAYS} days out"}

    cache_key = dict(stadium=stadium, gameday=gameday, gametime=str(gametime), source=source)
    if source != "forecast":  # forecasts change, so never cache them
        cache = _read_cache()
        if not cache.empty:
            hit = cache[(cache["stadium"] == stadium) & (cache["gameday"] == gameday)
                        & (cache["gametime"] == str(gametime)) & (cache["source"] == source)]
            if not hit.empty:
                row = hit.iloc[-1].to_dict()
                out = {k: row[k] for k in BLANK if k != "source"}
                return {**out, "indoors": False, "source": row.get("used_source", source)}

    try:
        result = _fetch(stadium, gameday, gametime, source)
    except Exception as e:  # network down, bad response, no data, etc.
        if source != "past_forecast":
            return {**BLANK, "source": f"error: {e}"}
        # The historical-forecast archive only goes back to about 2021-22.
        try:
            result = _fetch(stadium, gameday, gametime, "archive")
        except Exception as e2:
            return {**BLANK, "source": f"error: {e}; archive fallback: {e2}"}
    if source != "forecast":
        row = {k: v for k, v in result.items() if k != "source"}
        _write_cache({**cache_key, **row, "used_source": result["source"]})
    return result


def describe(w: dict) -> str:
    """Short label for tables."""
    if w.get("indoors"):
        return "indoors"
    if pd.isna(w.get("temp_f")):
        return "n/a"
    wet = " wet" if w["precip_in"] >= 0.05 else ""
    return f"{w['temp_f']:.0f}F wind {w['wind_mph']:.0f} gust {w['gust_mph']:.0f}{wet}"


# --------------------------------------------------------------------------- #
# Data loading (cached to ./data as parquet so you can work offline)
# --------------------------------------------------------------------------- #
def _cached(name, loader, refresh=False, max_age_hours=6):
    path = CACHE_DIR / f"{name}.parquet"
    fresh = path.exists() and (time.time() - path.stat().st_mtime) < max_age_hours * 3600
    if fresh and not refresh:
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


def load_data(season: int, refresh: bool):
    stats = _cached(f"player_stats_{season}", lambda: nfl.load_player_stats([season]), refresh)
    sched = _cached(f"schedule_{season}", lambda: nfl.load_schedules([season]), refresh)
    stats = stats[stats["season_type"] == "REG"]
    sched = sched[sched["game_type"] == "REG"]
    played = sched[sched["home_score"].notna()]
    return stats, played, sched  # sched (3rd) still has upcoming games


def long_schedule(sched: pd.DataFrame) -> pd.DataFrame:
    """One row per (week, team) with opponent, venue, weather and game-script info."""
    cols = ["season", "week", "roof", "temp", "wind", "total_line", "gameday", "gametime",
            "location", "home_team", "away_team", "spread_line"]
    s = sched[cols].copy()
    # Stadium owner = home team; neutral-site games have no usable stadium here.
    s["stadium"] = s["home_team"].where(s["location"] != "Neutral")
    home = s.assign(team=s["home_team"], opp=s["away_team"], is_home=True,
                    team_spread=s["spread_line"])      # nflverse: positive = home favored
    away = s.assign(team=s["away_team"], opp=s["home_team"], is_home=False,
                    team_spread=-s["spread_line"])
    return pd.concat([home, away]).drop(columns=["home_team", "away_team", "spread_line"])


# --------------------------------------------------------------------------- #
# Defense side: NET pass yards allowed + rank AS OF each week (no look-ahead)
# --------------------------------------------------------------------------- #
def defense_tables(stats: pd.DataFrame):
    # NET passing yards allowed (gross + sack_yards_lost, stored as a negative number).
    # This matches ESPN's team pass-defense numbers.
    s = stats.assign(net_pass=stats["passing_yards"] + stats["sack_yards_lost"].fillna(0))
    per_game = (s.groupby(["week", "opponent_team"])["net_pass"].sum()
                .rename("pass_yds_allowed").reset_index()
                .rename(columns={"opponent_team": "defense"}))
    grid = per_game.pivot(index="week", columns="defense", values="pass_yds_allowed")
    grid = grid.reindex(range(1, int(grid.index.max()) + 2))  # include next week
    avg_through = grid.expanding().mean()   # bye weeks are NaN and skipped
    pre_game_avg = avg_through.shift(1)     # what was known BEFORE week w
    pre_game_rank = pre_game_avg.rank(axis=1, method="min")  # 1 = fewest allowed
    return per_game, pre_game_avg, pre_game_rank, avg_through


# --------------------------------------------------------------------------- #
# QB side
# --------------------------------------------------------------------------- #
def qb_games(stats: pd.DataFrame) -> pd.DataFrame:
    q = stats[(stats["position"] == "QB") & (stats["attempts"] >= MIN_ATTEMPTS)].copy()
    q["ypa"] = q["passing_yards"] / q["attempts"]
    # Season average EXCLUDING the game itself (leave-one-out). It includes games played
    # AFTER the one being scored, so it's fine for describing a defense but must NOT be
    # used for backtesting (that needs a walk-forward version).
    g = q.groupby("player_id")["passing_yards"]
    n, s = g.transform("count"), g.transform("sum")
    q["qb_avg_ex"] = (s - q["passing_yards"]) / (n - 1)
    ga = q.groupby("player_id")["ypa"]
    q["qb_ypa_ex"] = (ga.transform("sum") - q["ypa"]) / (n - 1)
    q["yds_vs_avg"] = q["passing_yards"] - q["qb_avg_ex"]
    q["ypa_vs_avg"] = q["ypa"] - q["qb_ypa_ex"]
    return q


def find_player(q: pd.DataFrame, name: str) -> pd.DataFrame:
    hits = q[q["player_display_name"].str.contains(name, case=False, na=False)]
    ids = hits["player_id"].unique()
    if len(ids) == 0:
        raise SystemExit(f"No QB matching '{name}' found.")
    if len(ids) > 1:
        raise SystemExit(f"'{name}' is ambiguous: {list(hits['player_display_name'].unique())}")
    return hits


# --------------------------------------------------------------------------- #
# Reports
# --------------------------------------------------------------------------- #
def nflverse_weather_label(r) -> str:
    if r["roof"] in ("dome", "closed"):
        return "indoors"
    return f"{r['temp']:.0f}F wind {r['wind']:.0f}" if pd.notna(r["temp"]) else "n/a"


def game_log(qb, ctx, pre_rank, pre_avg, n, use_om, wx_source):
    df = qb.merge(ctx, left_on=["week", "team", "opponent_team"],
                  right_on=["week", "team", "opp"], how="left").sort_values("week")
    df["def_rank"] = [pre_rank.at[w, o] if w in pre_rank.index and o in pre_rank.columns else None
                      for w, o in zip(df["week"], df["opp"])]
    df["def_ypg"] = [pre_avg.at[w, o] if w in pre_avg.index and o in pre_avg.columns else None
                     for w, o in zip(df["week"], df["opp"])]
    df["site"] = df["is_home"].map({True: "vs", False: "@"})
    last = df.tail(n).copy()
    if use_om:
        ws = [game_weather(r.stadium, r.gameday, r.gametime, r.roof, wx_source)
              for r in last.itertuples()]
        last["weather"] = [describe(w) for w in ws]
        errs = {w["source"] for w in ws if str(w["source"]).startswith(("error", "no stadium"))}
        for e in errs:
            print(f"! weather: {e}")
    else:
        last["weather"] = last.apply(nflverse_weather_label, axis=1)
    out = pd.DataFrame({
        "wk": last["week"],
        "opp": last["site"] + " " + last["opp"],
        "C/A": last["completions"].astype(int).astype(str) + "/" + last["attempts"].astype(int).astype(str),
        "yds": last["passing_yards"].astype(int),
        "Y/A": last["ypa"].round(1),
        "TD/INT": last["passing_tds"].astype(int).astype(str) + "/" + last["passing_interceptions"].astype(int).astype(str),
        "sacks": last["sacks_suffered"].astype(int),
        "opp rank*": last["def_rank"].astype("Int64"),
        "opp yds/g*": last["def_ypg"].round(1),
        "weather": last["weather"],
        "spread": last["team_spread"],
        "total": last["total_line"],
        "yds vs own avg": last["yds_vs_avg"].round(0),
    })
    return out, df


def next_game(sched_all: pd.DataFrame, team: str):
    g = sched_all[((sched_all["home_team"] == team) | (sched_all["away_team"] == team))
                  & sched_all["home_score"].isna()].sort_values("week")
    return g.iloc[0] if len(g) else None


def defense_profile(defense, q_all, avg_through, pre_rank):
    faced = q_all[q_all["opponent_team"] == defense].sort_values("week")
    if faced.empty:
        raise SystemExit(f"No qualifying QB games found against {defense}.")
    n = len(faced)
    shrunk = faced["yds_vs_avg"].sum() / (n + PRIOR_STRENGTH)
    table = pd.DataFrame({
        "wk": faced["week"],
        "QB": faced["player_display_name"],
        "C/A": faced["completions"].astype(int).astype(str) + "/" + faced["attempts"].astype(int).astype(str),
        "yds": faced["passing_yards"].astype(int),
        "QB avg": faced["qb_avg_ex"].round(0),
        "diff": faced["yds_vs_avg"].round(0),
        "Y/A": faced["ypa"].round(1),
        "Y/A diff": faced["ypa_vs_avg"].round(1),
    })
    summary = {
        "games": n,
        "net pass yds/g allowed (all passers)": round(avg_through[defense].iloc[-1], 1),
        "current pass-D rank (1 = fewest allowed)": int(pre_rank[defense].iloc[-1]),
        "avg yds vs QBs' own avg (raw)": round(faced["yds_vs_avg"].mean(), 1),
        "avg yds vs QBs' own avg (shrunk)": round(shrunk, 1),
        "Y/A allowed vs QBs' own avg (raw)": round(faced["ypa_vs_avg"].mean(), 2),
        "Y/A allowed": round(faced["ypa"].mean(), 2),
        "league avg Y/A": round(q_all["ypa"].mean(), 2),
    }
    return table, summary


def naive_p_above(series: pd.Series, threshold: float):
    """Baseline only: assume yards ~ Normal(season mean, season sd)."""
    mu, sd = series.mean(), series.std(ddof=1)
    p_below = 0.5 * (1 + math.erf((threshold - mu) / sd / math.sqrt(2)))
    return mu, sd, 1 - p_below


# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--player", required=True)
    ap.add_argument("--season", type=int, default=2026)
    ap.add_argument("--games", type=int, default=5)
    ap.add_argument("--opp", help="opponent abbreviation, e.g. NE (default: next scheduled)")
    ap.add_argument("--threshold", type=float, help="passing-yards number to compare against")
    ap.add_argument("--weather", action="store_true",
                    help="use Open-Meteo for weather (needs internet)")
    ap.add_argument("--wx-source", default="auto",
                    choices=["auto", "past_forecast", "archive", "forecast"],
                    help="past games: past_forecast (default) = Open-Meteo best estimate of past conditions, "
                         "archive = observed/reanalysis")
    ap.add_argument("--refresh", action="store_true", help="force re-download of nflverse data")
    a = ap.parse_args()
    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", 30)

    stats, sched, sched_all = load_data(a.season, a.refresh)
    ctx = long_schedule(sched)
    per_game, pre_avg, pre_rank, avg_through = defense_tables(stats)
    q_all = qb_games(stats)
    mine = find_player(q_all, a.player)
    name, team = mine["player_display_name"].iloc[0], mine.sort_values("week")["team"].iloc[-1]

    log, full = game_log(mine, ctx, pre_rank, pre_avg, a.games, a.weather, a.wx_source)
    print(f"\n=== {name} ({team}): last {a.games} games ({a.season}) ===")
    print(log.to_string(index=False))
    print("* opponent rank / yds-per-game are as of BEFORE that game (1 = fewest allowed)")
    if not a.weather:
        outdoor = sched[~sched["roof"].isin(["dome", "closed"])]
        miss = int(outdoor["temp"].isna().sum())
        if miss:
            print(f"! nflverse is missing temp/wind for {miss} of {len(outdoor)} outdoor games "
                  f"this season; rerun with --weather.")
    print(f"\nSeason: {len(mine)} games, {mine['passing_yards'].mean():.1f} yds/g, "
          f"sd {mine['passing_yards'].std():.1f}, "
          f"last {a.games} avg {mine['passing_yards'].tail(a.games).mean():.1f}, "
          f"att/g {mine['attempts'].mean():.1f}, Y/A {mine['ypa'].mean():.2f}")

    # ---- next game -------------------------------------------------------- #
    ng = next_game(sched_all, team)
    opp = a.opp
    if ng is not None:
        home = ng["home_team"] == team
        ng_opp = ng["away_team"] if home else ng["home_team"]
        opp = opp or ng_opp
        spread = ng["spread_line"] if home else -ng["spread_line"]
        print(f"\n=== Next game: week {ng['week']} {'vs' if home else '@'} {ng_opp}, "
              f"{ng['gameday']} {ng['gametime']} ET ===")
        spread_txt = f"{spread:+.1f}" if pd.notna(spread) else "n/a"
        print(f"  roof: {ng['roof']}   spread ({team}): {spread_txt}   total: {ng['total_line']}")
        if a.weather:
            stadium = ng["home_team"] if ng["location"] != "Neutral" else None
            w = game_weather(stadium, ng["gameday"], ng["gametime"], ng["roof"], "auto")
            if str(w["source"]).startswith(("error", "forecast not", "no stadium")):
                print(f"  weather: {w['source']}")
            elif w["indoors"]:
                print("  weather: indoors")
            else:
                print(f"  forecast: {w['temp_f']}F (feels {w['feels_f']}F), wind {w['wind_mph']} mph, "
                      f"gusts up to {w['gust_mph']} mph, precip {w['precip_in']} in "
                      f"(kickoff + 3 hours, Open-Meteo)")
    else:
        opp = opp or full.sort_values("week")["opp"].iloc[-1]
        print("\n(no upcoming game found in the schedule; using most recent opponent)")

    table, summ = defense_profile(opp, q_all, avg_through, pre_rank)
    print(f"\n=== {opp} pass defense: who they let do it ===")
    print(table.to_string(index=False))
    for k, v in summ.items():
        print(f"  {k}: {v}")
    print("  (diff = yards that game minus the QB's season average in his other games)")

    if a.threshold is not None:
        mu, sd, p = naive_p_above(mine["passing_yards"], a.threshold)
        print(f"\n=== Naive baseline for threshold {a.threshold} ===")
        print(f"  season mean {mu:.1f}, sd {sd:.1f} -> P(above) ~ {p:.0%}")
        print("  Ignores opponent, weather, and game script. A real model must beat this.")
    if a.weather:
        print("\nWeather data by Open-Meteo.com")


if __name__ == "__main__":
    main()