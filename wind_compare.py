"""
wind_compare.py - sanity check: does Open-Meteo wind agree with nflverse's recorded wind?

For one past season it pulls two groups of outdoor games:
  - "windy": games where nflverse recorded strong wind (default 15+ mph)
  - "other": a random sample of the remaining outdoor games
and prints nflverse wind next to Open-Meteo's average wind and gusts for each game.

Needs qbyards.py in the same folder (it uses game_weather from there) and internet.
Results are cached in data/weather_cache.csv, so rerunning is fast.

Usage:
  python3 wind_compare.py
  python3 wind_compare.py --season 2025 --n 20 --source archive

Weather data by Open-Meteo.com
"""
import argparse

import nflreadpy as nfl
import pandas as pd

from qbyards import game_weather


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--season", type=int, default=2025,
                    help="use a season where nflverse wind is nearly complete (2026 is not)")
    ap.add_argument("--n", type=int, default=15, help="games per group")
    ap.add_argument("--windy", type=float, default=15.0, help="mph that counts as windy")
    ap.add_argument("--source", default="past_forecast", choices=["past_forecast", "archive"],
                    help="past_forecast = what the model backfill would use")
    a = ap.parse_args()

    sched = nfl.load_schedules([a.season]).to_pandas()
    sched = sched[(sched["game_type"] == "REG") & sched["home_score"].notna()
                  & ~sched["roof"].isin(["dome", "closed"])
                  & sched["wind"].notna() & (sched["location"] != "Neutral")]
    windy = sched[sched["wind"] >= a.windy].sort_values("wind", ascending=False).head(a.n)
    other = sched[sched["wind"] < a.windy]
    other = other.sample(n=min(a.n, len(other)), random_state=0)
    print(f"{a.season}: {len(windy)} windy games (>= {a.windy:g} mph), {len(other)} other outdoor games, "
          f"source = {a.source}\n")

    rows, errors = [], set()
    for group, df in (("windy", windy), ("other", other)):
        for g in df.itertuples():
            w = game_weather(g.home_team, g.gameday, g.gametime, g.roof, a.source)
            if str(w["source"]).startswith("error"):
                errors.add(w["source"])
                continue
            rows.append({"group": group, "game": f"{g.gameday} {g.away_team}@{g.home_team}",
                         "nflverse": g.wind, "om_wind": w["wind_mph"], "om_gust": w["gust_mph"]})
    for e in errors:
        print(f"! {e}")
    if not rows:
        raise SystemExit("No weather came back. Check your internet connection and try again.")

    t = pd.DataFrame(rows)
    t["om_minus_nflverse"] = t["om_wind"] - t["nflverse"]
    print(t.round(1).to_string(index=False))

    print("\n=== Averages (mph) ===")
    print(t.groupby("group")[["nflverse", "om_wind", "om_gust"]].mean().round(1).to_string())
    print(f"\nAll {len(t)} games: correlation nflverse vs Open-Meteo wind  = {t['nflverse'].corr(t['om_wind']):.2f}")
    print(f"All {len(t)} games: correlation nflverse vs Open-Meteo gusts = {t['nflverse'].corr(t['om_gust']):.2f}")
    print("(1.0 = move together perfectly, 0 = unrelated.)")
    print("\nHow to read it: if Open-Meteo wind runs well below nflverse on the windy games but the")
    print("gusts are close, gusts are the better feature to use. If neither tracks nflverse,")
    print("Open-Meteo is not a good stand-in for stadium wind. Weather data by Open-Meteo.com")


if __name__ == "__main__":
    main()