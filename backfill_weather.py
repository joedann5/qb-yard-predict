"""
backfill_weather.py - one-time job: download Open-Meteo weather for every past NFL game.

Each result is saved to data/weather_cache.csv (the same cache qbyards.py uses), so it is
safe to stop with Ctrl+C and rerun: finished games are skipped instantly and games that
failed are retried.

Needs qbyards.py in the same folder (it uses game_weather from there) and internet.
Roughly 1,100 outdoor games from 2021-2026 means about 1,100 calls, well inside Open-Meteo's
free daily limit for non-commercial use.

Usage:
  python3 backfill_weather.py                   # 2021 through 2026
  python3 backfill_weather.py --from 2025       # just 2025 onward (good first test)
  python3 backfill_weather.py --source archive  # observed-weather archive instead

Weather data by Open-Meteo.com
"""
import argparse
import time

import nflreadpy as nfl
import pandas as pd

import qbyards
from qbyards import game_weather

MAX_IN_A_ROW = 10  # stop if this many calls fail back to back (probably no internet)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--from", dest="first", type=int, default=2021)
    ap.add_argument("--to", dest="last", type=int, default=2026)
    ap.add_argument("--source", default="past_forecast", choices=["past_forecast", "archive"],
                    help="past_forecast = the forecast as it was issued (default)")
    a = ap.parse_args()

    counts, errors = {}, []
    in_a_row = 0
    start = time.time()
    stopped_early = False

    for yr in range(a.first, a.last + 1):
        sched = nfl.load_schedules([yr]).to_pandas()
        sched = sched[(sched["game_type"] == "REG") & sched["home_score"].notna()]
        print(f"--- {yr}: {len(sched)} games played ---")
        for i, g in enumerate(sched.itertuples(), 1):
            stadium = None if g.location == "Neutral" else g.home_team
            w = game_weather(stadium, g.gameday, g.gametime, g.roof, a.source)
            src = str(w["source"])
            key = "error" if src.startswith("error") else src
            counts[key] = counts.get(key, 0) + 1
            if key == "error":
                errors.append(f"{g.gameday} {g.away_team}@{g.home_team}: {src}")
                in_a_row += 1
                if in_a_row >= MAX_IN_A_ROW:
                    print(f"\n{MAX_IN_A_ROW} failures in a row - stopping. Check your internet "
                          f"connection, then rerun (finished games are kept).")
                    stopped_early = True
                    break
            elif key not in ("indoors", src if src.startswith("no stadium") else None):
                in_a_row = 0   # a real download worked (indoor/neutral games don't count)
            if i % 50 == 0:
                print(f"  {yr}: {i}/{len(sched)} games  ({time.time() - start:.0f}s elapsed)")
        if stopped_early:
            break

    print(f"\n=== Done in {time.time() - start:.0f}s ===")
    for k, v in sorted(counts.items()):
        label = {"indoors": "indoor games (no call needed)",
                 "past_forecast": "weather saved from the past-forecast archive",
                 "archive": "weather saved from the observed archive",
                 "forecast": "from the live forecast",
                 "error": "FAILED (will be retried next run)"}.get(k, k)
        print(f"  {v:5d}  {label}")
    for e in errors[:5]:
        print(f"  ! {e}")
    if len(errors) > 5:
        print(f"  ... and {len(errors) - 5} more failures")
    cache = qbyards.CACHE_FILE
    if cache.exists():
        print(f"\nCache: {len(pd.read_csv(cache))} games in {cache}")
    print("Weather data by Open-Meteo.com")


if __name__ == "__main__":
    main()