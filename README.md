# QB Yard Predict

Tests whether a defense's pass ranking, game-time weather, game context, and a quarterback's recent form help predict his passing yards in an NFL game.

**Short answer:** mostly no. A model using all of them misses by about 58 yards a game on average, only about 2 yards better than simply using the quarterback's career average. Defense ranking and recent form added almost nothing. Only game context (point spread and total) helped across all games, and gusty weather helped in the rare games where it occurred. Python 3.12, free data (nflverse and Open-Meteo).

## Results
Walk-forward backtest (each prediction uses only games played before it, as it would have been in real time) over every QB game from 2023 through Week 16 of 2026 (2,015 games), trained on data back to 2021. "Average miss" is the average gap between predicted and actual passing yards (lower is better). Rerunning later includes newer games, so the figures shift slightly; the full output from this run is in [`docs/sample_output.txt`](docs/sample_output.txt).

| Method | Average miss (yards) |
| --- | --- |
| Career average (baseline) | 59.8 |
| Last 5 games only | 62.9 |
| Career average + last 5 | 58.9 |
| + opponent pass defense (rank, yards allowed) | 58.7-58.8 (no real gain) |
| + game script (spread, total, home/away) = full model | 57.8 |

- The model cannot predict individual stat lines: it misses by about 58 yards on average (about 72 by root-mean-square error, which penalizes big misses more).
- Defense ranking and recent form added almost nothing.
- Game script (the pre-game point spread and scoring total) was the only input with a clear gain across all games.
- Wind matters only in rare, gusty games; see below.

### Wind and gusts
Weather came from Open-Meteo for every outdoor game at a team's home stadium since 2021 (`backfill_weather.py`; indoor and neutral-site games are excluded). These figures come from `python3 qbpredict.py --om-compare` (output in [`docs/om_compare_output.txt`](docs/om_compare_output.txt)). In the 155 games with gusts of 25+ mph (about 9% of games), a model with no weather input was about 19 yards too high on average. Adding gusts removed that bias.

| Games with gusts of 25+ mph (n=155) | Average miss | Average error (actual - predicted) |
| --- | --- | --- |
| No weather input | 62.8 | -18.8 (too high) |
| + nflverse recorded wind | 60.7 | -11.2 |
| + Open-Meteo wind | 60.4 | -8.9 |
| + Open-Meteo gusts above 20 mph | 59.2 | +1.6 |

- Gusts cut the average miss by about 3.7 yards in those games (95% confidence interval -7.1 to -0.2).
- Across all games the gain is only about 0.3 yards and is not distinguishable from luck.
- The 20 mph cutoff was one of three tried (15, 20, 25); all three performed about the same, so it is not a carefully tuned value.

### Case studies
Five quarterbacks, chosen by hand rather than at random (so not representative of all QBs), were also examined one at a time. They are a subset of the 2,015 games above, not a separate dataset.

| QB | Games | Career avg | Last 5 | Career + last 5 | Full model | Gain vs career avg |
| --- | --- | --- | --- | --- | --- | --- |
| Josh Allen | 64 | 56.7 | 64.4 | 57.0 | 57.6 | -1.0 |
| Patrick Mahomes | 61 | 53.3 | 55.6 | 49.6 | 47.2 | +6.1 |
| Jordan Love | 60 | 57.1 | 58.1 | 56.8 | 55.5 | +1.7 |
| Joe Burrow | 50 | 71.6 | 79.9 | 71.4 | 70.0 | +1.6 |
| Jared Goff | 66 | 52.7 | 56.5 | 56.6 | 50.7 | +2.0 |
| **Average of the 5** | 301 | **58.3** | **62.9** | **58.3** | **56.2** | **+2.1** |

Pooled over their 301 games the gain is +2.1 yards (95% confidence interval roughly +0.2 to +4.0). Mahomes drives most of it: without him the four-QB average gain is +1.1 yards, and the 95% interval for those four (-0.8 to +2.9) includes zero, so luck could explain it. Last 5 games alone did worse than the career average for every one of the five.

## How it works
- `qbpredict.py`: builds features that were known before kickoff, fits a ridge regression, and backtests week by week using only earlier games.
- `backfill_weather.py`: one-time download of Open-Meteo weather (wind, gusts, temperature) for every past game into `data/weather_cache.csv`.
- `wind_compare.py`: sanity check that Open-Meteo wind agrees with nflverse's recorded wind (correlation about 0.8 on a 30-game sample).
- `qbyards.py`: report tool showing a QB's last games, his next opponent, and what that defense allowed to other QBs. Spreads are shown from the QB's team's point of view: positive means that team is favored. With `--weather` it pulls the game-time forecast from Open-Meteo.

## How to run
    python3 -m venv .venv && source .venv/bin/activate
    pip install -r requirements.txt

    python3 backfill_weather.py               # optional: the cache is included; this refreshes it (about 20 minutes from scratch)
    python3 qbpredict.py                      # full backtest + wind check
    python3 qbpredict.py --om-compare         # nflverse vs Open-Meteo wind and gusts
    python3 qbpredict.py --cases "Josh Allen,Patrick Mahomes,Jordan Love,Joe Burrow,Jared Goff"
    python3 qbyards.py --player "Patrick Mahomes" --weather
    python3 qbpredict.py --player "Patrick Mahomes" --threshold 234.5 --gust 30

| Option | What it does |
| --- | --- |
| `--player NAME` | Projects that QB's passing yards in his next scheduled game |
| `--threshold YARDS` | With `--player`: the probability that his passing yards exceed this number |
| `--gust MPH` | With `--player`: the expected wind gusts at kickoff (shown by `qbyards.py --weather`); lowers the projection in strong gusts |
| `--cases "A,B,C"` | Per-QB results for the named QBs, plus their average |
| `--om-compare` | Walk-forward comparison of nflverse wind vs Open-Meteo wind and gusts |
| `--refresh` | Re-download the nflverse data instead of using the local cache |

## Wind data
- **nflverse:** recorded stadium wind for past games. Missing for many 2026 games, and it has no gust values. Used for the wind check and as a comparison.
- **Open-Meteo:** hourly wind speed and gusts, with a live forecast, a historical-forecast archive, and an observed-weather archive. Used for the backfill, the gust model, and the report tool.
- **Considered next:** Iowa Environmental Mesonet airport observations (measured wind and gusts, free) as a cross-check on the Open-Meteo values.

## Limitations
- Open-Meteo's historical-forecast archive is its best estimate of past conditions, not the forecast you would have seen days before the game. A real forecast made days ahead is noisier, so gusts should be checked again near kickoff. Open-Meteo's Previous Runs API (forecasts at a fixed lead time) would be a closer match.
- Open-Meteo wind is gridded model data, not a stadium sensor. It reads about 2-3 mph below nflverse's recorded wind.
- The gust result rests on 155 gusty games, so its confidence interval is wide.
- No injuries, depth charts, or play-calling data. Passing yards only; data from 2021, tested on 2023-2026.
- Opponent defense features were tested individually and with game script; none added a measurable gain.

## Credits
nflverse data via nflreadpy. Weather data by Open-Meteo.com (CC BY 4.0).
Educational project; not advice of any kind.
Built with AI assistance (Claude). I came up with the question, ran every backtest and weather download myself, and checked the results, including comparing Open-Meteo's weather for a game against AccuWeather. Claude helped write the code, which I read through and can explain.