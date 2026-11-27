# Data

Nothing is committed here. `python scripts/build_dataset.py` downloads two CSVs into `raw/`
and writes the processed tables into `processed/`.

Source: ball-by-ball IPL data from [Cricsheet](https://cricsheet.org), via the CSV conversion in
[ritesh-ojha/IPL-DATASET](https://github.com/ritesh-ojha/IPL-DATASET). The download is pinned to
commit `5c638d9` (see `src/iplwp/config.py`) so results are reproducible. It covers IPL 2008 to 2026,
1,243 matches.

## What gets dropped

Only "normal" chases are used for the model (1,177 of 1,243 matches):

| reason | matches |
|---|---|
| tie (super over) | 16 |
| no result | 9 |
| rain-affected / DLS (first innings cut short, or result doesn't match the scores) | 41 |

The dataset has no revised-target column, so DLS games are found indirectly: a match is kept only
if the first innings was 20 overs or all out, and the chasing side won exactly when it passed the
first-innings total.

Ties and no-results still count for Elo (ties as half a win). Super-over deliveries are dropped.

## Cleaning notes

- Franchise renames merged: Delhi Daredevils -> Delhi Capitals, Kings XI Punjab -> Punjab Kings,
  Royal Challengers Bangalore -> Bengaluru, Rising Pune Supergiants -> Supergiant.
  Deccan Chargers and Sunrisers Hyderabad are kept separate (different franchises).
- Venue names: city suffix stripped, renamed grounds merged (Feroz Shah Kotla -> Arun Jaitley Stadium,
  Sardar Patel Stadium -> Narendra Modi Stadium, etc.). 60 raw names -> about 40 grounds.
- Wides and no-balls don't use up a ball. "Retired hurt" isn't counted as a wicket.
