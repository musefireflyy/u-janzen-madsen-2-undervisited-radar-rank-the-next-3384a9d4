# Undervisited Radar: Rank the Next Roblox Breakout

A forecaster that reads one Roblox snapshot JSON and writes the eligible games
(under 25,000 total visits) most likely to pass 100,000 visits within 30 days,
likeliest first (at most 10 picks).

## Run

```sh
node main.ts            # reads /input/<id>.in, writes /output/<id>.out
node main.ts in.json out.json   # explicit paths
```

Node.js 22+, no dependencies, no network. Deterministic: the same input always
produces the same bytes. Runs in ~0.3 s per snapshot (cap is 2 s).

## Method

Fitted offline on the kit's 12 public practice snapshots and validated with
leave-one-snapshot-out cross-validation: **12/12 practice snapshots pass at the
0.4 bar** (dev phase: 13/13 cases pass, 100/100 points, including the brief's
example).

1. **Week-kind gate.** The platform's drift is measured from the log-slope of
   total daily visits (all games, and established games with ≥ 25,000 visits).
   In the practice data every no-breakout week had platform slope < 0.01 **and**
   established slope < −0.005, while every breakout week had platform slope
   ≥ 0.017. A week that looks dead on both gets an empty list — the only
   passing answer when nothing breaks out.
2. **Per-game forecaster.** A gradient-boosted regression (500 depth-3 trees,
   scikit-learn `HistGradientBoostingRegressor`, learning rate 0.04) predicts
   log1p of each game's average daily visits over the 30 days after the
   snapshot, from 38 features: recent level (last day / last 3 / last 7 days),
   log-linear growth slopes over 14 / 7 / 3 days and over nonzero days only,
   growth ratios, distance to the 100,000 bar (required rate vs recent rate),
   favorites share, session length, age, spike/noise shape, and the two
   week-drift features. The fitted trees ship in `weights.json` (baseline +
   flat per-tree node arrays, one JSON line).
3. **Selection.** Predicted 30-day total = visits + 30 × expm1(predicted log
   rate). Games with a predicted total ≥ 55,000 are ranked by predicted total
   and the top 10 are listed. The 55,000 cutoff sits in the middle of the
   50k–60k plateau that passed 12/12 in validation.

## Why this works

A breakout needs sustained growth, not a single spike: the median breakout was
growing at ~0.20 log-points/day with a favorites share and session length above
the pack, while spike games fade within days. The regression predicts the
future daily rate directly, which handles both steady growers (high current
rate, moderate growth) and fresh launches (few days of history, steep slope).
The threshold keeps quiet-week lists short, which the DCG score rewards, and
the week gate keeps dead weeks empty.

## Files

- `main.ts` — the program (entrypoint).
- `weights.json` — fitted gradient-boosted trees (data, not code).
- `LICENSE` — MIT.

[![make.fun · u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/c/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/musefireflyy/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/rank.svg)](https://make.fun/c/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/musefireflyy/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/reward.svg)](https://make.fun/c/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
