// Undervisited Radar: Rank the Next Roblox Breakout
//
// Forecaster for make.fun competition u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.
// Reads one snapshot JSON from /input/<id>.in and writes a ranked list of at most 10
// eligible game ids (visits < 25,000) to /output/<id>.out.
//
// Method (fitted offline on the 12 public practice snapshots, leave-one-snapshot-out
// validated at 12/12 passes at the 0.4 bar):
//   1. Week-kind gate: measure the platform's drift from the log-slope of total daily
//      visits (all games, and established games with >= 25,000 visits). In the practice
//      data every no-breakout week had platform slope < 0.01 AND established slope
//      < -0.005, while every breakout week had platform slope >= 0.017. A week that
//      looks dead in both gets an empty list, which is the only passing answer there.
//   2. Per-game forecaster: a gradient-boosted regression (500 depth-3 trees, fitted
//      with scikit-learn HistGradientBoostingRegressor on all 12 practice snapshots)
//      predicts log1p of each game's average daily visits over the 30 days after the
//      snapshot, from 38 features: recent level (last day / last 3 / last 7), log-linear
//      growth slopes over 14 / 7 / 3 days and over nonzero days only, growth ratios,
//      distance to the 100k bar (need vs recent rate), favorites share, session length,
//      age, spike/noise shape, and the two week-drift features. The trees ship in
//      weights.json (single-line JSON: baseline + flat per-tree node arrays).
//   3. Predicted 30-day total = visits + 30 * expm1(predicted log rate). Keep games
//      whose predicted total is at least 55,000 (the middle of the 50k-60k plateau
//      that passed 12/12 in validation), rank them by predicted total, take the top 10.
//
// Deterministic: no randomness, no network, no wall-clock use. Runs in well under
// the 2-second cap (a few hundred games x 500 tiny trees).

import { readdirSync, readFileSync, writeFileSync, mkdirSync, existsSync } from 'node:fs';
import { join, dirname, basename } from 'node:path';
import { fileURLToPath } from 'node:url';

const THRESHOLD = 55000; // predicted 30-day total needed to list a game
const TARGET = 100000; // breakout bar
const HORIZON_DAYS = 30;
const ELIGIBLE_VISITS = 25000;

type Game = {
  id: string;
  visits: number;
  favorites: number;
  avg_session_min: number;
  days_since_release: number;
  daily_visits: number[];
};

// ---------- small numeric helpers ----------

function log1p(x: number): number {
  return Math.log1p(x);
}

function sum(xs: number[]): number {
  let s = 0;
  for (const v of xs) s += v;
  return s;
}

function mean(xs: number[]): number {
  return xs.length === 0 ? 0 : sum(xs) / xs.length;
}

function median(xs: number[]): number {
  if (xs.length === 0) return 0;
  const s = [...xs].sort((a, b) => a - b);
  const m = Math.floor(s.length / 2);
  return s.length % 2 === 1 ? s[m] : (s[m - 1] + s[m]) / 2;
}

function popStd(xs: number[]): number {
  if (xs.length === 0) return 0;
  const mu = mean(xs);
  let acc = 0;
  for (const v of xs) acc += (v - mu) * (v - mu);
  return Math.sqrt(acc / xs.length);
}

// Least-squares slope of log(max(v, 1)) against day index 0..n-1.
function logSlope(arr: number[]): number {
  const n = arr.length;
  if (n < 2) return 0;
  let sx = 0;
  let sy = 0;
  for (let i = 0; i < n; i++) {
    sx += i;
    sy += Math.log(Math.max(arr[i], 1));
  }
  const mx = sx / n;
  const my = sy / n;
  let num = 0;
  let den = 0;
  for (let i = 0; i < n; i++) {
    const dx = i - mx;
    num += dx * (Math.log(Math.max(arr[i], 1)) - my);
    den += dx * dx;
  }
  return den === 0 ? 0 : num / den;
}

// Log-slope of the platform's total daily visits over the window.
function platformSlope(totals: number[]): number {
  return logSlope(totals.map((t) => Math.max(t, 1)));
}

// ---------- features ----------
// The 38 features, in exactly the order the fitted trees expect.
function gameFeatures(g: Game, week: { platform: number; established: number }): number[] {
  const d = g.daily_visits;
  const n = d.length;
  const last = n > 0 ? d[n - 1] : 0;
  const last3 = sum(d.slice(Math.max(0, n - 3))) / 3;
  const last7 = sum(d.slice(Math.max(0, n - 7))) / 7;
  const first7 = sum(d.slice(0, 7)) / 7;
  const prev3 = sum(d.slice(Math.max(0, n - 6), Math.max(0, n - 3))) / 3;
  const prev7 = sum(d.slice(Math.max(0, n - 14), Math.max(0, n - 7))) / 7;
  const need = (TARGET - g.visits) / HORIZON_DAYS;

  const nzIdx: number[] = [];
  for (let i = 0; i < n; i++) if (d[i] > 0) nzIdx.push(i);
  const nzVals = nzIdx.map((i) => d[i]);
  const slopeNz = nzVals.length >= 3 ? logSlope(nzVals) : 0;

  const med = median(d);
  const sd7 = popStd(d.slice(Math.max(0, n - 7)));
  const maxD = n > 0 ? Math.max(...d) : 0;
  const total = sum(d);
  const dMinus2 = n >= 2 ? d[n - 2] : 0;
  const dMinus3 = n >= 3 ? d[n - 3] : 0;

  return [
    log1p(g.visits),
    log1p(last),
    log1p(last3),
    log1p(last7),
    log1p(first7),
    log1p(prev3),
    log1p(prev7),
    logSlope(d),
    logSlope(d.slice(Math.max(0, n - 7))),
    slopeNz,
    logSlope(d.slice(Math.max(0, n - 3))),
    last7 / Math.max(1, first7),
    last3 / Math.max(1, last7),
    last3 / Math.max(1, prev3),
    last7 / Math.max(1, prev7),
    last3 / Math.max(1, need),
    last7 / Math.max(1, need),
    last / Math.max(1, need),
    (TARGET - g.visits) / Math.max(1, last3),
    g.visits / TARGET,
    g.favorites / Math.max(1, g.visits),
    log1p(g.favorites),
    g.avg_session_min,
    log1p(g.days_since_release),
    g.days_since_release <= 7 ? 1 : 0,
    g.days_since_release <= 3 ? 1 : 0,
    maxD / Math.max(1, med),
    sd7 / Math.max(1, last7),
    nzIdx.length,
    nzIdx.length > 0 ? nzIdx[0] : n,
    log1p(total),
    last / Math.max(1, last3),
    dMinus2 > 0 ? last / dMinus2 : 1,
    dMinus3 > 0 ? dMinus2 / dMinus3 : 1,
    sum(d.slice(Math.max(0, n - 3))) / Math.max(1, total),
    n > 0 ? d.indexOf(maxD) : 0,
    week.platform,
    week.established,
  ];
}

// ---------- model ----------
// weights.json: {"b": baseline, "t": [flat tree arrays]}. Each tree is a flat array
// of per-node quintuples [feature, threshold, left, right, value]; a node with
// left == 0 && right == 0 is a leaf. Traversal goes left when x[f] <= threshold.
type Weights = { b: number; t: number[][] };

function loadWeights(): Weights {
  const here = dirname(fileURLToPath(import.meta.url));
  const candidates = [join(here, 'weights.json'), join(process.cwd(), 'weights.json')];
  for (const p of candidates) {
    if (existsSync(p)) return JSON.parse(readFileSync(p, 'utf8')) as Weights;
  }
  throw new Error('weights.json not found next to main.ts');
}

function predict(weights: Weights, x: number[]): number {
  let total = weights.b;
  for (const flat of weights.t) {
    let i = 0;
    for (;;) {
      const o = i * 5;
      const left = flat[o + 2];
      const right = flat[o + 3];
      if (left === 0 && right === 0) {
        total += flat[o + 4];
        break;
      }
      i = x[flat[o]] <= flat[o + 1] ? left : right;
    }
  }
  return total;
}

// ---------- main ----------

function main(): void {
  // Input/output paths: explicit argv wins, else the mounted /input + /output dirs.
  let inPath = process.argv[2];
  let outPath = process.argv[3];
  if (!inPath || !outPath) {
    const inDir = existsSync('/input') ? '/input' : join(process.cwd(), 'input');
    const files = readdirSync(inDir).filter((f) => f.endsWith('.in')).sort();
    if (files.length === 0) throw new Error(`no .in file found in ${inDir}`);
    inPath = join(inDir, files[0]);
    const outDir = existsSync('/output') ? '/output' : join(process.cwd(), 'output');
    mkdirSync(outDir, { recursive: true });
    outPath = join(outDir, basename(files[0]).replace(/\.in$/, '.out'));
  }

  const snapshot = JSON.parse(readFileSync(inPath, 'utf8')) as { games: Game[] };
  const games = Array.isArray(snapshot.games) ? snapshot.games : [];

  // Week-kind drift: log-slope of total daily visits, all games and established only.
  const width = games.reduce((m, g) => Math.max(m, g.daily_visits.length), 0);
  const totals = new Array<number>(width).fill(0);
  const estTotals = new Array<number>(width).fill(0);
  for (const g of games) {
    for (let t = 0; t < g.daily_visits.length; t++) {
      totals[t] += g.daily_visits[t];
      if (g.visits >= ELIGIBLE_VISITS) estTotals[t] += g.daily_visits[t];
    }
  }
  const hasEstablished = games.some((g) => g.visits >= ELIGIBLE_VISITS);
  const week = {
    platform: platformSlope(totals),
    established: hasEstablished ? platformSlope(estTotals) : 0,
  };

  let ranked: string[] = [];

  // Dead-week gate: a week this flat and fading produced no breakouts in any
  // practice snapshot, while every breakout week was clearly above both bars.
  const deadWeek = week.platform < 0.01 && week.established < -0.005;
  if (!deadWeek) {
    try {
      const weights = loadWeights();
      const scored: { id: string; predOut: number }[] = [];
      for (const g of games) {
        if (!(g.visits < ELIGIBLE_VISITS)) continue;
        const feats = gameFeatures(g, week);
        const futureDaily = Math.expm1(predict(weights, feats));
        const predOut = g.visits + HORIZON_DAYS * futureDaily;
        if (predOut >= THRESHOLD) scored.push({ id: String(g.id), predOut });
      }
      scored.sort((a, b) => b.predOut - a.predOut || (a.id < b.id ? -1 : a.id > b.id ? 1 : 0));
      ranked = scored.slice(0, 10).map((s) => s.id);
    } catch {
      // The model file is unreadable or a game record is malformed: never crash
      // the run (a crash loses the case outright). Fall back to ranking eligible
      // games by their recent daily volume, likeliest first.
      const byVolume = games
        .filter((g) => g.visits < ELIGIBLE_VISITS)
        .map((g) => ({ id: String(g.id), v: mean(g.daily_visits.slice(-3)) }))
        .sort((a, b) => b.v - a.v || (a.id < b.id ? -1 : a.id > b.id ? 1 : 0));
      ranked = byVolume.slice(0, 10).map((s) => s.id);
    }
  }

  writeFileSync(outPath, JSON.stringify({ ranked }) + '\n', 'utf8');
}

main();
