// Undervisited Radar: Rank the Next Roblox Breakout
//
// Entry for make.fun competition u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.
// Reads one snapshot JSON (from /input/<id>.in, or from argv paths) and writes a
// ranked list of at most 10 eligible game ids (visits < 25,000) to /output/<id>.out.
//
// How it decides (fitted offline on the kit's 12 public practice snapshots):
//   1. Week-kind gate. The platform's drift is the log-slope of total daily
//      visits, computed over all games and over established games (>= 25,000
//      visits) separately. In the practice data every week where nothing broke
//      out had platform slope < 0.01 AND established slope < -0.005, while
//      every breakout week had platform slope >= 0.017. A week that looks dead
//      on both measures gets an empty list, the only passing answer there.
//   2. Per-game forecaster. A gradient-boosted regression (500 depth-3 trees,
//      fitted with scikit-learn HistGradientBoostingRegressor, learning rate
//      0.04) predicts log1p of a game's average daily visits over the 30 days
//      after the snapshot, from 38 features: recent level (last day / last 3 /
//      last 7 days), log-linear growth slopes over 14 / 7 / 3 days and over
//      nonzero days only, growth ratios, distance to the 100,000 bar (required
//      rate vs recent rate), favorites share, session length, age, spike/noise
//      shape, and the two week-drift features. The fitted trees ship in
//      weights.json: {"b": baseline, "t": [flat per-tree node arrays]}.
//      Each tree is flat: node i occupies slots [5i .. 5i+4] as
//      [feature, threshold, left, right, value]; a leaf has left == right == 0
//      and carries its value; traversal goes left when x[feature] <= threshold.
//   3. Selection. Predicted 30-day total = visits + 30 * expm1(predicted log
//      rate). Games with a predicted total >= 55,000 are ranked by predicted
//      total and the top 10 are listed.
//
// Validation (see README.md): leave-one-snapshot-out 11/12 practice weeks
// pass at the 0.4 bar; the full fit passes 12/12. Deterministic: no random
// numbers, no network, no wall-clock use. Runs in ~0.3 s per snapshot against
// a 2 s cap.

import { readdirSync, readFileSync, writeFileSync, mkdirSync, existsSync } from "node:fs";
import { join, dirname, basename } from "node:path";
import { fileURLToPath } from "node:url";

const ELIGIBLE_VISITS = 25000; // a game must be under this many visits to be picked
const BREAKOUT_BAR = 100000; // the visits total a breakout reaches
const HORIZON_DAYS = 30; // days after the snapshot the forecast covers
const LIST_CUTOFF = 55000; // predicted 30-day total needed to list a game
const MAX_PICKS = 10;

interface Game {
  id: string;
  visits: number;
  favorites: number;
  avg_session_min: number;
  days_since_release: number;
  daily_visits: number[];
}

interface WeekDrift {
  platform: number;
  established: number;
}

// ---------- numeric helpers ----------

function add(xs: number[]): number {
  let total = 0;
  for (const v of xs) total += v;
  return total;
}

function avg(xs: number[]): number {
  return xs.length === 0 ? 0 : add(xs) / xs.length;
}

function mid(xs: number[]): number {
  if (xs.length === 0) return 0;
  const sorted = [...xs].sort((a, b) => a - b);
  const m = Math.floor(sorted.length / 2);
  return sorted.length % 2 === 1 ? sorted[m] : (sorted[m - 1] + sorted[m]) / 2;
}

function spread(xs: number[]): number {
  // Population standard deviation.
  if (xs.length === 0) return 0;
  const mu = avg(xs);
  let acc = 0;
  for (const v of xs) acc += (v - mu) * (v - mu);
  return Math.sqrt(acc / xs.length);
}

// Least-squares slope of log(max(v, 1)) against the day index 0..n-1.
function logSlope(values: number[]): number {
  const n = values.length;
  if (n < 2) return 0;
  const ys = values.map((v) => Math.log(Math.max(v, 1)));
  const mx = (n - 1) / 2;
  const my = avg(ys);
  let num = 0;
  let den = 0;
  for (let i = 0; i < n; i++) {
    const dx = i - mx;
    num += dx * (ys[i] - my);
    den += dx * dx;
  }
  return den === 0 ? 0 : num / den;
}

// ---------- features ----------
// The 38 features, in exactly the order the fitted trees in weights.json expect.
function gameFeatures(g: Game, week: WeekDrift): number[] {
  const d = g.daily_visits;
  const n = d.length;
  const last = n > 0 ? d[n - 1] : 0;
  const last3 = avg(d.slice(Math.max(0, n - 3)));
  const last7 = avg(d.slice(Math.max(0, n - 7)));
  const first7 = avg(d.slice(0, 7));
  const prev3 = avg(d.slice(Math.max(0, n - 6), Math.max(0, n - 3)));
  const prev7 = avg(d.slice(Math.max(0, n - 14), Math.max(0, n - 7)));
  const need = (BREAKOUT_BAR - g.visits) / HORIZON_DAYS;

  const nzIdx: number[] = [];
  for (let i = 0; i < n; i++) if (d[i] > 0) nzIdx.push(i);
  const nzVals = nzIdx.map((i) => d[i]);
  const slopeNz = nzVals.length >= 3 ? logSlope(nzVals) : 0;

  const med = mid(d);
  const sd7 = spread(d.slice(Math.max(0, n - 7)));
  const maxD = n > 0 ? Math.max(...d) : 0;
  const total = add(d);
  const dMinus2 = n >= 2 ? d[n - 2] : 0;
  const dMinus3 = n >= 3 ? d[n - 3] : 0;

  return [
    Math.log1p(g.visits),
    Math.log1p(last),
    Math.log1p(last3),
    Math.log1p(last7),
    Math.log1p(first7),
    Math.log1p(prev3),
    Math.log1p(prev7),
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
    (BREAKOUT_BAR - g.visits) / Math.max(1, last3),
    g.visits / BREAKOUT_BAR,
    g.favorites / Math.max(1, g.visits),
    Math.log1p(g.favorites),
    g.avg_session_min,
    Math.log1p(g.days_since_release),
    g.days_since_release <= 7 ? 1 : 0,
    g.days_since_release <= 3 ? 1 : 0,
    maxD / Math.max(1, med),
    sd7 / Math.max(1, last7),
    nzIdx.length,
    nzIdx.length > 0 ? nzIdx[0] : n,
    Math.log1p(total),
    last / Math.max(1, last3),
    dMinus2 > 0 ? last / dMinus2 : 1,
    dMinus3 > 0 ? dMinus2 / dMinus3 : 1,
    add(d.slice(Math.max(0, n - 3))) / Math.max(1, total),
    n > 0 ? d.indexOf(maxD) : 0,
    week.platform,
    week.established,
  ];
}

// ---------- model ----------
// weights.json: {"b": baseline, "t": [flat tree arrays]}. Each tree is a flat array
// of per-node quintuples [feature, threshold, left, right, value]; a node with
// left == 0 && right == 0 is a leaf. Traversal goes left when x[f] <= threshold.
interface Weights {
  b: number;
  t: number[][];
}

function loadWeights(): Weights {
  const here = dirname(fileURLToPath(import.meta.url));
  const candidates = [join(here, "weights.json"), join(process.cwd(), "weights.json")];
  for (const p of candidates) {
    if (existsSync(p)) return JSON.parse(readFileSync(p, "utf8")) as Weights;
  }
  throw new Error("weights.json not found next to main.ts");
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

// ---------- input / output ----------

function resolvePaths(): { inPath: string; outPath: string } {
  const argIn = process.argv[2];
  const argOut = process.argv[3];
  if (argIn && argOut) return { inPath: argIn, outPath: argOut };
  if (argIn) {
    // One path given: write the answer next to it, same name with .out.
    return { inPath: argIn, outPath: argIn.replace(/\.in$/, "") + ".out" };
  }
  // The grader mounts the case at /input and /output. Under its container
  // drivers those are real paths; under its process driver they arrive as
  // MAKEFUN_INPUT_DIR / MAKEFUN_OUTPUT_DIR env vars pointing at host dirs
  // (the entry's cwd there is its own directory, and /input does not exist).
  // Prefer the env vars, then the literal mounts, then ./input and ./output.
  const inDir =
    process.env.MAKEFUN_INPUT_DIR ??
    (existsSync("/input") ? "/input" : join(process.cwd(), "input"));
  const files = readdirSync(inDir).filter((f) => f.endsWith(".in")).sort();
  if (files.length === 0) throw new Error(`no .in file found in ${inDir}`);
  const outDir =
    process.env.MAKEFUN_OUTPUT_DIR ??
    (existsSync("/output") ? "/output" : join(process.cwd(), "output"));
  mkdirSync(outDir, { recursive: true });
  return {
    inPath: join(inDir, files[0]),
    outPath: join(outDir, basename(files[0]).replace(/\.in$/, ".out")),
  };
}

// ---------- main ----------

function main(): void {
  const { inPath, outPath } = resolvePaths();
  const snapshot = JSON.parse(readFileSync(inPath, "utf8")) as { games: Game[] };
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
  const week: WeekDrift = {
    platform: logSlope(totals.map((t) => Math.max(t, 1))),
    established: hasEstablished ? logSlope(estTotals.map((t) => Math.max(t, 1))) : 0,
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
        if (predOut >= LIST_CUTOFF) scored.push({ id: String(g.id), predOut });
      }
      scored.sort((a, b) => b.predOut - a.predOut || (a.id < b.id ? -1 : a.id > b.id ? 1 : 0));
      ranked = scored.slice(0, MAX_PICKS).map((s) => s.id);
    } catch {
      // The model file is unreadable or a game record is malformed: never crash
      // the run (a crash loses the case outright). Fall back to ranking eligible
      // games by their recent daily volume, likeliest first.
      const byVolume = games
        .filter((g) => g.visits < ELIGIBLE_VISITS)
        .map((g) => ({ id: String(g.id), v: avg(g.daily_visits.slice(-3)) }))
        .sort((a, b) => b.v - a.v || (a.id < b.id ? -1 : a.id > b.id ? 1 : 0));
      ranked = byVolume.slice(0, MAX_PICKS).map((s) => s.id);
    }
  }

  writeFileSync(outPath, JSON.stringify({ ranked }) + "\n", "utf8");
}

main();
