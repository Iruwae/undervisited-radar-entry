// Undervisited Radar: drift-gated OLS log-multiplier forecaster.
// Reads one Roblox snapshot, ranks the eligible games most likely to
// pass 100,000 visits within 30 days. Pure stdlib, deterministic.
import { readFileSync, readdirSync, writeFileSync } from "node:fs";
import { join, basename } from "node:path";

type Weights = {
  features: string[];
  mu: number[];
  sd: number[];
  weights: number[];
  intercept: number;
  sigma: number;
};

type Game = {
  id: string;
  visits: number;
  favorites: number;
  avg_session_min: number;
  days_since_release: number;
  daily_visits: number[];
};

function loadWeights(): Weights {
  const botDir = process.env.MAKEFUN_BOT_DIR ?? "/bot";
  const tried: string[] = [join(botDir, "weights.json"), "./weights.json"];
  for (const p of tried) {
    try {
      return JSON.parse(readFileSync(p, "utf8")) as Weights;
    } catch {
      // try the next location
    }
  }
  throw new Error("weights.json not found in bot dir or cwd");
}

// Standard normal CDF via the Abramowitz-Stegun erf approximation.
function erf(x: number): number {
  const sign = x < 0 ? -1 : 1;
  const ax = Math.abs(x);
  const t = 1 / (1 + 0.3275911 * ax);
  const y =
    1 -
    (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t -
      0.284496736) *
      t +
      0.254829592) *
      t *
      Math.exp(-ax * ax);
  return sign * y;
}

function normCdf(z: number): number {
  return 0.5 * (1 + erf(z / Math.SQRT2));
}

// OLS slope of ln(v) against index t, over the nonzero entries only.
// `vals` are the (possibly winsorized) daily counts; `start` is the
// index offset used for t when the window is a slice of the series.
function logSlope(vals: number[], start: number): number {
  let n = 0;
  let st = 0;
  let sy = 0;
  let stt = 0;
  let sty = 0;
  for (let i = 0; i < vals.length; i++) {
    const v = vals[i];
    if (v <= 0) continue;
    const t = start + i;
    const y = Math.log(v);
    n += 1;
    st += t;
    sy += y;
    stt += t * t;
    sty += t * y;
  }
  if (n < 2) return 0;
  const den = n * stt - st * st;
  if (den === 0) return 0;
  return (n * sty - st * sy) / den;
}

function meanOf(vals: number[]): number {
  if (vals.length === 0) return 0;
  let s = 0;
  for (const v of vals) s += v;
  return s / vals.length;
}

// Week drift: mean platform daily visits over the last 3 days divided
// by the mean over the first 3 days, summed over all games.
function weekDrift(games: Game[]): number {
  let n = 0;
  for (const g of games) n = Math.max(n, g.daily_visits.length);
  if (n < 6) return 1.0;
  const days: number[] = new Array(n).fill(0);
  for (const g of games) {
    for (let j = 0; j < g.daily_visits.length; j++) {
      days[j] += g.daily_visits[j];
    }
  }
  const first3 = (days[0] + days[1] + days[2]) / 3;
  const last3 = (days[n - 3] + days[n - 2] + days[n - 1]) / 3;
  return last3 / Math.max(first3, 1);
}

// The 27 features of ANALYSIS.md section 6.4, in exact order.
function features(g: Game, drift: number): number[] {
  const d = g.daily_visits;
  const L = d.length;
  const last1 = L > 0 ? d[L - 1] : 0;
  const last3 = d.slice(Math.max(0, L - 3));
  const last7 = d.slice(Math.max(0, L - 7));
  const last3mean = meanOf(last3);
  const last7mean = meanOf(last7);
  let nz = 0;
  let maxD = 0;
  for (const v of d) {
    if (v > 0) nz += 1;
    if (v > maxD) maxD = v;
  }
  const visits = g.visits;
  const favr = visits === 0 ? 0 : g.favorites / visits;
  const sess = g.avg_session_min;
  const age = g.days_since_release;

  const slope14 = logSlope(d, 0);
  const slope7 = logSlope(last7, 0);

  // Winsorized slope: cap each count at 3x the upper median of the
  // nonzero counts, then fit the log slope on the capped series.
  const nzVals: number[] = [];
  for (const v of d) if (v > 0) nzVals.push(v);
  let slopeW = 0;
  if (nzVals.length > 0) {
    const sorted = [...nzVals].sort((a, b) => a - b);
    const med = sorted[Math.floor(sorted.length / 2)];
    const cap = 3 * med;
    const dw = d.map((v) => Math.min(v, cap));
    slopeW = logSlope(dw, 0);
  }

  // 3-day momentum: log growth from 3 days ago to today, per day.
  let mom3 = 0;
  if (L >= 3) {
    const last3nz = last3.filter((v) => v > 0);
    if (last3nz.length >= 2 && d[L - 3] > 0) {
      mom3 = Math.log(Math.max(last1, 1) / Math.max(d[L - 3], 1)) / 2;
    }
  }

  // Day-over-day consistency of the nonzero series.
  let consist = 0.5;
  const seq: number[] = [];
  for (const v of d) if (v > 0) seq.push(v);
  if (seq.length >= 3) {
    const a = seq.slice(Math.max(0, seq.length - 8), seq.length - 1);
    const b = seq.slice(Math.max(0, seq.length - 7));
    let inc = 0;
    for (let i = 0; i < b.length; i++) {
      if (a[i] !== undefined && b[i] > a[i]) inc += 1;
    }
    consist = inc / Math.max(a.length, 1);
  }

  const shrink = nz / (nz + 3);
  const logLast3 = Math.log(1 + last3mean);
  const runway = Math.max(0, 60 - age);
  const runway30 = Math.min(runway, 30);
  const newness = Math.max(0, 1 - nz / 7);
  const last3sum = last3.reduce((s, v) => s + v, 0);

  return [
    logLast3,
    Math.log(Math.max(visits, 1)),
    slope14 * shrink,
    slope7 * shrink,
    last3mean / Math.max(last7mean, 1.0),
    favr,
    sess,
    age,
    maxD / Math.max(last3mean, 1.0),
    nz / 14.0,
    drift,
    logLast3 * slope14,
    Math.log(Math.max(100000 - visits, 1)),
    runway,
    slope14 * (runway30 / 30),
    logLast3 + slope14 * runway30,
    newness,
    logLast3 * newness,
    last3sum / Math.max(visits, 1),
    logLast3 * (runway30 / 30),
    sess * newness,
    favr * newness,
    Math.log(1 + last1) * newness,
    slopeW,
    slopeW * shrink,
    mom3,
    consist,
  ];
}

function breakoutProb(
  g: Game,
  drift: number,
  w: Weights,
): number {
  const xs = features(g, drift);
  let pred = w.intercept;
  for (let i = 0; i < xs.length; i++) {
    pred += w.weights[i] * ((xs[i] - w.mu[i]) / w.sd[i]);
  }
  const plo = Math.log(Math.max(g.visits, 1)) + pred;
  return normCdf((plo - Math.log(100000)) / w.sigma);
}

function main(): void {
  const w = loadWeights();

  // Input / output discovery. argv[2]/argv[3] are explicit paths for
  // local testing; otherwise use the grader's env dirs.
  let inputPath: string;
  let outputPath: string;
  if (process.argv.length >= 4) {
    inputPath = process.argv[2];
    outputPath = process.argv[3];
  } else {
    const inputDir = process.env.MAKEFUN_INPUT_DIR ?? "/input";
    const outputDir = process.env.MAKEFUN_OUTPUT_DIR ?? "/output";
    const files = readdirSync(inputDir).filter((f) => f.endsWith(".in"));
    if (files.length === 0) throw new Error("no .in file in input dir");
    files.sort();
    const caseId = basename(files[0], ".in");
    inputPath = join(inputDir, files[0]);
    outputPath = join(outputDir, caseId + ".out");
  }

  const snap = JSON.parse(readFileSync(inputPath, "utf8")) as {
    games: Game[];
  };
  const games = snap.games ?? [];
  const drift = weekDrift(games);

  // Drift-bucketed list length: dead week -> empty list.
  let k: number;
  if (drift < 1.08) k = 0;
  else if (drift < 1.28) k = 3;
  else if (drift < 1.48) k = 6;
  else k = 10;

  const scored: { id: string; p: number }[] = [];
  for (const g of games) {
    // Candidates only: under 25,000 visits and at most 60 days old.
    if (g.visits >= 25000) continue;
    if (g.days_since_release > 60) continue;
    scored.push({ id: g.id, p: breakoutProb(g, drift, w) });
  }
  scored.sort((a, b) => {
    if (b.p !== a.p) return b.p - a.p;
    return a.id < b.id ? -1 : a.id > b.id ? 1 : 0;
  });

  const ranked = scored.slice(0, k).map((s) => s.id);
  // Write only the one output file; never touch the output dir itself.
  writeFileSync(outputPath, JSON.stringify({ ranked: ranked }) + "\n");
}

main();
