import * as fs from "node:fs";
import * as path from "node:path";

type Game = {
  id: string;
  visits: number;
  favorites: number;
  avg_session_min: number;
  days_since_release: number;
  daily_visits: number[];
};

type Weights = {
  features: string[];
  mu: number[];
  sd: number[];
  weights: number[];
  intercept: number;
  sigma: number;
};

function mean(xs: number[]): number {
  if (xs.length === 0) return 0;
  let s = 0;
  for (const x of xs) s += x;
  return s / xs.length;
}

function olsSlope(ts: number[], vs: number[]): number {
  // OLS slope of ln(v) against t over the given (t, v) pairs, v > 0 only.
  let n = 0;
  let st = 0;
  let sy = 0;
  let stt = 0;
  let sty = 0;
  for (let i = 0; i < ts.length; i++) {
    const v = vs[i];
    if (v <= 0) continue;
    const y = Math.log(v);
    const t = ts[i];
    n++;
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

function erf(x: number): number {
  // Abramowitz & Stegun 7.1.26, |eps| < 1.5e-7.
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

function computeDrift(games: Game[]): number {
  let n = 0;
  for (const g of games) n = Math.max(n, g.daily_visits.length);
  if (n < 6) return 1.0;
  const days: number[] = new Array(n).fill(0);
  for (const g of games) {
    for (let j = 0; j < g.daily_visits.length; j++) {
      days[j] += g.daily_visits[j];
    }
  }
  let first = 0;
  for (let j = 0; j < 3; j++) first += days[j];
  let last = 0;
  for (let j = n - 3; j < n; j++) last += days[j];
  return last / 3 / Math.max(first / 3, 1);
}

function features(g: Game, drift: number): number[] {
  const d = g.daily_visits;
  const L = d.length;
  const last1 = d[L - 1];
  const last3 = d.slice(Math.max(0, L - 3));
  const last3mean = mean(last3);
  const last7 = d.slice(Math.max(0, L - 7));
  const last7mean = mean(last7);
  let nz = 0;
  for (const v of d) if (v > 0) nz++;
  const favr = g.visits > 0 ? g.favorites / g.visits : 0;
  const sess = g.avg_session_min;
  const age = g.days_since_release;

  const idxAll: number[] = [];
  for (let t = 0; t < L; t++) idxAll.push(t);
  const slope14 = olsSlope(idxAll, d);

  const w7 = d.slice(Math.max(0, L - 7));
  const idx7: number[] = [];
  for (let t = 0; t < w7.length; t++) idx7.push(t);
  const slope7 = olsSlope(idx7, w7);

  const nzVals: number[] = [];
  for (const v of d) if (v > 0) nzVals.push(v);
  let med = 1;
  if (nzVals.length > 0) {
    const sorted = nzVals.slice().sort((a, b) => a - b);
    med = sorted[Math.floor(sorted.length / 2)];
  }
  const cap = 3 * med;
  const dw: number[] = [];
  for (const v of d) dw.push(Math.min(v, cap));
  const slopeW = olsSlope(idxAll, dw);

  let mom3 = 0;
  const last3nz: number[] = [];
  for (const v of last3) if (v > 0) last3nz.push(v);
  if (last3nz.length >= 2 && L >= 3 && d[L - 3] > 0) {
    mom3 = Math.log(Math.max(last1, 1) / Math.max(d[L - 3], 1)) / 2;
  }

  let consist = 0.5;
  const seq: number[] = [];
  for (const v of d) if (v > 0) seq.push(v);
  if (seq.length >= 3) {
    const a = seq.slice(Math.max(0, seq.length - 8), seq.length - 1);
    const b = seq.slice(Math.max(0, seq.length - 7));
    let inc = 0;
    const m = Math.min(a.length, b.length);
    for (let i = 0; i < m; i++) if (b[i] > a[i]) inc++;
    consist = inc / Math.max(a.length, 1);
  }

  const logLast3 = Math.log(1 + last3mean);
  const logVisits = Math.log(Math.max(g.visits, 1));
  const shrink = nz / (nz + 3);
  const runway = Math.max(0, 60 - age);
  const runway30 = Math.min(runway, 30);
  const newness = Math.max(0, 1 - nz / 7);
  const recentShare =
    last3.reduce((s, v) => s + v, 0) / Math.max(g.visits, 1);

  return [
    logLast3,
    logVisits,
    slope14 * shrink,
    slope7 * shrink,
    last3mean / Math.max(last7mean, 1.0),
    favr,
    sess,
    age,
    Math.max(...d) / Math.max(last3mean, 1.0),
    nz / 14.0,
    drift,
    logLast3 * slope14,
    Math.log(Math.max(100000 - g.visits, 1)),
    runway,
    (slope14 * runway30) / 30,
    logLast3 + slope14 * runway30,
    newness,
    logLast3 * newness,
    recentShare,
    (logLast3 * runway30) / 30,
    sess * newness,
    favr * newness,
    Math.log(1 + last1) * newness,
    slopeW,
    slopeW * shrink,
    mom3,
    consist,
  ];
}

function loadWeights(): Weights {
  const botDir = process.env.MAKEFUN_BOT_DIR ?? "/bot";
  const candidates = [
    path.join(botDir, "weights.json"),
    path.join(process.cwd(), "weights.json"),
  ];
  for (const p of candidates) {
    try {
      const raw = fs.readFileSync(p, "utf8");
      return JSON.parse(raw) as Weights;
    } catch {
      // try next candidate
    }
  }
  throw new Error("weights.json not found");
}

function main(): void {
  const inputDir = process.env.MAKEFUN_INPUT_DIR ?? "/input";
  const outputDir = process.env.MAKEFUN_OUTPUT_DIR ?? "/output";

  let inputPath: string | null = null;
  let outputPath: string | null = null;
  if (process.argv.length >= 3 && process.argv[2]) inputPath = process.argv[2];
  if (process.argv.length >= 4 && process.argv[3]) outputPath = process.argv[3];

  let caseId = "";
  if (!inputPath) {
    const names = fs.readdirSync(inputDir).filter((n) => n.endsWith(".in"));
    names.sort();
    if (names.length === 0) throw new Error("no .in file in input dir");
    caseId = names[0].slice(0, -3);
    inputPath = path.join(inputDir, names[0]);
  } else {
    caseId = path.basename(inputPath, ".in");
  }
  if (!outputPath) outputPath = path.join(outputDir, caseId + ".out");

  const snap = JSON.parse(fs.readFileSync(inputPath, "utf8")) as {
    games: Game[];
  };
  const games = snap.games;
  const w = loadWeights();
  const drift = computeDrift(games);

  let k = 0;
  if (drift >= 1.48) k = 10;
  else if (drift >= 1.28) k = 6;
  else if (drift >= 1.08) k = 3;
  else k = 0;

  const scored: { id: string; p: number }[] = [];
  if (k > 0) {
    for (const g of games) {
      if (g.visits >= 25000) continue;
      if (g.days_since_release > 60) continue;
      const xs = features(g, drift);
      let pred = w.intercept;
      for (let i = 0; i < 27; i++) {
        pred += w.weights[i] * ((xs[i] - w.mu[i]) / w.sd[i]);
      }
      const plo = Math.log(Math.max(g.visits, 1)) + pred;
      const p = normCdf((plo - Math.log(100000)) / w.sigma);
      scored.push({ id: g.id, p });
    }
    scored.sort((a, b) => {
      if (b.p !== a.p) return b.p - a.p;
      return a.id < b.id ? -1 : a.id > b.id ? 1 : 0;
    });
  }

  const ranked = scored.slice(0, k).map((s) => s.id);
  fs.writeFileSync(outputPath, JSON.stringify({ ranked }) + "\n", "utf8");
}

main();
