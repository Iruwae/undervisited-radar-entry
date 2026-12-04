[![make.fun](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/Iruwae/undervisited-radar-entry/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/Iruwae/undervisited-radar-entry/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

[Undervisited Radar: Rank the Next Roblox Breakout](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

## Approach

A drift-gated OLS log-multiplier forecaster. Each eligible game (under
25,000 visits, at most 60 days old — older games never broke out in the
practice data) gets 27 features: log levels, winsorized and shrunk
log-growth slopes, 3-day momentum, day-over-day consistency, favorites
ratio and session length, plus new-launch interactions and runway terms.
A ridge-regularised OLS model (l2 = 3.0, fitted on the 12 public practice
snapshots) predicts the log multiplier of visits over the next 30 days;
games are ranked by P(visits × multiplier ≥ 100,000) under a normal
model with residual σ = 0.564.

The week kind is read from platform drift (mean daily visits over the
last 3 days vs the first 3): drift below 1.08 means a dead week, so the
entry returns an empty list — the only answer that scores on a
no-breakout week. Otherwise the list length follows the drift bucket:
3 picks for quiet weeks, 6 for normal weeks, 10 for viral weeks, since
extra wrong picks dilute the nDCG-style score.

`main.ts` is a pure-stdlib Node.js 22 program (erasable TypeScript only)
that reads one snapshot from `MAKEFUN_INPUT_DIR/<id>.in` and writes
`{"ranked": [...]}` to `MAKEFUN_OUTPUT_DIR/<id>.out`. The fitted
weights live in `weights.json` as data, loaded at runtime from
`MAKEFUN_BOT_DIR`. Deterministic: no randomness, no clock, no network.
