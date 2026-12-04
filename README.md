[![make.fun](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/Iruwae/undervisited-radar-entry/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/Iruwae/undervisited-radar-entry/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

# Undervisited Radar Forecaster

Entry for [Undervisited Radar: Rank the Next Roblox Breakout](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4) on make.fun.

## Approach

A drift-gated OLS log-multiplier forecaster, fitted on the 12 public practice
snapshots (pooled OLS, l2 = 3.0, leave-one-snapshot-out 88/96 dev points):

- **Candidates:** games with `visits < 25000` and `days_since_release <= 60`
  (no breakout ever happened past day 60 in the practice data).
- **Features:** 27 per-game features — log levels, winsorized log-linear growth
  slopes (spike-resistant), 3-day momentum, day-over-day consistency,
  favorites ratio, session length, runway to day 60, and new-launch
  interactions (session / favorites / level × newness).
- **Score:** standardized features → OLS predicts the log multiplier of
  visits over the next 30 days; P(breakout) = Φ((log visits + pred −
  log 100000) / σ). Rank by P, ties by id.
- **Week gate:** platform drift (last-3-days vs first-3-days mean daily
  visits across all games) sets the list length — drift < 1.08 → empty
  list (dead week), < 1.28 → 3 picks, < 1.48 → 6 picks, else 10 picks.
  An empty list is the only way to score on a no-breakout week.

## Files

- `main.ts` — the program (Node.js 22, stdlib only). Reads the snapshot from
  `MAKEFUN_INPUT_DIR/<id>.in`, writes `{"ranked": [...]}` to
  `MAKEFUN_OUTPUT_DIR/<id>.out`.
- `weights.json` — fitted weights, means and standard deviations (data, not
  code), read at runtime from `MAKEFUN_BOT_DIR` (fallback `./weights.json`).

Deterministic: no RNG, no clock, no network.
