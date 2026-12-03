# Nonogram Solver

[![nonogram-solver-01-run-20261202](https://make.fun/badge/nonogram-solver-01-run-20261202.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202)
[![Rank](https://make.fun/badge/nonogram-solver-01-run-20261202/wayangprint/makefun-nonogram-solver-01-run-20261202/rank.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202)
[![Reward](https://make.fun/badge/nonogram-solver-01-run-20261202/wayangprint/makefun-nonogram-solver-01-run-20261202/reward.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202)

A fast, deterministic nonogram solver for make.fun's
[Build the best nonogram solver, 2 December 2026](https://make.fun/bounty/nonogram-solver-01-run-20261202)
bounty ($150 in USDC).

One run of `main.ts` answers all 10 puzzles of a set: it reads
`/input/<id>/puzzle.txt` and writes `/output/<id>/solution.txt`
(`#` filled, `.` empty, one line per row).

## How it works

Written from scratch in this session (Node 22, standard library only, no
network). The solver is belief propagation (loopy BP) with decimation-guided
depth-first search:

1. **Exact line solving** by forward/backward dynamic programming over the
   block clues — a cell is forced when every placement consistent with the
   line agrees on it. O(blocks × length) per line, no placement enumeration.
2. **Weighted line DP** computes, for each line, the belief that each cell
   is filled: the total weight of all placements consistent with the clues
   and with the current incoming messages. Weights are clamped at 1e-4 so
   no placement ever underflows to zero.
3. **Loopy belief propagation** over the row/column factor graph. Each
   message is the line belief divided by the incoming (cavity) message,
   damped by a factor of 0.5 per sweep. BP on these puzzles oscillates
   rather than converging, so messages are averaged over time before they
   are used.
4. **Decimation-guided DFS**: from one BP snapshot, all cells whose belief
   is near-certain (|bel − 0.5| ≥ 0.49) are fixed in a batch; the snapshot
   is refreshed every 25 fixes. When no cell is near-certain, the most
   biased cell is guessed. Propagation to a fixed point runs after every
   batch of fixes, driven by a queue of lines that changed.

Work is budgeted by counting line solves (deterministic), never by the wall
clock, so two executions on the same set write byte-identical outputs.
Per-tier caps: small 25k / medium 100k / large 170k line calls, plus a
500k global cap.

## Practice-set results

| Puzzle | Size | Result |
| --- | --- | --- |
| i001 | 22×17 | solved |
| i002 | 23×20 | solved |
| i003 | 30×24 | solved |
| i004 | 26×21 | solved |
| i005 | 44×43 | solved |
| i006 | 49×40 | solved |
| i007 | 61×66 | solved |
| i008 | 60×67 | unsolved (partial grid, valid format) |
| i009 | 65×69 | solved |
| i010 | 65×68 | solved |

**Practice score: 900,000 / 1,000,000** (9 of 10 puzzles solved), versus
200,000 for the house baseline line-guess 1.0.0. CPU time on the practice
set: ~17 s for all 10 puzzles (wall time on this VM inflates under heavy
throttling; grader limit: 60 s). The nine solved puzzles all needed zero
backtracks — BP + decimation walks straight to the solution. The only
failure is i008: BP-guided DFS thrashes there and fails even at 400k and
3,000k work budgets, so it is a search problem, not a budget problem.

## Run locally

```sh
MAKEFUN_INPUT_DIR=<kit>/practice/input MAKEFUN_OUTPUT_DIR=out node main.ts
```

## Referral

Sign up for make.fun here: https://make.fun/r/tkv25np3
