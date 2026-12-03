// Nonogram solver: loopy belief propagation guides a depth-first search.
//
// Idea in one paragraph: every row and column is a factor that says which
// fill patterns are legal. Exact constraint propagation (a forward/backward
// DP per line) pins down whatever it can on its own. Where it stalls, the
// solver runs loopy belief propagation over the row/column factor graph:
// each line DP is re-run with per-cell weights coming from the other
// direction's messages, which yields a marginal "how likely is this cell
// filled" for every unknown cell. Messages are cavity-divided (the line's
// own contribution is divided out) and damped, and because loopy BP on
// these puzzles oscillates instead of settling, decisions use the
// time-average of the messages over a run rather than any single sweep.
// The search then fixes the most confident cell first (belief outside
// [0.01, 0.99] is taken as near-certain and fixed in batches off one
// belief snapshot, refreshed every so often), and branches on the most
// biased remaining cell otherwise, likelier value first. Everything is
// deterministic: fixed iteration orders, no clock, no randomness. The
// search is charged in units of line DP calls, and the whole set shares
// one call budget, so the run cannot overrun the wall no matter how
// stubborn a puzzle is.
//
// Node 22, standard library only, no network. Reads every puzzle under
// the input directory and writes one solution.txt per puzzle.

import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

// Cell states in a partial grid.
const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

// Beliefs are clamped into [CLAMP, 1 - CLAMP] so that every placement
// weight stays above CLAMP^L, far from the double underflow floor even
// for the longest lines (L <= 70).
const CLAMP = 1e-4;

type Puzzle = {
  width: number;
  height: number;
  rows: number[][];
  cols: number[][];
};

type ExactScratch = {
  fwdOk: Uint8Array;
  bwdOk: Uint8Array;
  filledPrefix: Int32Array;
  emptyPrefix: Int32Array;
  spanDiff: Int32Array;
};

type BeliefScratch = {
  fwdW: Float64Array;
  bwdW: Float64Array;
  spanDiff: Float64Array;
};

type SolverOptions = {
  sweepLimit: number;
  damping: number;
  convergeTol: number;
  confidenceDev: number;
  refreshAfter: number;
  callCap: number;
};

// ---------------------------------------------------------------------------
// Input
// ---------------------------------------------------------------------------

function readPuzzleFile(text: string): Puzzle {
  const lines = text.trim().split('\n');
  const first = lines[0].split(' ');
  const width = Number(first[0]);
  const height = Number(first[1]);
  const parseClue = (line: string): number[] =>
    line.trim() === '0' ? [] : line.trim().split(/\s+/).map(Number);
  return {
    width,
    height,
    rows: lines.slice(1, 1 + height).map(parseClue),
    cols: lines.slice(1 + height, 1 + height + width).map(parseClue),
  };
}

// ---------------------------------------------------------------------------
// Weighted line marginals (the BP factor computation).
//
// Given per-cell weights wEmpty[i] / wFilled[i] (the incoming messages from
// the other direction, clamped, or hard 0/1 for decided cells), computes
// P(cell i filled) over all placements of the clue, and writes it into
// `marginal`. Returns the total weight Z, or 0 when no placement fits the
// decided cells at all (a contradiction). All arithmetic stays in the
// linear domain; the clamp above keeps every product safely above zero.
// ---------------------------------------------------------------------------

function lineMarginals(
  wEmpty: Float64Array,
  wFilled: Float64Array,
  len: number,
  clue: number[],
  marginal: Float64Array,
  scr: BeliefScratch,
): number {
  const k = clue.length;
  const { fwdW, bwdW, spanDiff } = scr;
  const w1 = len + 1;
  const w2 = len + 2;

  // Forward pass: fwdW[j][i] = weight of the first j blocks inside [0, i).
  fwdW[0] = 1;
  for (let i = 1; i <= len; i++) fwdW[i] = fwdW[i - 1] * wEmpty[i - 1];
  for (let j = 1; j <= k; j++) {
    const blockLen = clue[j - 1];
    const base = j * w1;
    const prev = (j - 1) * w1;
    fwdW[base] = 0;
    // Sliding product of wFilled over the block window [i-blockLen, i),
    // tracking zeros so a zero weight is handled exactly.
    let prod = 1;
    let zeros = 0;
    if (len >= 1) {
      if (wFilled[0] === 0) zeros++;
      else prod *= wFilled[0];
    }
    for (let i = 1; i <= len; i++) {
      let v = fwdW[base + i - 1] * wEmpty[i - 1];
      const s = i - blockLen;
      if (s >= 0 && zeros === 0) {
        if (s === 0) {
          if (j === 1) v += prod;
        } else {
          v += fwdW[prev + s - 1] * wEmpty[s - 1] * prod;
        }
      }
      fwdW[base + i] = v;
      // Slide the window to [i + 1 - blockLen, i + 1).
      if (i - blockLen >= 0) {
        if (wFilled[i - blockLen] === 0) zeros--;
        else prod /= wFilled[i - blockLen];
      }
      if (i < len) {
        if (wFilled[i] === 0) zeros++;
        else prod *= wFilled[i];
      }
    }
  }
  const totalWeight = fwdW[k * w1 + len];
  if (!(totalWeight > 0)) return 0;

  // Backward pass: bwdW[j][i] = weight of blocks j..k-1 inside [i, len).
  bwdW[k * w2 + len] = 1;
  for (let i = len - 1; i >= 0; i--) bwdW[k * w2 + i] = bwdW[k * w2 + i + 1] * wEmpty[i];
  for (let j = k - 1; j >= 0; j--) {
    const blockLen = clue[j];
    const base = j * w2;
    const next = (j + 1) * w2;
    bwdW[base + len] = 0;
    // Sliding product of wFilled over [i, i+blockLen).
    let prod = 1;
    let zeros = 0;
    if (len >= 1) {
      if (wFilled[len - 1] === 0) zeros++;
      else prod *= wFilled[len - 1];
    }
    for (let i = len - 1; i >= 0; i--) {
      let v = bwdW[base + i + 1] * wEmpty[i];
      const e = i + blockLen;
      if (e <= len && zeros === 0) {
        if (e === len) v += prod * bwdW[next + len];
        else v += prod * wEmpty[e] * bwdW[next + e + 1];
      }
      bwdW[base + i] = v;
      // Slide the window to [i - 1, i - 1 + blockLen).
      if (i + blockLen - 1 < len) {
        if (wFilled[i + blockLen - 1] === 0) zeros--;
        else prod /= wFilled[i + blockLen - 1];
      }
      if (i - 1 >= 0) {
        if (wFilled[i - 1] === 0) zeros++;
        else prod *= wFilled[i - 1];
      }
    }
  }

  // Marginals: for each block and each placement, the placement weight is
  // left * prodFilled * right; a difference array spreads it over the
  // block's cells, then one prefix pass yields the per-cell fill weight.
  // The filled product over [s, s+blockLen) is maintained as a sliding
  // window (zeros tracked exactly), so the whole marginal pass is O(k*L).
  for (let i = 0; i <= len; i++) spanDiff[i] = 0;
  for (let j = 0; j < k; j++) {
    const blockLen = clue[j];
    let prod = 1;
    let zeros = 0;
    for (let t = 0; t < blockLen; t++) {
      if (wFilled[t] === 0) zeros++;
      else prod *= wFilled[t];
    }
    for (let s = 0; s + blockLen <= len; s++) {
      if (zeros === 0) {
        const left = s === 0 ? (j === 0 ? 1 : 0) : fwdW[j * w1 + s - 1] * wEmpty[s - 1];
        if (left !== 0) {
          const e = s + blockLen;
          const right = e === len ? (j === k - 1 ? 1 : 0) : wEmpty[e] * bwdW[(j + 1) * w2 + e + 1];
          if (right !== 0) {
            const a = left * prod * right;
            spanDiff[s] += a;
            spanDiff[e] -= a;
          }
        }
      }
      // Slide the window to [s+1, s+1+blockLen): drop wFilled[s], add
      // wFilled[s+blockLen]. Only needed while another start follows.
      if (s + blockLen < len) {
        if (wFilled[s] === 0) zeros--;
        else prod /= wFilled[s];
        if (wFilled[s + blockLen] === 0) zeros++;
        else prod *= wFilled[s + blockLen];
      }
    }
  }
  let run = 0;
  for (let i = 0; i < len; i++) {
    run += spanDiff[i];
    let f = run / totalWeight;
    if (f < 0) f = 0;
    else if (f > 1) f = 1;
    marginal[i] = f;
  }
  return totalWeight;
}

// ---------------------------------------------------------------------------
// Exact line constraint (boolean forward/backward DP).
//
// Writes the forced cells of this line into `forced` (UNKNOWN / FILLED /
// EMPTY) and returns how many cells it forced. Returns -1 when the line
// contradicts the cells already decided in it.
// ---------------------------------------------------------------------------

function tightenLine(
  line: Int8Array,
  len: number,
  clue: number[],
  forced: Int8Array,
  scr: ExactScratch,
): number {
  const k = clue.length;
  const { fwdOk, bwdOk, filledPrefix, emptyPrefix, spanDiff } = scr;
  const w1 = len + 1;
  const w2 = len + 2;
  for (let i = 0; i < len; i++) {
    filledPrefix[i + 1] = filledPrefix[i] + (line[i] === FILLED ? 1 : 0);
    emptyPrefix[i + 1] = emptyPrefix[i] + (line[i] === EMPTY ? 1 : 0);
  }
  const hasNoFilled = (a: number, b: number): boolean => filledPrefix[b] - filledPrefix[a] === 0;
  const hasNoEmpty = (a: number, b: number): boolean => emptyPrefix[b] - emptyPrefix[a] === 0;

  // Forward feasibility: fwdOk[j][i] = the first j blocks fit in [0, i).
  for (let i = 0; i <= len; i++) fwdOk[i] = hasNoFilled(0, i) ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const blockLen = clue[j - 1];
    const base = j * w1;
    const prev = (j - 1) * w1;
    fwdOk[base] = 0;
    for (let i = 1; i <= len; i++) {
      let ok = line[i - 1] !== FILLED && fwdOk[base + i - 1] === 1;
      if (!ok) {
        const s = i - blockLen;
        if (s >= 0 && hasNoEmpty(s, i)) {
          if (j === 1) ok = fwdOk[s] === 1;
          else if (s >= 1 && line[s - 1] !== FILLED && fwdOk[prev + s - 1] === 1) ok = true;
        }
      }
      fwdOk[base + i] = ok ? 1 : 0;
    }
  }
  if (fwdOk[k * w1 + len] !== 1) return -1;

  // Backward feasibility: bwdOk[j][i] = blocks j..k-1 fit in [i, len).
  for (let i = 0; i <= len; i++) bwdOk[k * w2 + i] = hasNoFilled(i, len) ? 1 : 0;
  for (let j = k - 1; j >= 0; j--) {
    const blockLen = clue[j];
    const base = j * w2;
    const next = (j + 1) * w2;
    bwdOk[base + len] = 0;
    for (let i = len - 1; i >= 0; i--) {
      let ok = line[i] !== FILLED && bwdOk[base + i + 1] === 1;
      if (!ok) {
        const e = i + blockLen;
        if (e <= len && hasNoEmpty(i, e)) {
          if (j === k - 1) ok = bwdOk[k * w2 + e] === 1;
          else if (e < len && line[e] !== FILLED && bwdOk[next + e + 1] === 1) ok = true;
        }
      }
      bwdOk[base + i] = ok ? 1 : 0;
    }
  }

  // Which cells can be filled: a cell is fillable when some placement of
  // some block covers it with a feasible left and right side.
  for (let i = 0; i <= len; i++) spanDiff[i] = 0;
  for (let j = 0; j < k; j++) {
    const blockLen = clue[j];
    for (let s = 0; s + blockLen <= len; s++) {
      if (!hasNoEmpty(s, s + blockLen)) continue;
      const left = j === 0
        ? fwdOk[s] === 1
        : s >= 1 && line[s - 1] !== FILLED && fwdOk[j * w1 + s - 1] === 1;
      if (!left) continue;
      const e = s + blockLen;
      const right = j === k - 1
        ? bwdOk[k * w2 + e] === 1
        : e < len && line[e] !== FILLED && bwdOk[(j + 1) * w2 + e + 1] === 1;
      if (!right) continue;
      spanDiff[s]++;
      spanDiff[e]--;
    }
  }
  let forcedCount = 0;
  let run = 0;
  for (let i = 0; i < len; i++) {
    run += spanDiff[i];
    const mayFill = run > 0;
    let mayEmpty = false;
    if (line[i] !== FILLED) {
      for (let j = 0; j <= k; j++) {
        if (fwdOk[j * w1 + i] === 1 && bwdOk[j * w2 + i + 1] === 1) {
          mayEmpty = true;
          break;
        }
      }
    }
    if (line[i] === UNKNOWN) {
      if (mayFill && !mayEmpty) {
        forced[i] = FILLED;
        forcedCount++;
      } else if (mayEmpty && !mayFill) {
        forced[i] = EMPTY;
        forcedCount++;
      } else if (!mayFill && !mayEmpty) {
        return -1;
      } else {
        forced[i] = UNKNOWN;
      }
    } else {
      forced[i] = line[i];
      if (line[i] === FILLED && !mayFill) return -1;
      if (line[i] === EMPTY && !mayEmpty) return -1;
    }
  }
  return forcedCount;
}

// ---------------------------------------------------------------------------
// Belief-guided solver: exact propagation + BP + DFS.
// ---------------------------------------------------------------------------

class BeliefGuidedSolver {
  width: number;
  height: number;
  rowHints: number[][];
  colHints: number[][];
  sweepLimit: number;
  damping: number;
  convergeTol: number;
  confidenceDev: number;
  refreshAfter: number;
  callCap: number;
  // Accounting (deterministic; the only budget the search knows).
  calls: number;
  visited: number;
  passes: number;
  beliefRuns: number;
  retreats: number;
  confidentFixes: number;
  branchFixes: number;
  fixesSinceBelief: number;
  // Scratch and message state.
  longest: number;
  deepestClue: number;
  exactScratch: ExactScratch;
  beliefScratch: BeliefScratch;
  lineBuf: Int8Array;
  lineOut: Int8Array;
  w0: Float64Array;
  w1: Float64Array;
  marginalBuf: Float64Array;
  pending: number[];
  pendingSet: Uint8Array;
  rowMsg: Float64Array;
  colMsg: Float64Array;
  posterior: Float64Array;
  meanRow: Float64Array;
  meanCol: Float64Array;
  meanReady: boolean;

  constructor(puzzle: Puzzle, opts: SolverOptions) {
    this.width = puzzle.width;
    this.height = puzzle.height;
    this.rowHints = puzzle.rows;
    this.colHints = puzzle.cols;
    this.sweepLimit = opts.sweepLimit;
    this.damping = opts.damping;
    this.convergeTol = opts.convergeTol;
    this.confidenceDev = opts.confidenceDev;
    this.refreshAfter = opts.refreshAfter;
    this.callCap = opts.callCap;
    this.calls = 0;
    this.visited = 0;
    this.passes = 0;
    this.beliefRuns = 0;
    this.retreats = 0;
    this.confidentFixes = 0;
    this.branchFixes = 0;
    this.fixesSinceBelief = 0;
    this.longest = Math.max(this.width, this.height);
    this.deepestClue = 0;
    for (const c of [...puzzle.rows, ...puzzle.cols]) {
      this.deepestClue = Math.max(this.deepestClue, c.length);
    }
    const L = this.longest;
    const K = this.deepestClue;
    this.exactScratch = {
      fwdOk: new Uint8Array((K + 1) * (L + 1)),
      bwdOk: new Uint8Array((K + 1) * (L + 2)),
      filledPrefix: new Int32Array(L + 1),
      emptyPrefix: new Int32Array(L + 1),
      spanDiff: new Int32Array(L + 1),
    };
    this.beliefScratch = {
      fwdW: new Float64Array((K + 1) * (L + 1)),
      bwdW: new Float64Array((K + 1) * (L + 2)),
      spanDiff: new Float64Array(L + 1),
    };
    this.lineBuf = new Int8Array(L);
    this.lineOut = new Int8Array(L);
    this.w0 = new Float64Array(L);
    this.w1 = new Float64Array(L);
    this.marginalBuf = new Float64Array(L);
    this.pending = [];
    this.pendingSet = new Uint8Array(this.height + this.width);
    // Messages start at 0.5 (no information); the combined posterior of a
    // cell is the product of its two messages, normalised.
    this.rowMsg = new Float64Array(this.width * this.height).fill(0.5);
    this.colMsg = new Float64Array(this.width * this.height).fill(0.5);
    this.posterior = new Float64Array(this.width * this.height).fill(0.5);
    this.meanRow = new Float64Array(this.width * this.height).fill(0.5);
    this.meanCol = new Float64Array(this.width * this.height).fill(0.5);
    this.meanReady = false;
  }

  // Entry point for one puzzle. Returns the solved grid, or the best
  // partial grid (root propagation) when the budget runs out.
  solveOne(): { grid: Int8Array; solved: boolean } {
    const grid = new Int8Array(this.width * this.height);
    const found = this.explore(grid, null, null, false);
    return { grid: found !== null ? found : grid, solved: found !== null };
  }

  // Depth-first search. `beliefsFresh` says the message arrays still hold
  // the snapshot of the last belief run (reused while fixing cells the
  // snapshot calls near-certain). A real branch forces a fresh belief run
  // in the child. seedRows/seedCols limit propagation to the lines that
  // changed since the parent's fixed point.
  explore(
    grid: Int8Array,
    seedRows: number[] | null,
    seedCols: number[] | null,
    beliefsFresh: boolean,
  ): Int8Array | null {
    this.visited++;
    const status = this.saturate(grid, seedRows, seedCols);
    if (status === 'bad' || status === 'budget') return null;
    if (this.countUnknown(grid) === 0) return grid;
    if (this.calls >= this.callCap) return null;
    if (!beliefsFresh) {
      if (!this.refreshBeliefs(grid)) return null;
      beliefsFresh = true;
    }
    const pick = this.selectBranchCell(grid);
    if (pick.index < 0) return grid;
    const first = pick.belief >= 0.5 ? FILLED : EMPTY;
    const second = first === FILLED ? EMPTY : FILLED;
    const y = Math.floor(pick.index / this.width);
    const x = pick.index - y * this.width;
    if (pick.deviation >= this.confidenceDev) {
      // Near-certain cell (belief outside [0.01, 0.99]): fix it on the
      // snapshot's say-so and keep reusing the snapshot for the next pick,
      // but only for `refreshAfter` fixes; then refresh beliefs so the
      // snapshot tracks the partial assignment (a stale snapshot's
      // "certain" cells are how a wrong fix gets buried deep in the tree).
      this.confidentFixes++;
      this.fixesSinceBelief++;
      const reuse = this.fixesSinceBelief < this.refreshAfter;
      const child = grid.slice();
      child[pick.index] = first;
      const found = this.explore(child, [y], [x], reuse);
      if (found !== null) return found;
      this.retreats++;
      if (this.calls >= this.callCap) return null;
      const child2 = grid.slice();
      child2[pick.index] = second;
      return this.explore(child2, [y], [x], false);
    }
    // A real branch: the most biased cell, likelier value first.
    this.branchFixes++;
    for (const value of [first, second]) {
      const child = grid.slice();
      child[pick.index] = value;
      const found = this.explore(child, [y], [x], false);
      if (found !== null) return found;
      this.retreats++;
      if (this.calls >= this.callCap) return null;
    }
    return null;
  }

  // Pick the unknown cell whose combined belief is farthest from 0.5.
  // Uses the time-averaged messages when a belief run produced them.
  // Returns the cell index, its belief and its deviation from 0.5.
  selectBranchCell(grid: Int8Array): { index: number; belief: number; deviation: number } {
    const n = grid.length;
    const rSrc = this.meanReady ? this.meanRow : this.rowMsg;
    const cSrc = this.meanReady ? this.meanCol : this.colMsg;
    let bestIndex = -1;
    let bestDev = -1;
    let bestBel = 0.5;
    for (let i = 0; i < n; i++) {
      if (grid[i] !== UNKNOWN) continue;
      const r = rSrc[i];
      const c = cSrc[i];
      const rc = r * c;
      const e = (1 - r) * (1 - c);
      const bel = rc + e === 0 ? 0.5 : rc / (rc + e);
      this.posterior[i] = bel;
      const dev = Math.abs(bel - 0.5);
      if (dev > bestDev) {
        bestDev = dev;
        bestIndex = i;
        bestBel = bel;
      }
    }
    return { index: bestIndex, belief: bestBel, deviation: bestDev };
  }

  // Run belief propagation until the largest message change falls under
  // the tolerance, or the sweep limit is hit. Also records the
  // time-average of the messages over the run (after a short burn-in),
  // which is the steadier guide for decisions. Returns false on a
  // contradiction (a line with no placement fits) or on budget exhaustion.
  refreshBeliefs(grid: Int8Array): boolean {
    this.beliefRuns++;
    this.fixesSinceBelief = 0;
    this.meanRow.fill(0);
    this.meanCol.fill(0);
    this.meanReady = false;
    let counted = 0;
    for (let s = 0; s < this.sweepLimit; s++) {
      if (this.calls >= this.callCap) return false;
      const change = this.messagePass(grid);
      this.passes++;
      if (change === false) return false;
      if (s >= 2) {
        counted++;
        const n = grid.length;
        for (let i = 0; i < n; i++) {
          this.meanRow[i] += this.rowMsg[i];
          this.meanCol[i] += this.colMsg[i];
        }
      }
      if (change < this.convergeTol) break;
    }
    if (counted > 0) {
      const n = grid.length;
      for (let i = 0; i < n; i++) {
        this.meanRow[i] /= counted;
        this.meanCol[i] /= counted;
      }
      this.meanReady = true;
    }
    return true;
  }

  // One message-passing sweep: rows first (weights = column messages),
  // then columns (weights = row messages), with cavity division and
  // damping. Returns the largest message change, or false on contradiction.
  messagePass(grid: Int8Array): number | false {
    const w = this.width;
    const h = this.height;
    const { w0, w1, marginalBuf } = this;
    let maxChange = 0;
    for (let y = 0; y < h; y++) {
      const base = y * w;
      for (let x = 0; x < w; x++) {
        const v = grid[base + x];
        if (v === FILLED) {
          w1[x] = 1;
          w0[x] = 0;
        } else if (v === EMPTY) {
          w1[x] = 0;
          w0[x] = 1;
        } else {
          const c = this.colMsg[base + x];
          const cw = c < CLAMP ? CLAMP : c > 1 - CLAMP ? 1 - CLAMP : c;
          w1[x] = cw;
          w0[x] = 1 - cw;
        }
      }
      this.calls++;
      const z = lineMarginals(w0, w1, w, this.rowHints[y], marginalBuf, this.beliefScratch);
      if (z === 0) return false;
      for (let x = 0; x < w; x++) {
        const v = grid[base + x];
        if (v !== UNKNOWN) {
          this.rowMsg[base + x] = v === FILLED ? 1 : 0;
          continue;
        }
        const f = marginalBuf[x];
        const a = f / w1[x];
        const b = (1 - f) / w0[x];
        let msg = a / (a + b);
        if (!(msg >= 0)) msg = 0;
        else if (msg > 1) msg = 1;
        const old = this.rowMsg[base + x];
        const nv = old + this.damping * (msg - old);
        const d = Math.abs(nv - old);
        if (d > maxChange) maxChange = d;
        this.rowMsg[base + x] = nv;
      }
    }
    for (let x = 0; x < w; x++) {
      for (let y = 0; y < h; y++) {
        const v = grid[y * w + x];
        if (v === FILLED) {
          w1[y] = 1;
          w0[y] = 0;
        } else if (v === EMPTY) {
          w1[y] = 0;
          w0[y] = 1;
        } else {
          const r = this.rowMsg[y * w + x];
          const rw = r < CLAMP ? CLAMP : r > 1 - CLAMP ? 1 - CLAMP : r;
          w1[y] = rw;
          w0[y] = 1 - rw;
        }
      }
      this.calls++;
      const z = lineMarginals(w0, w1, h, this.colHints[x], marginalBuf, this.beliefScratch);
      if (z === 0) return false;
      for (let y = 0; y < h; y++) {
        const v = grid[y * w + x];
        if (v !== UNKNOWN) {
          this.colMsg[y * w + x] = v === FILLED ? 1 : 0;
          continue;
        }
        const f = marginalBuf[y];
        const a = f / w1[y];
        const b = (1 - f) / w0[y];
        let msg = a / (a + b);
        if (!(msg >= 0)) msg = 0;
        else if (msg > 1) msg = 1;
        const old = this.colMsg[y * w + x];
        const nv = old + this.damping * (msg - old);
        const d = Math.abs(nv - old);
        if (d > maxChange) maxChange = d;
        this.colMsg[y * w + x] = nv;
      }
    }
    return maxChange;
  }

  // Propagate exact line constraints to a fixed point. seedRows/seedCols
  // (null = every line) are the only lines that can have gained
  // information since the last call. Returns 'ok', 'bad' (contradiction)
  // or 'budget' (the call cap was hit).
  saturate(
    grid: Int8Array,
    seedRows: number[] | null,
    seedCols: number[] | null,
  ): string {
    const w = this.width;
    const h = this.height;
    const queue = this.pending;
    const inQueue = this.pendingSet;
    queue.length = 0;
    inQueue.fill(0);
    const push = (id: number): void => {
      if (!inQueue[id]) {
        inQueue[id] = 1;
        queue.push(id);
      }
    };
    if (seedRows === null) {
      for (let y = 0; y < h; y++) push(y);
    } else {
      for (const y of seedRows) push(y);
    }
    if (seedCols === null) {
      for (let x = 0; x < w; x++) push(h + x);
    } else {
      for (const x of seedCols) push(h + x);
    }
    let head = 0;
    while (head < queue.length) {
      const id = queue[head++];
      inQueue[id] = 0;
      if (this.calls >= this.callCap) return 'budget';
      if (id < h) {
        const y = id;
        const base = y * w;
        for (let x = 0; x < w; x++) this.lineBuf[x] = grid[base + x];
        this.calls++;
        const forced = tightenLine(this.lineBuf, w, this.rowHints[y], this.lineOut, this.exactScratch);
        if (forced === -1) return 'bad';
        if (forced > 0) {
          for (let x = 0; x < w; x++) {
            if (this.lineOut[x] !== grid[base + x]) {
              grid[base + x] = this.lineOut[x];
              push(h + x);
            }
          }
        }
      } else {
        const x = id - h;
        for (let y = 0; y < h; y++) this.lineBuf[y] = grid[y * w + x];
        this.calls++;
        const forced = tightenLine(this.lineBuf, h, this.colHints[x], this.lineOut, this.exactScratch);
        if (forced === -1) return 'bad';
        if (forced > 0) {
          for (let y = 0; y < h; y++) {
            if (this.lineOut[y] !== grid[y * w + x]) {
              grid[y * w + x] = this.lineOut[y];
              push(y);
            }
          }
        }
      }
    }
    return 'ok';
  }

  countUnknown(grid: Int8Array): number {
    let n = 0;
    for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) n++;
    return n;
  }
}

// ---------------------------------------------------------------------------
// Budget policy.
//
// A run that passes the 60-second wall earns nothing at all, so the whole
// set shares one call budget and each puzzle's cap is bounded by tier.
// The caps are generous against what the practice puzzles actually spend
// (the hardest practice large puzzle spends ~107k calls); the global cap
// is the safety net that guarantees the run finishes in time.
// ---------------------------------------------------------------------------

const GLOBAL_CALL_CAP = 500000;

function callCapFor(maxSide: number): number {
  if (maxSide <= 30) return 25000;
  if (maxSide <= 50) return 100000;
  return 170000;
}

function gridToText(puzzle: Puzzle, grid: Int8Array): string {
  const lines: string[] = [];
  for (let y = 0; y < puzzle.height; y++) {
    let row = '';
    for (let x = 0; x < puzzle.width; x++) {
      row += grid[y * puzzle.width + x] === FILLED ? '#' : '.';
    }
    lines.push(row);
  }
  return lines.join('\n') + '\n';
}

// ---------------------------------------------------------------------------
// Entry point.
// ---------------------------------------------------------------------------

function main(): void {
  const inputDir = process.env.MAKEFUN_INPUT_DIR ?? '/input';
  const outputDir = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
  let spent = 0;
  for (const id of readdirSync(inputDir).sort()) {
    const puzzle = readPuzzleFile(readFileSync(join(inputDir, id, 'puzzle.txt'), 'utf8'));
    const remaining = GLOBAL_CALL_CAP - spent;
    const cap = Math.max(0, Math.min(callCapFor(Math.max(puzzle.width, puzzle.height)), remaining));
    const solver = new BeliefGuidedSolver(puzzle, {
      sweepLimit: 40,
      damping: 0.5,
      convergeTol: 1e-3,
      confidenceDev: 0.49,
      refreshAfter: 25,
      callCap: cap,
    });
    const result = solver.solveOne();
    spent += solver.calls;
    mkdirSync(join(outputDir, id), { recursive: true });
    writeFileSync(join(outputDir, id, 'solution.txt'), gridToText(puzzle, result.grid));
  }
}

main();
