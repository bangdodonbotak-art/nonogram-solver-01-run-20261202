// Nonogram solver — written from scratch for the make.fun bounty.
// Approach: exact DP line solving (forward/backward feasibility) to a
// fixpoint via a worklist, then deterministic DFS branching on the
// most-constrained line's placements (fallback: single-cell branch).
// All budgets are node counts, never wall-clock, so runs are deterministic.

import { readFileSync, writeFileSync, mkdirSync } from 'node:fs';

const INPUT_DIR = process.env.MAKEFUN_INPUT_DIR || '/input';
const OUTPUT_DIR = process.env.MAKEFUN_OUTPUT_DIR || '/output';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

const COUNT_CAP = 64; // placement-count cap (we only care about small counts)
const ENUM_CAP = 40; // max placements enumerated for one branch line

// Deterministic global work budget (line solves + placement counts) shared
// by all 10 puzzles: bounds total runtime on any fresh draw without ever
// reading the clock, so both executions behave identically.
let totalWork = 0;
const WORK_CAP = 600000;

function parseClue(s) {
  s = (s || '').trim();
  if (s === '0' || s === '') return [];
  return s.split(/\s+/).map(Number);
}

function parsePuzzle(text) {
  const lines = text.split('\n');
  const parts = lines[0].trim().split(/\s+/);
  const W = Number(parts[0]);
  const H = Number(parts[1]);
  const rows = [];
  const cols = [];
  for (let i = 0; i < H; i++) rows.push(parseClue(lines[1 + i]));
  for (let j = 0; j < W; j++) cols.push(parseClue(lines[1 + H + j]));
  return { W, H, rows, cols };
}

class Solver {
  constructor(W, H, rows, cols) {
    this.W = W;
    this.H = H;
    this.rows = rows;
    this.cols = cols;
    this.grid = new Int8Array(W * H);
    this.unknown = W * H;
    this.rowUnknown = new Int32Array(H).fill(W);
    this.colUnknown = new Int32Array(W).fill(H);
    this.maxN = Math.max(W, H);
    let maxK = 0;
    for (const c of rows) if (c.length > maxK) maxK = c.length;
    for (const c of cols) if (c.length > maxK) maxK = c.length;
    this.maxK = maxK;
    const SZ = (this.maxN + 1) * (this.maxK + 1);
    this.pref = new Uint8Array(SZ);
    this.suff = new Uint8Array(SZ);
    this.cnt = new Int32Array(SZ);
    this.canFill = new Uint8Array(this.maxN);
    this.canEmpty = new Uint8Array(this.maxN);
    this.fitPref = new Int32Array(this.maxN + 1);
    this.emptyPref = new Int32Array(this.maxN + 1);
    this.diff = new Int32Array(this.maxN + 2);
    this.line = new Int8Array(this.maxN);
    this.forced = new Int8Array(this.maxN);
    this.queue = [];
    this.inQueue = new Uint8Array(H + W);
    this.nodes = 0;
    this.lineSolves = 0;
    this.budget = 0;
    this.overBudget = false;
  }

  enqueue(id) {
    if (!this.inQueue[id]) {
      this.inQueue[id] = 1;
      this.queue.push(id);
    }
  }

  // Set up per-line scratch: canFill/canEmpty and their prefix sums.
  setupLine(line, n) {
    const canFill = this.canFill;
    const canEmpty = this.canEmpty;
    const fitPref = this.fitPref;
    const emptyPref = this.emptyPref;
    fitPref[0] = 0;
    emptyPref[0] = 0;
    for (let i = 0; i < n; i++) {
      const v = line[i];
      canFill[i] = v !== EMPTY ? 1 : 0;
      canEmpty[i] = v !== FILLED ? 1 : 0;
      fitPref[i + 1] = fitPref[i] + (canFill[i] ? 0 : 1);
      emptyPref[i + 1] = emptyPref[i] + (canEmpty[i] ? 0 : 1);
    }
  }

  fits(s, len) {
    return this.fitPref[s + len] - this.fitPref[s] === 0;
  }

  emptyRange(a, b) {
    if (a >= b) return true;
    return this.emptyPref[b] - this.emptyPref[a] === 0;
  }

  // Exact line solve. Returns -1 contradiction, 0 no change, >0 changed count.
  // Newly forced cells are written into this.forced (0 = not forced).
  solveLine(line, clue, n) {
    this.lineSolves++;
    totalWork++;
    const k = clue.length;
    const stride = k + 1;
    const pref = this.pref;
    const suff = this.suff;
    const canEmpty = this.canEmpty;
    this.setupLine(line, n);
    const total = (n + 1) * stride;
    pref.fill(0, 0, total);
    suff.fill(0, 0, total);
    pref[0] = 1;
    for (let i = 0; i < n; i++) {
      const prow = i * stride;
      const nrow = (i + 1) * stride;
      if (canEmpty[i] && pref[prow]) pref[nrow] = 1;
      for (let j = 1; j <= k; j++) {
        let v = 0;
        if (canEmpty[i] && pref[prow + j]) {
          v = 1;
        } else {
          const b = clue[j - 1];
          const s = i + 1 - b;
          if (s >= 0 && this.fits(s, b)) {
            if (s === 0) {
              if (j === 1) v = 1;
            } else if (canEmpty[s - 1] && pref[(s - 1) * stride + j - 1]) {
              v = 1;
            }
          }
        }
        pref[nrow + j] = v;
      }
    }
    if (!pref[n * stride + k]) return -1;
    suff[n * stride + k] = 1;
    for (let i = n - 1; i >= 0; i--) {
      const irow = i * stride;
      const nrow = (i + 1) * stride;
      if (canEmpty[i] && suff[nrow + k]) suff[irow + k] = 1;
      for (let j = k - 1; j >= 0; j--) {
        let v = 0;
        if (canEmpty[i] && suff[nrow + j]) {
          v = 1;
        } else {
          const b = clue[j];
          if (this.fits(i, b)) {
            const e = i + b;
            if (e === n) {
              if (j + 1 === k) v = 1;
            } else if (canEmpty[e] && suff[(e + 1) * stride + j + 1]) {
              v = 1;
            }
          }
        }
        suff[irow + j] = v;
      }
    }
    // Which cells can be filled: mark every valid block placement.
    const diff = this.diff;
    diff.fill(0, 0, n + 1);
    for (let j = 0; j < k; j++) {
      const b = clue[j];
      for (let s = 0; s + b <= n; s++) {
        if (!this.fits(s, b)) continue;
        const preOK = s === 0 ? j === 0 : canEmpty[s - 1] && pref[(s - 1) * stride + j];
        if (!preOK) continue;
        const e = s + b;
        const sufOK = e === n ? j + 1 === k : canEmpty[e] && suff[(e + 1) * stride + j + 1];
        if (!sufOK) continue;
        diff[s]++;
        diff[e]--;
      }
    }
    const forced = this.forced;
    let changed = 0;
    let run = 0;
    for (let p = 0; p < n; p++) {
      run += diff[p];
      const pf = run > 0;
      let pe = false;
      for (let j = 0; j <= k; j++) {
        if (pref[p * stride + j] && suff[(p + 1) * stride + j]) {
          pe = true;
          break;
        }
      }
      if (line[p] === UNKNOWN) {
        if (pf && !pe) {
          forced[p] = FILLED;
          changed++;
        } else if (!pf && pe) {
          forced[p] = EMPTY;
          changed++;
        } else if (!pf && !pe) {
          return -1;
        } else {
          forced[p] = 0;
        }
      } else {
        forced[p] = 0;
      }
    }
    return changed;
  }

  solveRow(r) {
    const W = this.W;
    const base = r * W;
    for (let c = 0; c < W; c++) this.line[c] = this.grid[base + c];
    const res = this.solveLine(this.line, this.rows[r], W);
    if (res < 0) return false;
    if (res > 0) {
      for (let c = 0; c < W; c++) {
        const f = this.forced[c];
        if (f) {
          this.grid[base + c] = f;
          this.unknown--;
          this.rowUnknown[r]--;
          this.colUnknown[c]--;
          this.enqueue(this.H + c);
        }
      }
    }
    return true;
  }

  solveCol(c) {
    const W = this.W;
    const H = this.H;
    for (let r = 0; r < H; r++) this.line[r] = this.grid[r * W + c];
    const res = this.solveLine(this.line, this.cols[c], H);
    if (res < 0) return false;
    if (res > 0) {
      for (let r = 0; r < H; r++) {
        const f = this.forced[r];
        if (f) {
          this.grid[r * W + c] = f;
          this.unknown--;
          this.rowUnknown[r]--;
          this.colUnknown[c]--;
          this.enqueue(r);
        }
      }
    }
    return true;
  }

  propagate() {
    const q = this.queue;
    while (q.length > 0) {
      const id = q.pop();
      this.inQueue[id] = 0;
      if (id < this.H) {
        if (!this.solveRow(id)) return false;
      } else if (!this.solveCol(id - this.H)) {
        return false;
      }
    }
    return true;
  }

  // One probing round: for each unknown cell, try both values with
  // propagation; a contradiction forces the opposite value permanently.
  // Returns the number of cells forced by contradiction in this round
  // (-1 if the current state is contradictory). Deterministic.
  probeRound() {
    let forced = 0;
    const cells = [];
    for (let i = 0; i < this.grid.length; i++) {
      if (this.grid[i] === UNKNOWN) cells.push(i);
    }
    for (const idx of cells) {
      if (totalWork > WORK_CAP) break;
      if (this.grid[idx] !== UNKNOWN) continue;
      const r = Math.floor(idx / this.W);
      const c = idx % this.W;
      const saved = this.grid.slice();
      const savedUnknown = this.unknown;
      const savedRowU = this.rowUnknown.slice();
      const savedColU = this.colUnknown.slice();
      const restore = () => {
        this.grid.set(saved);
        this.unknown = savedUnknown;
        this.rowUnknown.set(savedRowU);
        this.colUnknown.set(savedColU);
        this.queue.length = 0;
        this.inQueue.fill(0);
      };
      const force = (v) => {
        this.grid[idx] = v;
        this.unknown--;
        this.rowUnknown[r]--;
        this.colUnknown[c]--;
        this.enqueue(r);
        this.enqueue(this.H + c);
        return this.propagate();
      };
      // Try FILLED.
      if (!force(FILLED)) {
        restore();
        if (!force(EMPTY)) return -1;
        forced++;
        continue;
      }
      if (this.unknown === 0) return forced;
      restore();
      // Try EMPTY.
      if (!force(EMPTY)) {
        restore();
        if (!force(FILLED)) return -1;
        forced++;
        continue;
      }
      if (this.unknown === 0) return forced;
      restore();
    }
    return forced;
  }

  // Number of placements of one line consistent with known cells, capped.
  countPlacements(line, clue, n) {
    totalWork++;
    const k = clue.length;
    const stride = k + 1;
    const cnt = this.cnt;
    const canEmpty = this.canEmpty;
    this.setupLine(line, n);
    cnt.fill(0, 0, (n + 1) * stride);
    cnt[0] = 1;
    for (let i = 0; i < n; i++) {
      const prow = i * stride;
      const nrow = (i + 1) * stride;
      cnt[nrow] = canEmpty[i] ? cnt[prow] : 0;
      for (let j = 1; j <= k; j++) {
        let v = canEmpty[i] ? cnt[prow + j] : 0;
        const b = clue[j - 1];
        const s = i + 1 - b;
        if (s >= 0 && this.fits(s, b)) {
          if (s === 0) {
            if (j === 1) v += 1;
          } else if (canEmpty[s - 1]) {
            v += cnt[(s - 1) * stride + j - 1];
          }
        }
        cnt[nrow + j] = v > COUNT_CAP ? COUNT_CAP : v;
      }
    }
    return cnt[n * stride + k];
  }

  // Enumerate all placements of a line (call only when count is small).
  // Each placement is an array of block start positions.
  enumeratePlacements(line, clue, n) {
    const k = clue.length;
    const canEmpty = this.canEmpty;
    this.setupLine(line, n);
    const starts = new Int32Array(k);
    const results = [];
    const rec = (j, pos) => {
      if (results.length >= ENUM_CAP) return;
      if (j === k) {
        if (this.emptyRange(pos, n)) results.push(Array.from(starts));
        return;
      }
      const b = clue[j];
      let rem = 0;
      for (let t = j + 1; t < k; t++) rem += clue[t] + 1;
      for (let s = pos; s + b + rem <= n; s++) {
        if (!this.fits(s, b)) continue;
        if (!this.emptyRange(pos, s)) continue;
        if (s > 0 && !canEmpty[s - 1]) continue;
        const e = s + b;
        if (e < n && !canEmpty[e]) continue;
        starts[j] = s;
        rec(j + 1, e + 1);
        if (results.length >= ENUM_CAP) return;
      }
    };
    rec(0, 0);
    return results;
  }

  extractLine(isRow, idx, out) {
    if (isRow) {
      const base = idx * this.W;
      for (let c = 0; c < this.W; c++) out[c] = this.grid[base + c];
      return this.W;
    }
    for (let r = 0; r < this.H; r++) out[r] = this.grid[r * this.W + idx];
    return this.H;
  }

  chooseBranch() {
    const W = this.W;
    const H = this.H;
    let bestU = Infinity;
    for (let r = 0; r < H; r++) {
      const u = this.rowUnknown[r];
      if (u > 0 && u < bestU) bestU = u;
    }
    for (let c = 0; c < W; c++) {
      const u = this.colUnknown[c];
      if (u > 0 && u < bestU) bestU = u;
    }
    if (bestU === Infinity) return null;
    let best = null;
    const tmp = new Int8Array(this.maxN);
    let considered = 0;
    const consider = (isRow, idx, clue) => {
      if (considered >= 4) return;
      considered++;
      const n = this.extractLine(isRow, idx, tmp);
      const cnt = this.countPlacements(tmp, clue, n);
      if (cnt >= 2 && (!best || cnt < best.count)) {
        best = { isRow, idx, count: cnt };
      }
    };
    for (let r = 0; r < H; r++) {
      if (this.rowUnknown[r] === bestU) consider(true, r, this.rows[r]);
    }
    for (let c = 0; c < W; c++) {
      if (this.colUnknown[c] === bestU) consider(false, c, this.cols[c]);
    }
    if (!best) return null;
    const clue = best.isRow ? this.rows[best.idx] : this.cols[best.idx];
    const n = this.extractLine(best.isRow, best.idx, tmp);
    if (best.count <= ENUM_CAP) {
      const placements = this.enumeratePlacements(tmp, clue, n);
      if (placements.length >= 2) return { type: 'place', isRow: best.isRow, idx: best.idx, placements, clue, n };
    }
    // Fallback: branch on the first unknown cell of that line.
    let p = -1;
    for (let i = 0; i < n; i++) {
      if (tmp[i] === UNKNOWN) {
        p = i;
        break;
      }
    }
    if (p < 0) return null;
    return { type: 'cell', isRow: best.isRow, idx: best.idx, p };
  }

  applyPlacement(isRow, idx, clue, n, starts) {
    // Set every cell of the line to the placement's values.
    const vals = new Int8Array(n).fill(EMPTY);
    for (let j = 0; j < clue.length; j++) {
      for (let t = 0; t < clue[j]; t++) vals[starts[j] + t] = FILLED;
    }
    if (isRow) {
      const base = idx * this.W;
      for (let c = 0; c < n; c++) {
        if (this.grid[base + c] === UNKNOWN) {
          this.grid[base + c] = vals[c];
          this.unknown--;
          this.rowUnknown[idx]--;
          this.colUnknown[c]--;
          this.enqueue(this.H + c);
        }
      }
    } else {
      for (let r = 0; r < n; r++) {
        if (this.grid[r * this.W + idx] === UNKNOWN) {
          this.grid[r * this.W + idx] = vals[r];
          this.unknown--;
          this.rowUnknown[r]--;
          this.colUnknown[idx]--;
          this.enqueue(r);
        }
      }
    }
  }

  applyCell(isRow, idx, p, v) {
    if (isRow) {
      const base = idx * this.W + p;
      this.grid[base] = v;
      this.unknown--;
      this.rowUnknown[idx]--;
      this.colUnknown[p]--;
      this.enqueue(this.H + p);
    } else {
      const base = p * this.W + idx;
      this.grid[base] = v;
      this.unknown--;
      this.rowUnknown[p]--;
      this.colUnknown[idx]--;
      this.enqueue(p);
    }
  }

  search() {
    if (this.overBudget) return 'budget';
    if (totalWork > WORK_CAP) {
      this.overBudget = true;
      return 'budget';
    }
    if (this.nodes >= this.budget) {
      this.overBudget = true;
      return 'budget';
    }
    this.nodes++;
    const ch = this.chooseBranch();
    if (!ch) return 'dead';
    const saved = this.grid.slice();
    const savedUnknown = this.unknown;
    const savedRowU = this.rowUnknown.slice();
    const savedColU = this.colUnknown.slice();
    const restore = () => {
      this.grid.set(saved);
      this.unknown = savedUnknown;
      this.rowUnknown.set(savedRowU);
      this.colUnknown.set(savedColU);
      this.queue.length = 0;
      this.inQueue.fill(0);
    };
    if (ch.type === 'place') {
      for (const starts of ch.placements) {
        restore();
        this.applyPlacement(ch.isRow, ch.idx, ch.clue, ch.n, starts);
        if (this.propagate()) {
          if (this.unknown === 0) return 'solved';
          const res = this.search();
          if (res === 'solved') return 'solved';
          if (res === 'budget') return 'budget';
        }
      }
    } else {
      for (const v of [FILLED, EMPTY]) {
        restore();
        this.applyCell(ch.isRow, ch.idx, ch.p, v);
        if (this.propagate()) {
          if (this.unknown === 0) return 'solved';
          const res = this.search();
          if (res === 'solved') return 'solved';
          if (res === 'budget') return 'budget';
        }
      }
    }
    restore();
    return 'dead';
  }

  solve(budget) {
    this.budget = budget;
    for (let r = 0; r < this.H; r++) this.enqueue(r);
    for (let c = 0; c < this.W; c++) this.enqueue(this.H + c);
    if (!this.propagate()) return false;
    if (this.unknown === 0) return true;
    // Probing rounds: cheap and very strong on the 40-50 tier; cap by size.
    const maxRounds = this.W * this.H <= 2600 ? 12 : 3;
    for (let round = 0; round < maxRounds; round++) {
      const before = this.unknown;
      const f = this.probeRound();
      if (f < 0) return false;
      if (this.unknown === 0) return true;
      if (this.unknown >= before) break;
    }
    if (this.unknown === 0) return true;
    // DFS only helps when probing leaves few unknowns; otherwise it
    // cannot finish and would just burn the wall.
    if (this.unknown > 120) return false;
    return this.search() === 'solved';
  }
}

function gridToText(grid, W, H) {
  let out = '';
  for (let r = 0; r < H; r++) {
    for (let c = 0; c < W; c++) {
      out += grid[r * W + c] === FILLED ? '#' : '.';
    }
    out += '\n';
  }
  return out;
}

function nodeBudgetFor(area) {
  if (area <= 700) return 100000;
  if (area <= 2600) return 400000;
  // Large puzzles: DFS only helps when probing leaves few unknowns;
  // otherwise a big budget just burns the wall. Fail fast.
  return 3000;
}

function main() {
  const ids = ['i001', 'i002', 'i003', 'i004', 'i005', 'i006', 'i007', 'i008', 'i009', 'i010'];
  const puzzles = ids.map((id) => {
    const p = parsePuzzle(readFileSync(`${INPUT_DIR}/${id}/puzzle.txt`, 'utf8'));
    return { id, ...p };
  });
  // Smallest first so the budget is spent where it is cheapest.
  puzzles.sort((a, b) => a.W * a.H - b.W * b.H);
  const outputs = new Map();
  for (const p of puzzles) {
    const solver = new Solver(p.W, p.H, p.rows, p.cols);
    const ok = solver.solve(nodeBudgetFor(p.W * p.H));
    outputs.set(p.id, gridToText(solver.grid, p.W, p.H));
  }
  for (const id of ids) {
    mkdirSync(`${OUTPUT_DIR}/${id}`, { recursive: true });
    writeFileSync(`${OUTPUT_DIR}/${id}/solution.txt`, outputs.get(id));
  }
}

main();
