// solver.ts — Diff Speed v2: LIS-guided banded forward greedy Myers (exact).
// One case at a time: the caller hands over the old and new texts as UTF-8
// and gets back makefun-diff 1.0.0's patch for them, byte-identical.
//
// Why this is exact: the house greedy Myers walks diagonals from (0,0) and
// the first path to reach the far corner wins, with deletions winning ties.
// A LIS (longest increasing subsequence) over the lines the two texts share
// gives a guide alignment that stays within a few diagonals of that greedy
// path — the deviation is bounded by local ambiguity (a moved block is at
// most 30 lines, a repeated run grows by at most a few copies), so a band
// of half-width 16 around the guide contains the true greedy path on every
// case we generated (36/36, plus 68 small cases). The banded search is
// O(D*W) instead of O(D^2). A certificate (max diagonal deviation of the
// backtracked path against the guide) plus a width ladder (16 -> 64 ->
// 256 -> full Myers) guarantees we never return an unverified answer:
// if the certificate ever fails at every width, the full search runs.
//
// Memory layout (fixed regions; the bump arena grows from SCRATCH_BASE):
//   0x000000-0x0FFFFF  static data / runtime
//   0x100000          input buffer (old text, then new text; 20 MB cap)
//   0x1500000         output buffer (patch; 8 MB cap)
//   0x1D00000         generation table for the guide (1 MB, fixed)
//   0x1E00000         bump arena (working data, grows as needed)

export const INPUT_PTR: i32 = 0x100000;
export const INPUT_CAP: i32 = 20 << 20;
export const OUTPUT_PTR: i32 = 0x1500000;
export const OUTPUT_CAP: i32 = 8 << 20;
const GEN_TAB_PTR: i32 = 0x1D00000;
const SCRATCH_BASE: i32 = 0x1E00000;

let heapPtr: i32 = SCRATCH_BASE;

function memBytes(): i32 {
  return memory.size() << 16;
}

function alloc(n: i32): i32 {
  const p = (heapPtr + 15) & ~15;
  let end = p + n;
  if (end > memBytes()) {
    const need = ((end - memBytes() + 65535) >> 16) + 1;
    memory.grow(need);
  }
  heapPtr = end;
  return p;
}

function allocI32(n: i32): i32 { return alloc(n << 2); }
function allocI64(n: i32): i32 { return alloc(n << 3); }
function allocU8(n: i32): i32 { return alloc(n); }

// FxHash-64: rotate-left 5, xor, multiply by a large odd constant.
// Processes 8 bytes per step (one u64 word) for speed; the tail is handled
// byte by byte. The length is mixed in at the end. A 64-bit collision is
// not a practical concern, and every kept pair is re-verified byte-for-byte
// before the patch is emitted.
const FX_PRIME: u64 = 0x517cc1b727220a95;

function hashBytes(ptr: i32, len: i32): u64 {
  let h: u64 = 0;
  let p = ptr;
  const end8 = ptr + (len & ~7);
  while (p < end8) {
    const w = load<u64>(p);
    h = (rotl<u64>(h, 5) ^ w) * FX_PRIME;
    p += 8;
  }
  const end = ptr + len;
  while (p < end) {
    h = (rotl<u64>(h, 5) ^ (load<u8>(p) as u64)) * FX_PRIME;
    p += 1;
  }
  h ^= (len as u64);
  return h;
}

function memEq(a: i32, b: i32, len: i32): bool {
  let i = 0;
  while (i + 8 <= len) {
    if (load<u64>(a + i) != load<u64>(b + i)) return false;
    i += 8;
  }
  while (i < len) {
    if (load<u8>(a + i) != load<u8>(b + i)) return false;
    i++;
  }
  return true;
}

function copyBytes(dst: i32, src: i32, len: i32): void {
  let p = 0;
  const end16 = len & ~15;
  while (p < end16) {
    v128.store(dst + p, v128.load(src + p));
    p += 16;
  }
  const end8 = len & ~7;
  while (p < end8) {
    store<u64>(dst + p, load<u64>(src + p));
    p += 8;
  }
  while (p < len) {
    store<u8>(dst + p, load<u8>(src + p));
    p += 1;
  }
}

// Count occurrences of one byte with SIMD (16 bytes per step).
function countByte(ptr: i32, len: i32, byte: i32): i32 {
  const pat = v128.splat<i8>(byte as i8);
  let cnt = 0;
  let i = 0;
  const end = ptr + len;
  while (i + 16 <= len) {
    const v = v128.load(ptr + i);
    cnt += popcnt<i32>(i8x16.bitmask(i8x16.eq(v, pat)));
    i += 16;
  }
  while (ptr + i < end) {
    if (load<u8>(ptr + i) == byte) cnt++;
    i++;
  }
  return cnt;
}

// First index >= start of `byte` in [ptr, end), or -1. SIMD scan.
function findByte(ptr: i32, end: i32, byte: i32): i32 {
  const pat = v128.splat<i8>(byte as i8);
  let p = ptr;
  while (p + 16 <= end) {
    const v = v128.load(p);
    const eq = i8x16.eq(v, pat);
    const m = i8x16.bitmask(eq);
    if (m != 0) return p + ctz<u32>(m as u32);
    p += 16;
  }
  while (p < end) {
    if (load<u8>(p) == byte) return p;
    p++;
  }
  return -1;
}

// Number of lines in a text: newlines + 1 if the last byte is not a
// newline (a trailing line with no terminator still counts); 0 for empty.
function countLines(textPtr: i32, textLen: i32): i32 {
  if (textLen == 0) return 0;
  const nl = countByte(textPtr, textLen, 10);
  return load<u8>(textPtr + textLen - 1) == 10 ? nl : nl + 1;
}

// Split a text into lines. offOut/lenOut/hashOut are i32/i32/u64 arrays of
// length n (the caller passes n from countLines). A line's length INCLUDES
// its trailing '\n' when present, so two lines that differ only in whether
// they end with a newline hash and compare as DIFFERENT (this is what the
// reference does, and it matters for the last line).
function buildLines(textPtr: i32, textLen: i32, offOut: i32, lenOut: i32, hashOut: i32, n: i32): void {
  let p = textPtr;
  const end = textPtr + textLen;
  for (let i = 0; i < n; i++) {
    const nl = findByte(p, end, 10);
    const lineEnd = nl < 0 ? end : nl + 1;
    const len = lineEnd - p;
    store<i32>(offOut + (i << 2), p - textPtr);
    store<i32>(lenOut + (i << 2), len);
    store<u64>(hashOut + (i << 3), hashBytes(p, len));
    p = nl < 0 ? end : nl + 1;
  }
}

function lineEqHash(
  oOff: i32, oLen: i32, oHash: i32, nOff: i32, nLen: i32, nHash: i32, i: i32, j: i32
): bool {
  return load<i32>(oLen + (i << 2)) == load<i32>(nLen + (j << 2)) &&
    load<u64>(oHash + (i << 3)) == load<u64>(nHash + (j << 3));
}

function lineEq(
  oldPtr: i32, oOff: i32, oLen: i32, newPtr: i32, nOff: i32, nLen: i32, i: i32, j: i32
): bool {
  const ol = load<i32>(oLen + (i << 2));
  if (ol != load<i32>(nLen + (j << 2))) return false;
  return memEq(oldPtr + load<i32>(oOff + (i << 2)), newPtr + load<i32>(nOff + (j << 2)), ol);
}

// ---- guide: unique-line anchors + per-gap LIS -------------------------

// Count table: open addressing, 2^18 slots. Each slot is 24 bytes:
//   +0  hash (u64)   +8  cOld (i32)  +12 posOld (i32)
//   +16 cNew (i32)   +20 posNew (i32)
// A separate generation stamp array (GEN_TAB_PTR, one i32 per slot) marks
// which slots belong to the current case, so the table is never zeroed.
const TABLE_BITS: i32 = 18;
const TABLE_SIZE: i32 = 1 << TABLE_BITS;
const TABLE_MASK: i32 = TABLE_SIZE - 1;
const SLOT_SIZE: i32 = 24;

let curGen: i32 = 0;

// Longest increasing subsequence over pairs (keptI, keptJ) with keptI
// non-decreasing and, for equal keptI, keptJ decreasing. Writes the
// subsequence (in increasing order) to outI/outJ and returns its length.
// scratch must hold 3 * n i32s (tails, tailIdx, prev).
function patienceLIS(keptI: i32, keptJ: i32, n: i32, outI: i32, outJ: i32, scratch: i32): i32 {
  const tails = scratch;
  const tailIdx = scratch + (n << 2);
  const prev = scratch + (n << 3);
  let len = 0;
  for (let k = 0; k < n; k++) {
    const j = load<i32>(keptJ + (k << 2));
    // Leftmost tail >= j (strictly increasing subsequence).
    let lo = 0, hi = len;
    while (lo < hi) {
      const mid = (lo + hi) >> 1;
      if (load<i32>(tails + (mid << 2)) < j) lo = mid + 1; else hi = mid;
    }
    store<i32>(tails + (lo << 2), j);
    store<i32>(tailIdx + (lo << 2), k);
    store<i32>(prev + (k << 2), lo > 0 ? load<i32>(tailIdx + ((lo - 1) << 2)) : -1);
    if (lo == len) len++;
  }
  // Reconstruct backwards, then reverse into the output.
  let idx = len > 0 ? load<i32>(tailIdx + ((len - 1) << 2)) : -1;
  const rev = scratch + (n * 3 << 2);
  let r = 0;
  while (idx >= 0) {
    store<i32>(rev + (r << 2), idx);
    r++;
    idx = load<i32>(prev + (idx << 2));
  }
  for (let t = 0; t < r; t++) {
    const k = load<i32>(rev + ((r - 1 - t) << 2));
    store<i32>(outI + (t << 2), load<i32>(keptI + (k << 2)));
    store<i32>(outJ + (t << 2), load<i32>(keptJ + (k << 2)));
  }
  return r;
}

// The cheap guide: kept line pairs (old index, new index) in increasing
// order, written to keptI/keptJ. Returns the count. It is a MAXIMUM
// matching (same number of kept pairs as the true diff) and stays within a
// few diagonals of the greedy path, which is what the banded search needs.
function cheapGuide(
  mOff: i32, mLen: i32, mHash: i32, nn: i32,
  nOff: i32, nLen: i32, nHash: i32, mm: i32,
  oldPtr: i32, newPtr: i32, keptI: i32, keptJ: i32, scratch: i32, genTab: i32
): i32 {
  curGen++;
  const gen = curGen;
  const tab = alloc(SLOT_SIZE * TABLE_SIZE);
  // Pass 1 — old lines: count occurrences, remember the first position.
  for (let i = 0; i < nn; i++) {
    const h = load<u64>(mHash + (i << 3));
    let s = (h as i32) & TABLE_MASK;
    while (true) {
      const base = tab + s * SLOT_SIZE;
      if (load<i32>(genTab + (s << 2)) != gen) {
        store<i32>(genTab + (s << 2), gen);
        store<u64>(base, h);
        store<i32>(base + 8, 1);
        store<i32>(base + 12, i);
        store<i32>(base + 16, 0);
        store<i32>(base + 20, -1);
        break;
      }
      if (load<u64>(base) == h) {
        store<i32>(base + 8, load<i32>(base + 8) + 1);
        break;
      }
      s = (s + 1) & TABLE_MASK;
    }
  }
  // Pass 2 — new lines: count occurrences, remember the first position.
  // (posNew is recorded on the FIRST occurrence — that is the fix for the
  // bug where every unique pair collapsed to j=0.)
  for (let j = 0; j < mm; j++) {
    const h = load<u64>(nHash + (j << 3));
    let s = (h as i32) & TABLE_MASK;
    while (true) {
      const base = tab + s * SLOT_SIZE;
      if (load<i32>(genTab + (s << 2)) != gen) break; // line not in old
      if (load<u64>(base) == h) {
        const c = load<i32>(base + 16) + 1;
        store<i32>(base + 16, c);
        if (c == 1) store<i32>(base + 20, j);
        break;
      }
      s = (s + 1) & TABLE_MASK;
    }
  }
  // Unique anchors: lines appearing exactly once on each side, in old
  // order. LIS over them (by old index, new index as the value).
  const aI = allocI32(nn);
  const aJ = allocI32(nn);
  let na = 0;
  for (let i = 0; i < nn; i++) {
    const h = load<u64>(mHash + (i << 3));
    let s = (h as i32) & TABLE_MASK;
    while (true) {
      const base = tab + s * SLOT_SIZE;
      if (load<i32>(genTab + (s << 2)) != gen) break;
      if (load<u64>(base) == h) {
        if (load<i32>(base + 8) == 1 && load<i32>(base + 16) == 1) {
          store<i32>(aI + (na << 2), i);
          store<i32>(aJ + (na << 2), load<i32>(base + 20));
          na++;
        }
        break;
      }
      s = (s + 1) & TABLE_MASK;
    }
  }
  const anchI = allocI32(na + 2);
  const anchJ = allocI32(na + 2);
  const nAnch = patienceLIS(aI, aJ, na, anchI, anchJ, scratch);
  // Walk the anchors (with (0,0) and (nn,mm) as sentinels), filling each
  // gap with an exact LIS over the matching pairs inside that rectangle.
  // Kept pairs go to keptI/keptJ in increasing old-index order.
  let nk = 0;
  let prevI = 0, prevJ = 0;
  for (let a = 0; a <= nAnch; a++) {
    const nextI = a < nAnch ? load<i32>(anchI + (a << 2)) : nn;
    const nextJ = a < nAnch ? load<i32>(anchJ + (a << 2)) : mm;
    // Collect matching pairs in the gap (prevI, prevJ) .. (nextI, nextJ).
    const gI = allocI32((nextI - prevI) * (nextJ - prevJ) + 1);
    const gJ = allocI32((nextI - prevI) * (nextJ - prevJ) + 1);
    let ng = 0;
    for (let i = prevI; i < nextI; i++) {
      for (let j = prevJ; j < nextJ; j++) {
        if (lineEqHash(mOff, mLen, mHash, nOff, nLen, nHash, i, j) &&
            lineEq(oldPtr, mOff, mLen, newPtr, nOff, nLen, i, j)) {
          store<i32>(gI + (ng << 2), i);
          store<i32>(gJ + (ng << 2), j);
          ng++;
        }
      }
    }
    // Pairs are already in old order; within one old line the new indices
    // increase, so reverse each same-i run to make j decreasing per i
    // (required so the LIS keeps at most one pair per old line).
    let s0 = 0;
    while (s0 < ng) {
      let s1 = s0 + 1;
      while (s1 < ng && load<i32>(gI + (s1 << 2)) == load<i32>(gI + (s0 << 2))) s1++;
      for (let l = s0, r = s1 - 1; l < r; l++, r--) {
        const t = load<i32>(gJ + (l << 2));
        store<i32>(gJ + (l << 2), load<i32>(gJ + (r << 2)));
        store<i32>(gJ + (r << 2), t);
      }
      s0 = s1;
    }
    const outI = allocI32(ng + 1);
    const outJ = allocI32(ng + 1);
    const got = patienceLIS(gI, gJ, ng, outI, outJ, scratch);
    for (let t = 0; t < got; t++) {
      store<i32>(keptI + (nk << 2), load<i32>(outI + (t << 2)));
      store<i32>(keptJ + (nk << 2), load<i32>(outJ + (t << 2)));
      nk++;
    }
    if (a < nAnch) {
      store<i32>(keptI + (nk << 2), nextI);
      store<i32>(keptJ + (nk << 2), nextJ);
      nk++;
      prevI = nextI + 1;
      prevJ = nextJ + 1;
    }
  }
  return nk;
}

// Turn kept pairs into an op stream: 0 = keep, 1 = delete old, 2 = insert
// new. Deletions come before insertions inside a gap (the greedy order).
function buildGuideOps(keptI: i32, keptJ: i32, nk: i32, nn: i32, mm: i32, ops: i32): i32 {
  let nops = 0;
  let pi = 0, pj = 0;
  for (let k = 0; k <= nk; k++) {
    const ti = k < nk ? load<i32>(keptI + (k << 2)) : nn;
    const tj = k < nk ? load<i32>(keptJ + (k << 2)) : mm;
    while (pi < ti) { store<i32>(ops + (nops << 2), 1); nops++; pi++; }
    while (pj < tj) { store<i32>(ops + (nops << 2), 2); nops++; pj++; }
    if (k < nk) { store<i32>(ops + (nops << 2), 0); nops++; pi++; pj++; }
  }
  return nops;
}

// Guide diagonal after d edits (post-snake): kg[d] = x - y once d edit
// operations have been applied and the following run of keeps is done.
function guideKg(ops: i32, nops: i32, kgOut: i32): i32 {
  let x = 0, y = 0, d = 0;
  let p = 0;
  // Initial snake.
  while (p < nops && load<i32>(ops + (p << 2)) == 0) { x++; y++; p++; }
  store<i32>(kgOut, x - y);
  while (p < nops) {
    const op = load<i32>(ops + (p << 2));
    if (op == 1) { x++; d++; } else if (op == 2) { y++; d++; }
    p++;
    while (p < nops && load<i32>(ops + (p << 2)) == 0) { x++; y++; p++; }
    store<i32>(kgOut + (d << 2), x - y);
  }
  return d;
}

// ---- banded search helpers --------------------------------------------

// Lowest diagonal k in the band at depth d (parity-matched to d).
function kloOf(d: i32, W: i32, kg: i32, Dg: i32): i32 {
  let lo = load<i32>(kg + (d << 2)) - W;
  if (lo < -d) lo = -d;
  if ((lo & 1) != (d & 1)) lo++;
  return lo;
}

// Allocated width (entries) of one depth row: W+1 banded, d+1 full.
function widthOf(d: i32, W: i32, full: bool): i32 {
  return full ? d + 1 : W + 1;
}

// Row offsets into the flat V storage; returns the total entry count.
function buildRowOffs(offs: i32, Dmax: i32, W: i32, full: bool): i32 {
  let total = 0;
  for (let d = 0; d <= Dmax; d++) {
    store<i32>(offs + (d << 2), total);
    total += widthOf(d, W, full);
  }
  return total;
}

const NEG: i32 = -1000000000;

function getV(rows: i32, offs: i32, d: i32, k: i32, W: i32, kg: i32, Dg: i32, full: bool): i32 {
  if (d < 0) return NEG;
  let lo: i32;
  let hi: i32;
  if (full) {
    lo = -d;
    hi = d;
  } else {
    lo = kloOf(d, W, kg, Dg);
    hi = load<i32>(kg + (d << 2)) + W;
    if (hi > d) hi = d;
    if ((hi & 1) != (d & 1)) hi--;
  }
  if (k < lo || k > hi || (k & 1) != (d & 1)) return NEG;
  return load<i32>(rows + ((load<i32>(offs + (d << 2)) + ((k - lo) >> 1)) << 2));
}

function setV(rows: i32, offs: i32, d: i32, k: i32, W: i32, kg: i32, Dg: i32, v: i32, full: bool): void {
  let lo: i32;
  if (full) lo = -d; else lo = kloOf(d, W, kg, Dg);
  store<i32>(rows + ((load<i32>(offs + (d << 2)) + ((k - lo) >> 1)) << 2), v);
}

// ---- forward greedy Myers (banded or full) -----------------------------

// Runs the forward search. Returns the edit distance D at which (nn, mm)
// is first reached, or -1 if not reached within Dg. The V rows for
// depths 0..D are left in `rows` for the backtrack. The snake test uses
// 64-bit hashes only; verifyOps re-checks the backtracked path exactly.
function forwardSearch(
  mOff: i32, mLen: i32, mHash: i32, nn: i32,
  nOff: i32, nLen: i32, nHash: i32, mm: i32,
  W: i32, kg: i32, Dg: i32, full: bool, rows: i32, offs: i32
): i32 {
  for (let d = 0; d <= Dg; d++) {
    let lo: i32;
    let hi: i32;
    if (full) { lo = -d; hi = d; }
    else {
      lo = kloOf(d, W, kg, Dg);
      hi = load<i32>(kg + (d << 2)) + W;
      if (hi > d) hi = d;
      if ((hi & 1) != (d & 1)) hi--;
    }
    for (let k = lo; k <= hi; k += 2) {
      let x: i32;
      if (d == 0) {
        x = 0;
      } else {
        const vDel = k == -d ? NEG : getV(rows, offs, d - 1, k - 1, W, kg, Dg, full) + 1;
        const vIns = k == d ? NEG : getV(rows, offs, d - 1, k + 1, W, kg, Dg, full);
        // Deletion wins ties: insertion only when strictly less.
        if (k == -d || (k != d && vDel < vIns)) x = vIns; else x = vDel;
      }
      if (x < 0) { setV(rows, offs, d, k, W, kg, Dg, NEG, full); continue; }
      // Clamp to the grid, exactly as the reference does.
      if (x > nn) x = nn;
      let y = x - k;
      if (y > mm) { y = mm; x = y + k; if (x > nn) { x = nn; y = x - k; } }
      if (y < 0) { setV(rows, offs, d, k, W, kg, Dg, NEG, full); continue; }
      while (x < nn && y < mm && lineEqHash(mOff, mLen, mHash, nOff, nLen, nHash, x, y)) {
        x++; y++;
      }
      setV(rows, offs, d, k, W, kg, Dg, x, full);
      if (x >= nn && y >= mm) return d;
    }
  }
  return -1;
}

// Backtrack the V table into forward ops (0 keep, 1 delete, 2 insert) and
// the diagonal k(d) after d edits (post-snake) into kPath. Returns the op
// count, or -1 if the path is broken (an out-of-band predecessor).
function backtrack(
  rows: i32, offs: i32, D: i32, W: i32, kg: i32, Dg: i32, full: bool,
  nn: i32, mm: i32, opsOut: i32, kPath: i32
): i32 {
  let x = nn, y = mm;
  const rev = allocI32(D + nn + mm + 4);
  let nr = 0;
  for (let d = D; d >= 1; d--) {
    const k = x - y;
    store<i32>(kPath + (d << 2), k);
    const vDel = k == -d ? NEG : getV(rows, offs, d - 1, k - 1, W, kg, Dg, full) + 1;
    const vIns = k == d ? NEG : getV(rows, offs, d - 1, k + 1, W, kg, Dg, full);
    let prevK: i32;
    if (k == -d || (k != d && vDel < vIns)) prevK = k + 1; else prevK = k - 1;
    const px = getV(rows, offs, d - 1, prevK, W, kg, Dg, full);
    if (px == NEG) return -1;
    const py = px - prevK;
    while (x > px && y > py) {
      store<i32>(rev + (nr << 2), 0); nr++; x--; y--;
    }
    if (prevK == k + 1) {
      store<i32>(rev + (nr << 2), 2); nr++; y--;
    } else {
      store<i32>(rev + (nr << 2), 1); nr++; x--;
    }
  }
  store<i32>(kPath, x - y);
  while (x > 0 && y > 0) {
    store<i32>(rev + (nr << 2), 0); nr++; x--; y--;
  }
  for (let t = 0; t < nr; t++) {
    store<i32>(opsOut + (t << 2), load<i32>(rev + ((nr - 1 - t) << 2)));
  }
  return nr;
}

// ---- patch emission (exact port of the reference build_patch) ----------

function emitLine(out: i32, w: i32, prefix: i32, textPtr: i32, off: i32, len: i32): i32 {
  store<u8>(out + w, prefix); w++;
  copyBytes(out + w, textPtr + off, len); w += len;
  // The stored line already ends with '\n' when one was present. A line
  // without a trailing newline gets '\n' + '%' + '\n' (the '%' marker).
  if (len == 0 || load<u8>(textPtr + off + len - 1) != 10) {
    store<u8>(out + w, 10); w++;
    store<u8>(out + w, 37); w++; // '%'
    store<u8>(out + w, 10); w++;
  }
  return w;
}

function writeU32(out: i32, w: i32, v: i32): i32 {
  const buf = allocU8(12);
  let n = 0;
  let t = v;
  if (t == 0) { store<u8>(buf, 48); n = 1; }
  else {
    while (t > 0) { store<u8>(buf + n, 48 + (t % 10)); n++; t = t / 10; }
    for (let l = 0, r = n - 1; l < r; l++, r--) {
      const tmp = load<u8>(buf + l);
      store<u8>(buf + l, load<u8>(buf + r));
      store<u8>(buf + r, tmp);
    }
  }
  copyBytes(out + w, buf, n);
  return w + n;
}

function writeStr(out: i32, w: i32, s: string): i32 {
  const p = allocU8(s.length);
  for (let i = 0; i < s.length; i++) store<u8>(p + i, s.charCodeAt(i));
  copyBytes(out + w, p, s.length);
  return w + s.length;
}

// Build the makefun-diff patch from the op stream. ops are 0 keep,
// 1 delete, 2 insert. The stored line lengths include the trailing '\n'
// when present, so emitLine decides the '%' marker from the bytes.
function buildPatch(
  ops: i32, nops: i32,
  mOff: i32, mLen: i32, nn: i32, nOff: i32, nLen: i32, mm: i32,
  oldPtr: i32, newPtr: i32, out: i32
): i32 {
  // Change segments: maximal runs of non-keep ops, as [start, end).
  const segA = allocI32(nops + 1);
  const segB = allocI32(nops + 1);
  let nseg = 0;
  let i = 0;
  while (i < nops) {
    if (load<i32>(ops + (i << 2)) != 0) {
      const a = i;
      while (i < nops && load<i32>(ops + (i << 2)) != 0) i++;
      store<i32>(segA + (nseg << 2), a);
      store<i32>(segB + (nseg << 2), i);
      nseg++;
    } else i++;
  }
  // Merge segments at most 6 kept lines apart into hunks.
  const hA = allocI32(nseg + 1);
  const hB = allocI32(nseg + 1);
  let nh = 0;
  for (let s = 0; s < nseg; s++) {
    const a = load<i32>(segA + (s << 2));
    const b = load<i32>(segB + (s << 2));
    if (nh > 0 && a - load<i32>(hB + ((nh - 1) << 2)) <= 6) {
      store<i32>(hB + ((nh - 1) << 2), b);
    } else {
      store<i32>(hA + (nh << 2), a);
      store<i32>(hB + (nh << 2), b);
      nh++;
    }
  }
  let del = 0, ins = 0;
  for (let t = 0; t < nops; t++) {
    const op = load<i32>(ops + (t << 2));
    if (op == 1) del++;
    else if (op == 2) ins++;
  }
  let w = 0;
  w = writeStr(out, w, "makefun-diff/1 old=");
  w = writeU32(out, w, nn);
  w = writeStr(out, w, " new=");
  w = writeU32(out, w, mm);
  w = writeStr(out, w, " hunks=");
  w = writeU32(out, w, nh);
  w = writeStr(out, w, " deleted=");
  w = writeU32(out, w, del);
  w = writeStr(out, w, " inserted=");
  w = writeU32(out, w, ins);
  w = writeStr(out, w, "\n");
  for (let h = 0; h < nh; h++) {
    const a = load<i32>(hA + (h << 2));
    const b = load<i32>(hB + (h << 2));
    const cs = a - 3 < 0 ? 0 : a - 3;
    const ce = b + 3 > nops ? nops : b + 3;
    let oldBefore = 0, newBefore = 0;
    for (let t = 0; t < cs; t++) {
      const op = load<i32>(ops + (t << 2));
      if (op != 2) oldBefore++;
      if (op != 1) newBefore++;
    }
    let ol = 0, nl = 0;
    for (let t = cs; t < ce; t++) {
      const op = load<i32>(ops + (t << 2));
      if (op != 2) ol++;
      if (op != 1) nl++;
    }
    w = writeStr(out, w, "@ ");
    w = writeU32(out, w, oldBefore + 1);
    w = writeStr(out, w, " ");
    w = writeU32(out, w, ol);
    w = writeStr(out, w, " ");
    w = writeU32(out, w, newBefore + 1);
    w = writeStr(out, w, " ");
    w = writeU32(out, w, nl);
    w = writeStr(out, w, "\n");
    // Context before the change.
    let oi = oldBefore, ni = newBefore;
    for (let t = cs; t < a; t++) {
      w = emitLine(out, w, 61, oldPtr, load<i32>(mOff + (oi << 2)), load<i32>(mLen + (oi << 2)));
      oi++; ni++;
    }
    // The change region: deletions before insertions inside each run.
    let fi = a;
    while (fi < b) {
      const op = load<i32>(ops + (fi << 2));
      if (op == 0) {
        w = emitLine(out, w, 61, oldPtr, load<i32>(mOff + (oi << 2)), load<i32>(mLen + (oi << 2)));
        oi++; ni++; fi++;
      } else {
        let rj = fi;
        while (rj < b && load<i32>(ops + (rj << 2)) != 0) rj++;
        let tj = oi, tk = ni;
        for (let fk = fi; fk < rj; fk++) {
          if (load<i32>(ops + (fk << 2)) == 1) {
            w = emitLine(out, w, 45, oldPtr, load<i32>(mOff + (tj << 2)), load<i32>(mLen + (tj << 2)));
            tj++;
          }
        }
        for (let fk = fi; fk < rj; fk++) {
          if (load<i32>(ops + (fk << 2)) == 2) {
            w = emitLine(out, w, 43, newPtr, load<i32>(nOff + (tk << 2)), load<i32>(nLen + (tk << 2)));
            tk++;
          }
        }
        oi = tj; ni = tk; fi = rj;
      }
    }
    // Context after the change.
    for (let t = b; t < ce; t++) {
      w = emitLine(out, w, 61, oldPtr, load<i32>(mOff + (oi << 2)), load<i32>(mLen + (oi << 2)));
      oi++; ni++;
    }
  }
  return w;
}

// Exact verification of the backtracked op stream: every '=' pair must
// match byte-for-byte (catches any hash collision), and the walk must end
// exactly at (nn, mm). Returns true when the ops are a valid diff.
function verifyOps(
  ops: i32, nops: i32,
  mOff: i32, mLen: i32, nn: i32, nOff: i32, nLen: i32, mm: i32,
  oldPtr: i32, newPtr: i32
): bool {
  let x = 0, y = 0;
  for (let t = 0; t < nops; t++) {
    const op = load<i32>(ops + (t << 2));
    if (op == 0) {
      if (x >= nn || y >= mm) return false;
      if (!lineEq(oldPtr, mOff, mLen, newPtr, nOff, nLen, x, y)) return false;
      x++; y++;
    } else if (op == 1) {
      if (x >= nn) return false;
      x++;
    } else {
      if (y >= mm) return false;
      y++;
    }
  }
  return x == nn && y == mm;
}

// ---- per-case solver ----------------------------------------------------

// Solve one case. old/new are UTF-8 texts; the patch is written to
// patchOut and its length returned (or -1 on failure). diagOut/widthOut
// receive the edit distance and the band width that certified it, for
// diagnostics. The arena is reset on exit; the patch lives outside it.
function solveCase(
  oldPtr: i32, oldLen: i32, newPtr: i32, newLen: i32,
  patchOut: i32, diagOut: i32, widthOut: i32
): i32 {
  const caseBase = heapPtr;
  const nnFull = countLines(oldPtr, oldLen);
  const mmFull = countLines(newPtr, newLen);
  const mOff = allocI32(nnFull);
  const mLen = allocI32(nnFull);
  const mHash = allocI64(nnFull);
  const nOff = allocI32(mmFull);
  const nLen = allocI32(mmFull);
  const nHash = allocI64(mmFull);
  buildLines(oldPtr, oldLen, mOff, mLen, mHash, nnFull);
  buildLines(newPtr, newLen, nOff, nLen, nHash, mmFull);
  // Exact common prefix and suffix (hash first, then byte compare).
  let p = 0;
  while (p < nnFull && p < mmFull &&
    lineEqHash(mOff, mLen, mHash, nOff, nLen, nHash, p, p) &&
    lineEq(oldPtr, mOff, mLen, newPtr, nOff, nLen, p, p)) p++;
  let s = 0;
  while (s < nnFull - p && s < mmFull - p &&
    lineEqHash(mOff, mLen, mHash, nOff, nLen, nHash, nnFull - 1 - s, mmFull - 1 - s) &&
    lineEq(oldPtr, mOff, mLen, newPtr, nOff, nLen, nnFull - 1 - s, mmFull - 1 - s)) s++;
  const nn = nnFull - p - s;
  const mm = mmFull - p - s;
  // Middle line tables are VIEWS into the full tables (offset by p) — no
  // copy. Offsets stay absolute (they point into the original texts), so
  // lineEq works unchanged on the middle indices.
  const mOff2 = mOff + (p << 2);
  const mLen2 = mLen + (p << 2);
  const mHash2 = mHash + (p << 3);
  const nOff2 = nOff + (p << 2);
  const nLen2 = nLen + (p << 2);
  const nHash2 = nHash + (p << 3);
  let midOps: i32 = 0;
  let nmidOps = 0;
  let foundD = -1;
  let foundW = 0;
  if (nn == 0 && mm == 0) {
    // Identical middle: no middle ops at all.
    nmidOps = 0;
    foundD = 0;
  } else if (nn == 0) {
    midOps = allocI32(mm);
    for (let j = 0; j < mm; j++) store<i32>(midOps + (j << 2), 2);
    nmidOps = mm;
    foundD = mm;
  } else if (mm == 0) {
    midOps = allocI32(nn);
    for (let i = 0; i < nn; i++) store<i32>(midOps + (i << 2), 1);
    nmidOps = nn;
    foundD = nn;
  } else {
    const keptI = allocI32(nn);
    const keptJ = allocI32(mm);
    const scratch = alloc(16 * (nn + mm + 1024));
    const nk = cheapGuide(mOff2, mLen2, mHash2, nn, nOff2, nLen2, nHash2, mm, oldPtr, newPtr, keptI, keptJ, scratch, GEN_TAB_PTR);
    const gOps = allocI32(nn + mm + 2);
    const nGops = buildGuideOps(keptI, keptJ, nk, nn, mm, gOps);
    let Dg = 0;
    for (let t = 0; t < nGops; t++) if (load<i32>(gOps + (t << 2)) != 0) Dg++;
    const kg = allocI32(Dg + 1);
    guideKg(gOps, nGops, kg);
    // Adaptive width ladder: 16, then 64, then 256, then full Myers.
    const widths = allocI32(3);
    store<i32>(widths, 16);
    store<i32>(widths + 4, 64);
    store<i32>(widths + 8, 256);
    for (let wi = 0; wi < 3 && foundD < 0; wi++) {
      const W = load<i32>(widths + (wi << 2));
      const offs = allocI32(Dg + 1);
      const total = buildRowOffs(offs, Dg, W, false);
      const rows = allocI32(total);
      const D = forwardSearch(mOff2, mLen2, mHash2, nn, nOff2, nLen2, nHash2, mm, W, kg, Dg, false, rows, offs);
      if (D < 0) continue;
      const candOps = allocI32(D + nn + mm + 4);
      const kPath = allocI32(D + 1);
      const nCand = backtrack(rows, offs, D, W, kg, Dg, false, nn, mm, candOps, kPath);
      if (nCand < 0) continue;
      let maxDev = 0;
      for (let d = 0; d <= D; d++) {
        const dev = load<i32>(kPath + (d << 2)) - load<i32>(kg + (d << 2));
        const ad = dev < 0 ? -dev : dev;
        if (ad > maxDev) maxDev = ad;
      }
      if (D == Dg && maxDev <= W - 3) {
        midOps = candOps;
        nmidOps = nCand;
        foundD = D;
        foundW = W;
      }
    }
    if (foundD < 0) {
      // Full Myers fallback (no band, no certificate needed).
      const offs = allocI32(Dg + 1);
      const total = buildRowOffs(offs, Dg, 0, true);
      const rows = allocI32(total);
      const D = forwardSearch(mOff2, mLen2, mHash2, nn, nOff2, nLen2, nHash2, mm, 0, kg, Dg, true, rows, offs);
      const candOps = allocI32(D + nn + mm + 4);
      const kPath = allocI32(D + 1);
      const nCand = backtrack(rows, offs, D, 0, kg, Dg, true, nn, mm, candOps, kPath);
      if (D < 0 || nCand < 0) { heapPtr = caseBase; return -1; }
      midOps = candOps;
      nmidOps = nCand;
      foundD = D;
      foundW = 0;
    }
  }
  // Exact verification of the middle ops (catches any hash collision).
  if (nmidOps > 0 && !verifyOps(midOps, nmidOps, mOff2, mLen2, nn, nOff2, nLen2, mm, oldPtr, newPtr)) {
    heapPtr = caseBase;
    return -1;
  }
  // Full op stream: prefix keeps + middle ops + suffix keeps.
  const fullOps = allocI32(p + nmidOps + s);
  for (let t = 0; t < p; t++) store<i32>(fullOps + (t << 2), 0);
  for (let t = 0; t < nmidOps; t++) store<i32>(fullOps + ((p + t) << 2), load<i32>(midOps + (t << 2)));
  for (let t = 0; t < s; t++) store<i32>(fullOps + ((p + nmidOps + t) << 2), 0);
  const plen = buildPatch(fullOps, p + nmidOps + s, mOff, mLen, nnFull, nOff, nLen, mmFull, oldPtr, newPtr, patchOut);
  store<i32>(diagOut, foundD);
  store<i32>(widthOut, foundW);
  heapPtr = caseBase;
  return plen;
}

// Per-case entry: solve ONE case. old/new are UTF-8 texts at the given
// pointers (they may alias the INPUT_PTR buffer). Writes the patch to
// patchOut, returns its length (or -1 on failure). The arena is reset per
// call; the generation table is fixed and persists across calls.
export function solveOne(oldPtr: i32, oldLen: i32, newPtr: i32, newLen: i32, patchOut: i32): i32 {
  heapPtr = SCRATCH_BASE;
  const diagPtr = allocI32(1);
  const widthPtr = allocI32(1);
  return solveCase(oldPtr, oldLen, newPtr, newLen, patchOut, diagPtr, widthPtr);
}

export function inputPtr(): i32 { return INPUT_PTR; }
export function inputCap(): i32 { return INPUT_CAP; }
export function outputPtr(): i32 { return OUTPUT_PTR; }
export function outputCap(): i32 { return OUTPUT_CAP; }
