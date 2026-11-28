// Diff Speed v2 — Round 2 (streaming rewrite).
//
// Single-pass fused solver: the driver hands over the whole cases.json as
// raw bytes and one WASM call does everything — JSON scan, unescape, line
// split, hash, LIS-guided banded Myers, patch emit — writing the final
// answers.json bytes straight to the output buffer. No JSON.parse, no
// JSON.stringify, no TextEncoder/TextDecoder anywhere in the hot path.
//
// Algorithm (exact — reproduces the house greedy Myers tie-break):
//   lines split on '\n' only; a line's length includes its trailing '\n'.
//   common prefix, then common suffix, is trimmed. A guide alignment comes
//   from unique-line anchors plus an exact LIS inside each gap; the forward
//   greedy search is restricted to a band of half-width W around the guide
//   (ladder 4 -> 8 -> 16 -> 64 -> 256 -> full). The backtracked path is
//   certified: if its largest diagonal deviation from the guide is <= W,
//   the banded result IS the full-search result. Otherwise W grows. The
//   kept pairs are re-verified byte-for-byte before the patch is emitted,
//   so a 64-bit hash collision can never silently corrupt an answer.
//
// Memory layout (fixed regions; the bump arena grows from ARENA_BASE and
// is reset for every solveAll call — nothing is allocated per case from
// the host, and the WASM memory never grows during a run):
//   0x000000-0x0FFFFF  static data / runtime
//   0x100000          input buffer (raw cases.json; 20 MB cap)
//   0x1500000         output buffer (answers.json; 8 MB cap)
//   0x1D00000         generation stamps for the guide table (512 KB)
//   0x1D80000         guide hash table, 2^17 slots x 24 B (3 MB)
//   0x2100000         bump arena (per-run scratch)

export const INPUT_PTR: i32 = 0x100000;
export const INPUT_CAP: i32 = 20 << 20;
export const OUTPUT_PTR: i32 = 0x1500000;
export const OUTPUT_CAP: i32 = 8 << 20;
const GENTAB_PTR: i32 = 0x1D00000;
const HASHTAB_PTR: i32 = 0x1D80000;
const ARENA_BASE: i32 = 0x2100000;

const TABLE_BITS: i32 = 17;
const TABLE_SIZE: i32 = 1 << TABLE_BITS;
const TABLE_MASK: i32 = TABLE_SIZE - 1;
const SLOT_SIZE: i32 = 24;

const FX_PRIME: u64 = 0x100000001b3;
const FX_SEED: u64 = 0xcbf29ce484222325;
const NEG: i32 = -1000000000;

let heapPtr: i32 = ARENA_BASE;
let curGen: i32 = 1;

function memBytes(): i32 {
  return memory.size() << 16;
}

function alloc(n: i32): i32 {
  const p = (heapPtr + 15) & ~15;
  const end = p + n;
  if (end > memBytes()) {
    const need = ((end - memBytes() + 65535) >> 16) + 1;
    if (memory.grow(need) < 0) unreachable();
  }
  heapPtr = end;
  return p;
}

function allocI32(n: i32): i32 { return alloc(n << 2); }
function allocI64(n: i32): i32 { return alloc(n << 3); }
function allocU8(n: i32): i32 { return alloc(n); }

function resetArena(): void {
  heapPtr = ARENA_BASE;
}

// ---- 64-bit FxHash (rotate-left 5, xor, multiply) ----
// One step per 8-byte word, one per tail byte; the length is mixed in at
// the end of a line so two lines of different length never hash equal
// just because one is a prefix of the other.

@inline
function fxStep(h: u64, w: u64): u64 {
  return (rotl<u64>(h, 5) ^ w) * FX_PRIME;
}

// Hash len bytes at ptr, folding into the running state h.
@inline
function hashRun(ptr: i32, len: i32, h: u64): u64 {
  let p = 0;
  const end8 = len & ~7;
  while (p < end8) {
    h = fxStep(h, load<u64>(ptr + p));
    p += 8;
  }
  while (p < len) {
    h = fxStep(h, load<u8>(ptr + p) as u64);
    p += 1;
  }
  return h;
}

// Hash of a whole line (bytes + length mix).
function hashLine(ptr: i32, len: i32): u64 {
  return hashRun(ptr, len, FX_SEED) ^ (len as u64);
}

@inline
function memEq(a: i32, b: i32, len: i32): bool {
  let i = 0;
  while (i + 8 <= len) {
    if (load<u64>(a + i) != load<u64>(b + i)) return false;
    i += 8;
  }
  while (i < len) {
    if (load<u8>(a + i) != load<u8>(b + i)) return false;
    i += 1;
  }
  return true;
}

// Copy len bytes src -> dst, 16 bytes at a time (unaligned v128 is legal).
@inline
function copyBytes(dst: i32, src: i32, len: i32): void {
  let i = 0;
  while (i + 16 <= len) {
    v128.store(dst + i, v128.load(src + i));
    i += 16;
  }
  while (i < len) {
    store<u8>(dst + i, load<u8>(src + i));
    i += 1;
  }
}

// Count occurrences of one byte in [ptr, ptr+len) using SIMD.
@inline
function countByte(ptr: i32, len: i32, byte: i32): i32 {
  const pat = v128.splat<i8>(byte as i8);
  let cnt = 0;
  let i = 0;
  while (i + 16 <= len) {
    cnt += popcnt<i32>(i8x16.bitmask(i8x16.eq(v128.load(ptr + i), pat)));
    i += 16;
  }
  while (i < len) {
    if (load<u8>(ptr + i) == byte) cnt += 1;
    i += 1;
  }
  return cnt;
}

// First index >= start of a byte that is '\\' (0x5C) or '\n' (0x0A) in
// [ptr, end); returns end when there is none. SIMD scan.
@inline
function findSpecial(ptr: i32, end: i32): i32 {
  const bs = v128.splat<i8>(0x5C as i8);
  const nl = v128.splat<i8>(0x0A as i8);
  let p = ptr;
  while (p + 16 <= end) {
    const v = v128.load(p);
    const m = i8x16.bitmask(i8x16.eq(v, bs)) | i8x16.bitmask(i8x16.eq(v, nl));
    if (m != 0) return p + ctz<i32>(m as u32);
    p += 16;
  }
  while (p < end) {
    const c = load<u8>(p);
    if (c == 0x5C || c == 0x0A) return p;
    p += 1;
  }
  return end;
}

// First index >= start of '"' (0x22) in [ptr, end); returns end when
// there is none. One SIMD compare per 16 bytes. A quote is a string
// terminator unless an odd run of backslashes precedes it (checked by
// the caller); the content alphabet has no '"' so that check almost
// never fires.
@inline
function findQuote(ptr: i32, end: i32): i32 {
  const q = v128.splat<i8>(0x22 as i8);
  let p = ptr;
  while (p + 16 <= end) {
    const m = i8x16.bitmask(i8x16.eq(v128.load(p), q));
    if (m != 0) return p + ctz<i32>(m as u32);
    p += 16;
  }
  while (p < end) {
    if (load<u8>(p) == 0x22) return p;
    p += 1;
  }
  return end;
}

// First index >= start of a byte that is '"' (0x22), '\\' (0x5C), or a
// control byte (< 0x20) in [ptr, end); returns end when there is none.
// Used both for the JSON string scan and for patch JSON escaping.
@inline
function findStrSpecial(ptr: i32, end: i32): i32 {
  const q = v128.splat<i8>(0x22 as i8);
  const bs = v128.splat<i8>(0x5C as i8);
  const ctl = v128.splat<i8>(0x20 as i8);
  let p = ptr;
  while (p + 16 <= end) {
    const v = v128.load(p);
    const m = i8x16.bitmask(i8x16.eq(v, q))
      | i8x16.bitmask(i8x16.eq(v, bs))
      | i8x16.bitmask(i8x16.lt_u(v, ctl));
    if (m != 0) return p + ctz<i32>(m as u32);
    p += 16;
  }
  while (p < end) {
    const c = load<u8>(p);
    if (c == 0x22 || c == 0x5C || c < 0x20) return p;
    p += 1;
  }
  return end;
}

// ---- JSON scan ----
// Find every case's old/new string spans in the raw cases.json bytes. A
// span is the escaped content between the quotes. Returns the case count,
// or -1 when the input is malformed. casesOut gets 4 i32s per case:
// oldPtr, oldLen, newPtr, newLen. A string is a key when the next
// non-whitespace byte after it is ':'; the keys "old"/"new" mark the
// following string as that case's text. Key order does not matter.
function scanCases(inPtr: i32, inLen: i32, casesOut: i32): i32 {
  const end = inPtr + inLen;
  let p = inPtr;
  let n = 0;
  let want = 0; // 0 none, 1 old, 2 new
  let haveOld = false;
  let haveNew = false;
  let oldPtr = 0, oldLen = 0, newPtr = 0, newLen = 0;
  while (p < end) {
    if (load<u8>(p) != 0x22) { p += 1; continue; }
    // string starting at p: find its closing quote (a quote preceded by
    // an odd run of backslashes is an escaped quote, not the terminator)
    let q = p + 1;
    let close = -1;
    while (q < end) {
      const r = findQuote(q, end);
      if (r >= end) return -1;
      let b = r - 1, cnt = 0;
      while (b > p && load<u8>(b) == 0x5C) { cnt += 1; b -= 1; }
      if ((cnt & 1) == 0) { close = r; break; }
      q = r + 1;
    }
    if (close < 0) return -1;
    const contentPtr = p + 1;
    const contentLen = close - contentPtr;
    // key or value?
    let t = close + 1;
    while (t < end) {
      const c = load<u8>(t);
      if (c == 0x20 || c == 0x09 || c == 0x0A || c == 0x0D) t += 1;
      else break;
    }
    if (t < end && load<u8>(t) == 0x3A) {
      // key
      if (contentLen == 3
        && load<u8>(contentPtr) == 0x6F && load<u8>(contentPtr + 1) == 0x6C
        && load<u8>(contentPtr + 2) == 0x64) want = 1; // "old"
      else if (contentLen == 3
        && load<u8>(contentPtr) == 0x6E && load<u8>(contentPtr + 1) == 0x65
        && load<u8>(contentPtr + 2) == 0x77) want = 2; // "new"
      else want = 0;
    } else {
      // value string
      if (want == 1) { oldPtr = contentPtr; oldLen = contentLen; haveOld = true; want = 0; }
      else if (want == 2) { newPtr = contentPtr; newLen = contentLen; haveNew = true; want = 0; }
      if (haveOld && haveNew) {
        store<i32>(casesOut + (n << 4), oldPtr);
        store<i32>(casesOut + (n << 4) + 4, oldLen);
        store<i32>(casesOut + (n << 4) + 8, newPtr);
        store<i32>(casesOut + (n << 4) + 12, newLen);
        n += 1;
        haveOld = false;
        haveNew = false;
      }
    }
    p = close + 1;
  }
  return n;
}

// ---- Unescape + line split + hash (one fused pass) ----
// Unescapes one JSON string value into the arena and splits it into
// lines in the same pass. The running FxHash folds every unescaped byte
// as it is written, so there is no second pass over the text. Writes
// textPtr/offPtr/lenPtr/hashPtr to out (4 i32s) and returns the line
// count, or -1 on a malformed escape. A line's length includes its
// trailing '\n' when present; a final line without '\n' still counts.

@inline
function hexVal(c: i32): i32 {
  if (c >= 48 && c <= 57) return c - 48;
  if (c >= 65 && c <= 70) return c - 55;
  if (c >= 97 && c <= 102) return c - 87;
  return -1;
}

@inline
function hex4(p: i32): i32 {
  const a = hexVal(load<u8>(p));
  const b = hexVal(load<u8>(p + 1));
  const c = hexVal(load<u8>(p + 2));
  const d = hexVal(load<u8>(p + 3));
  if (a < 0 || b < 0 || c < 0 || d < 0) return -1;
  return (a << 12) | (b << 8) | (c << 4) | d;
}

function buildText(escPtr: i32, escLen: i32, out: i32): i32 {
  const textPtr = allocU8(escLen + 16);
  const cap = countByte(escPtr, escLen, 0x5C) + 1;
  const offPtr = allocI32(cap);
  const lenPtr = allocI32(cap);
  const hashPtr = allocI64(cap);
  store<i32>(out, textPtr);
  store<i32>(out + 4, offPtr);
  store<i32>(out + 8, lenPtr);
  store<i32>(out + 12, hashPtr);
  const end = escPtr + escLen;
  let p = escPtr;
  let w = textPtr;
  let lineStart = 0;
  let lineLen = 0;
  let h: u64 = FX_SEED;
  let n = 0;
  while (p < end) {
    const q = findSpecial(p, end);
    // clean run [p, q): copy AND hash in a single pass, 8 bytes at a time
    let rp = p;
    const runEnd8 = q - ((q - p) & 7);
    while (rp < runEnd8) {
      const w64 = load<u64>(rp);
      store<u64>(w + (rp - p), w64);
      h = fxStep(h, w64);
      rp += 8;
    }
    while (rp < q) {
      const b = load<u8>(rp);
      store<u8>(w + (rp - p), b);
      h = fxStep(h, b as u64);
      rp += 1;
    }
    const runLen = q - p;
    w += runLen;
    lineLen += runLen;
    p = q;
    if (p >= end) break;
    const c = load<u8>(p);
    if (c == 0x0A) {
      // raw newline: closes the line
      store<u8>(w, 0x0A); w += 1;
      h = fxStep(h, 10);
      lineLen += 1;
      store<i32>(offPtr + (n << 2), lineStart);
      store<i32>(lenPtr + (n << 2), lineLen);
      store<u64>(hashPtr + (n << 3), h ^ (lineLen as u64));
      n += 1;
      lineStart = w - textPtr;
      lineLen = 0;
      h = FX_SEED;
      p += 1;
    } else {
      // escape: p[0] == '\\'
      if (p + 1 >= end) return -1;
      const e = load<u8>(p + 1);
      if (e == 0x6E) { // 'n' -> newline, closes the line
        store<u8>(w, 0x0A); w += 1;
        h = fxStep(h, 10);
        lineLen += 1;
        store<i32>(offPtr + (n << 2), lineStart);
        store<i32>(lenPtr + (n << 2), lineLen);
        store<u64>(hashPtr + (n << 3), h ^ (lineLen as u64));
        n += 1;
        lineStart = w - textPtr;
        lineLen = 0;
        h = FX_SEED;
        p += 2;
      } else if (e == 0x72) { // 'r'
        store<u8>(w, 0x0D); w += 1; h = fxStep(h, 13); lineLen += 1; p += 2;
      } else if (e == 0x22) { // '"'
        store<u8>(w, 0x22); w += 1; h = fxStep(h, 0x22); lineLen += 1; p += 2;
      } else if (e == 0x5C) { // '\\'
        store<u8>(w, 0x5C); w += 1; h = fxStep(h, 0x5C); lineLen += 1; p += 2;
      } else if (e == 0x2F) { // '/'
        store<u8>(w, 0x2F); w += 1; h = fxStep(h, 0x2F); lineLen += 1; p += 2;
      } else if (e == 0x62) { // 'b'
        store<u8>(w, 0x08); w += 1; h = fxStep(h, 8); lineLen += 1; p += 2;
      } else if (e == 0x66) { // 'f'
        store<u8>(w, 0x0C); w += 1; h = fxStep(h, 12); lineLen += 1; p += 2;
      } else if (e == 0x74) { // 't'
        store<u8>(w, 0x09); w += 1; h = fxStep(h, 9); lineLen += 1; p += 2;
      } else if (e == 0x75) { // 'u' -> \uXXXX, maybe a surrogate pair
        if (p + 6 > end) return -1;
        let cp = hex4(p + 2);
        if (cp < 0) return -1;
        p += 6;
        if (cp >= 0xD800 && cp <= 0xDBFF && p + 6 <= end
          && load<u8>(p) == 0x5C && load<u8>(p + 1) == 0x75) {
          const lo = hex4(p + 2);
          if (lo >= 0xDC00 && lo <= 0xDFFF) {
            cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
            p += 6;
          }
        }
        if (cp < 0x80) {
          store<u8>(w, cp); w += 1; h = fxStep(h, cp as u64); lineLen += 1;
        } else if (cp < 0x800) {
          const b0 = 0xC0 | (cp >> 6);
          const b1 = 0x80 | (cp & 0x3F);
          store<u8>(w, b0); h = fxStep(h, b0 as u64);
          store<u8>(w + 1, b1); h = fxStep(h, b1 as u64);
          w += 2; lineLen += 2;
        } else if (cp < 0x10000) {
          const b0 = 0xE0 | (cp >> 12);
          const b1 = 0x80 | ((cp >> 6) & 0x3F);
          const b2 = 0x80 | (cp & 0x3F);
          store<u8>(w, b0); h = fxStep(h, b0 as u64);
          store<u8>(w + 1, b1); h = fxStep(h, b1 as u64);
          store<u8>(w + 2, b2); h = fxStep(h, b2 as u64);
          w += 3; lineLen += 3;
        } else {
          const b0 = 0xF0 | (cp >> 18);
          const b1 = 0x80 | ((cp >> 12) & 0x3F);
          const b2 = 0x80 | ((cp >> 6) & 0x3F);
          const b3 = 0x80 | (cp & 0x3F);
          store<u8>(w, b0); h = fxStep(h, b0 as u64);
          store<u8>(w + 1, b1); h = fxStep(h, b1 as u64);
          store<u8>(w + 2, b2); h = fxStep(h, b2 as u64);
          store<u8>(w + 3, b3); h = fxStep(h, b3 as u64);
          w += 4; lineLen += 4;
        }
      } else {
        // unknown escape: keep the escaped char as-is (lenient)
        store<u8>(w, e); w += 1; h = fxStep(h, e as u64); lineLen += 1; p += 2;
      }
    }
  }
  // final line without a trailing newline
  if (lineLen > 0) {
    store<i32>(offPtr + (n << 2), lineStart);
    store<i32>(lenPtr + (n << 2), lineLen);
    store<u64>(hashPtr + (n << 3), h ^ (lineLen as u64));
    n += 1;
  }
  return n;
}

// ---- Line equality ----

@inline
function lineEqHash(
  aLen: i32, aHash: i32, i: i32,
  bLen: i32, bHash: i32, j: i32
): bool {
  return load<i32>(aLen + (i << 2)) == load<i32>(bLen + (j << 2))
    && load<u64>(aHash + (i << 3)) == load<u64>(bHash + (j << 3));
}

function lineEq(
  aText: i32, aOff: i32, aLen: i32, aHash: i32, i: i32,
  bText: i32, bOff: i32, bLen: i32, bHash: i32, j: i32
): bool {
  const la = load<i32>(aLen + (i << 2));
  if (la != load<i32>(bLen + (j << 2))) return false;
  if (load<u64>(aHash + (i << 3)) != load<u64>(bHash + (j << 3))) return false;
  return memEq(
    aText + load<i32>(aOff + (i << 2)),
    bText + load<i32>(bOff + (j << 2)), la);
}

// ---- Trim ----
// Trim the common prefix and suffix (by line hash). Writes i0, j0, nn, mm
// (trimmed sizes, relative to the full tables) to out (4 i32s).
function trimLines(
  aLen: i32, aHash: i32, nnFull: i32,
  bLen: i32, bHash: i32, mmFull: i32, out: i32
): void {
  let i0 = 0, j0 = 0;
  while (i0 < nnFull && j0 < mmFull
    && lineEqHash(aLen, aHash, i0, bLen, bHash, j0)) { i0 += 1; j0 += 1; }
  let nn = nnFull, mm = mmFull;
  while (nn > i0 && mm > j0
    && lineEqHash(aLen, aHash, nn - 1, bLen, bHash, mm - 1)) { nn -= 1; mm -= 1; }
  store<i32>(out, i0);
  store<i32>(out + 4, j0);
  store<i32>(out + 8, nn - i0);
  store<i32>(out + 12, mm - j0);
}

// ---- Guide: unique-line anchors + per-gap LIS ----

// Patience LIS over (keptI, keptJ) pairs: keptI non-decreasing, keptJ
// decreasing per keptI. Writes the subsequence (increasing order) to
// outI/outJ and returns its length. scratch holds 4*n i32s.
function patienceLIS(
  keptI: i32, keptJ: i32, n: i32,
  outI: i32, outJ: i32, scratch: i32
): i32 {
  if (n == 0) return 0;
  const tails = scratch;
  const tailIdx = scratch + (n << 2);
  const prev = scratch + (n << 3);
  const rev = scratch + (n * 3 << 2);
  let len = 0;
  for (let k = 0; k < n; k++) {
    const j = load<i32>(keptJ + (k << 2));
    let lo = 0, hi = len;
    while (lo < hi) {
      const mid = (lo + hi) >> 1;
      if (load<i32>(tails + (mid << 2)) < j) lo = mid + 1;
      else hi = mid;
    }
    store<i32>(tails + (lo << 2), j);
    store<i32>(tailIdx + (lo << 2), k);
    store<i32>(prev + (k << 2), lo > 0 ? load<i32>(tailIdx + ((lo - 1) << 2)) : -1);
    if (lo == len) len += 1;
  }
  let idx = len > 0 ? load<i32>(tailIdx + ((len - 1) << 2)) : -1;
  let r = 0;
  while (idx >= 0) {
    store<i32>(rev + (r << 2), idx);
    r += 1;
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
// order, written to keptI/keptJ. Returns the count. Uses the fixed
// 2^17-slot hash table (generation-stamped, never zeroed) and the
// caller-provided scratch. A gap whose area is absurdly large is skipped
// (the banded search + certificate still guarantee correctness there).
function cheapGuide(
  mOff: i32, mLen: i32, mHash: i32, nn: i32,
  nOff: i32, nLen: i32, nHash: i32, mm: i32,
  keptI: i32, keptJ: i32, scratch: i32, genTab: i32
): i32 {
  curGen += 1;
  const gen = curGen;
  const tab = HASHTAB_PTR;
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
  for (let j = 0; j < mm; j++) {
    const h = load<u64>(nHash + (j << 3));
    let s = (h as i32) & TABLE_MASK;
    while (true) {
      const base = tab + s * SLOT_SIZE;
      if (load<i32>(genTab + (s << 2)) != gen) break; // not in old
      if (load<u64>(base) == h) {
        const c = load<i32>(base + 16) + 1;
        store<i32>(base + 16, c);
        if (c == 1) store<i32>(base + 20, j);
        break;
      }
      s = (s + 1) & TABLE_MASK;
    }
  }
  // Unique anchors: lines appearing exactly once on each side.
  const aI = allocI32(nn + 1);
  const aJ = allocI32(nn + 1);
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
          na += 1;
        }
        break;
      }
      s = (s + 1) & TABLE_MASK;
    }
  }
  const anchI = allocI32(na + 2);
  const anchJ = allocI32(na + 2);
  const nAnch = patienceLIS(aI, aJ, na, anchI, anchJ, scratch);
  // Walk the anchors (with (nn, mm) as the final sentinel), filling each
  // gap with an exact LIS over the matching pairs inside that rectangle.
  let nk = 0;
  let prevI = 0, prevJ = 0;
  for (let a = 0; a <= nAnch; a++) {
    const nextI = a < nAnch ? load<i32>(anchI + (a << 2)) : nn;
    const nextJ = a < nAnch ? load<i32>(anchJ + (a << 2)) : mm;
    const gapI = nextI - prevI;
    const gapJ = nextJ - prevJ;
    if (gapI > 0 && gapJ > 0) {
      const area = gapI * gapJ;
      if (area <= (1 << 22)) {
        const gI = allocI32(area + 1);
        const gJ = allocI32(area + 1);
        let ng = 0;
        for (let i = prevI; i < nextI; i++) {
          const h = load<u64>(mHash + (i << 3));
          for (let j = nextJ - 1; j >= prevJ; j--) {
            if (load<u64>(nHash + (j << 3)) == h) {
              store<i32>(gI + (ng << 2), i);
              store<i32>(gJ + (ng << 2), j);
              ng += 1;
            }
          }
        }
        const outI = allocI32(ng + 1);
        const outJ = allocI32(ng + 1);
        const got = patienceLIS(gI, gJ, ng, outI, outJ, scratch);
        for (let t = 0; t < got; t++) {
          store<i32>(keptI + (nk << 2), load<i32>(outI + (t << 2)));
          store<i32>(keptJ + (nk << 2), load<i32>(outJ + (t << 2)));
          nk += 1;
        }
      }
    }
    if (a < nAnch) {
      store<i32>(keptI + (nk << 2), nextI);
      store<i32>(keptJ + (nk << 2), nextJ);
      nk += 1;
      prevI = nextI + 1;
      prevJ = nextJ + 1;
    }
  }
  return nk;
}

// Turn kept pairs into an op stream: 0 = keep, 1 = delete old, 2 = insert
// new. Deletions come before insertions inside a gap (the greedy order).
function buildGuideOps(
  keptI: i32, keptJ: i32, nk: i32, nn: i32, mm: i32, ops: i32
): i32 {
  let nops = 0;
  let pi = 0, pj = 0;
  for (let k = 0; k <= nk; k++) {
    const ti = k < nk ? load<i32>(keptI + (k << 2)) : nn;
    const tj = k < nk ? load<i32>(keptJ + (k << 2)) : mm;
    while (pi < ti) { store<i32>(ops + (nops << 2), 1); nops += 1; pi += 1; }
    while (pj < tj) { store<i32>(ops + (nops << 2), 2); nops += 1; pj += 1; }
    if (k < nk) { store<i32>(ops + (nops << 2), 0); nops += 1; pi += 1; pj += 1; }
  }
  return nops;
}

// Guide diagonal after d edits (post-snake): kg[d] = x - y once d edit
// operations have been applied and the following run of keeps is done.
// Returns Dg (the guide's edit distance).
function guideKg(ops: i32, nops: i32, kg: i32): i32 {
  let x = 0, y = 0, d = 0;
  let p = 0;
  while (p < nops && load<i32>(ops + (p << 2)) == 0) { x += 1; y += 1; p += 1; }
  store<i32>(kg, x - y);
  while (p < nops) {
    const op = load<i32>(ops + (p << 2));
    if (op == 1) { x += 1; d += 1; }
    else if (op == 2) { y += 1; d += 1; }
    p += 1;
    while (p < nops && load<i32>(ops + (p << 2)) == 0) { x += 1; y += 1; p += 1; }
    store<i32>(kg + (d << 2), x - y);
  }
  return d;
}

// ---- Banded / full forward greedy Myers ----
// Lowest diagonal k in the band at depth d (parity-matched to d).
@inline
function rowLo(d: i32, W: i32, kg: i32, Dg: i32, full: bool): i32 {
  if (full) return -d;
  const kc = d <= Dg ? load<i32>(kg + (d << 2)) : load<i32>(kg + (Dg << 2));
  let lo = kc - W;
  if (lo < -d) lo = -d;
  if ((lo & 1) != (d & 1)) lo += 1;
  return lo;
}

@inline
function rowHi(d: i32, W: i32, kg: i32, Dg: i32, full: bool): i32 {
  if (full) return d;
  const kc = d <= Dg ? load<i32>(kg + (d << 2)) : load<i32>(kg + (Dg << 2));
  let hi = kc + W;
  if (hi > d) hi = d;
  if ((hi & 1) != (d & 1)) hi -= 1;
  return hi;
}

// Read V[d][k] (NEG when out of band). Used by the backtrack.
function readV(
  rows: i32, offs: i32, d: i32, k: i32,
  W: i32, kg: i32, Dg: i32, full: bool
): i32 {
  if (d < 0) return NEG;
  const lo = rowLo(d, W, kg, Dg, full);
  const hi = rowHi(d, W, kg, Dg, full);
  if (k < lo || k > hi) return NEG;
  return load<i32>(rows + ((load<i32>(offs + (d << 2)) + ((k - lo) >> 1)) << 2));
}

// Row offsets: offs[d] = start index of row d in the flat rows array.
// Returns the total entry count.
function buildRowOffs(offs: i32, Dmax: i32, W: i32, full: bool): i32 {
  let total = 0;
  for (let d = 0; d <= Dmax; d++) {
    store<i32>(offs + (d << 2), total);
    total += full ? d + 1 : W + 1;
  }
  store<i32>(offs + ((Dmax + 1) << 2), total);
  return total;
}

// Forward search. Returns the edit distance D at which (nn, mm) is first
// reached, or -1 if not reached within Dg. The V rows for depths 0..D
// are left in `rows` for the backtrack. The snake test uses 64-bit
// hashes only; verifyOps re-checks the backtracked path exactly.
// Deletion wins ties (insertion only when strictly less), and there is
// no edge-diagonal pruning — exactly the house greedy order.
function forwardSearch(
  mLen: i32, mHash: i32, nn: i32,
  nLen: i32, nHash: i32, mm: i32,
  W: i32, kg: i32, Dg: i32, full: bool,
  rows: i32, offs: i32
): i32 {
  let loPrev = 0, hiPrev = 0;
  for (let d = 0; d <= Dg; d++) {
    const lo = rowLo(d, W, kg, Dg, full);
    const hi = rowHi(d, W, kg, Dg, full);
    const base = load<i32>(offs + (d << 2));
    const basePrev = d > 0 ? load<i32>(offs + ((d - 1) << 2)) : 0;
    for (let k = lo; k <= hi; k += 2) {
      let x: i32;
      if (d == 0) {
        x = 0;
      } else {
        let vDel = NEG, vIns = NEG;
        const km = k - 1, kp = k + 1;
        if (km >= loPrev && km <= hiPrev)
          vDel = load<i32>(rows + ((basePrev + ((km - loPrev) >> 1)) << 2)) + 1;
        if (kp >= loPrev && kp <= hiPrev)
          vIns = load<i32>(rows + ((basePrev + ((kp - loPrev) >> 1)) << 2));
        if (k == -d || (k != d && vDel < vIns)) x = vIns;
        else x = vDel;
      }
      if (x < 0) x = 0;
      let y = x - k;
      if (y > mm) { y = mm; x = y + k; if (x > nn) { x = nn; y = x - k; } }
      if (y < 0) { x = k; y = 0; if (x > nn) { x = nn; y = x - k; } }
      while (x < nn && y < mm
        && lineEqHash(mLen, mHash, x, nLen, nHash, y)) { x += 1; y += 1; }
      store<i32>(rows + ((base + ((k - lo) >> 1)) << 2), x);
      if (x >= nn && y >= mm) return d;
    }
    loPrev = lo;
    hiPrev = hi;
  }
  return -1;
}

// Backtrack. Writes op types (0 '=', 1 '-', 2 '+') in FORWARD order to
// opsOut and the largest diagonal deviation from the guide to maxDevPtr.
// Returns the op count, or -1 if the path is broken (an out-of-band
// predecessor).
function backtrack(
  rows: i32, offs: i32, D: i32, W: i32, kg: i32, Dg: i32, full: bool,
  nn: i32, mm: i32, opsOut: i32, maxDevPtr: i32
): i32 {
  const rev = allocI32(D + nn + mm + 4);
  let nr = 0;
  let x = nn, y = mm;
  let k = nn - mm;
  let maxDev = 0;
  for (let d = D; d >= 1; d--) {
    const kc = d <= Dg ? load<i32>(kg + (d << 2)) : load<i32>(kg + (Dg << 2));
    const dev = k - kc;
    const adev = dev < 0 ? -dev : dev;
    if (adev > maxDev) maxDev = adev;
    let vDel = NEG, vIns = NEG;
    if (k - 1 >= -(d - 1) && k - 1 <= d - 1)
      vDel = readV(rows, offs, d - 1, k - 1, W, kg, Dg, full) + 1;
    if (k + 1 >= -(d - 1) && k + 1 <= d - 1)
      vIns = readV(rows, offs, d - 1, k + 1, W, kg, Dg, full);
    let prevK: i32;
    if (k == -d || (k != d && vDel < vIns)) prevK = k + 1;
    else prevK = k - 1;
    const px = readV(rows, offs, d - 1, prevK, W, kg, Dg, full);
    if (px == NEG) return -1;
    const py = px - prevK;
    while (x > px && y > py) {
      store<i32>(rev + (nr << 2), 0); nr += 1; x -= 1; y -= 1;
    }
    if (prevK == k + 1) {
      store<i32>(rev + (nr << 2), 2); nr += 1; y -= 1;
    } else {
      store<i32>(rev + (nr << 2), 1); nr += 1; x -= 1;
    }
    k = prevK;
  }
  while (x > 0 && y > 0) {
    store<i32>(rev + (nr << 2), 0); nr += 1; x -= 1; y -= 1;
  }
  for (let t = 0; t < nr; t++) {
    store<i32>(opsOut + (t << 2), load<i32>(rev + ((nr - 1 - t) << 2)));
  }
  store<i32>(maxDevPtr, maxDev);
  return nr;
}

// Exact verification of the backtracked op stream: every '=' pair must
// match byte-for-byte (catches any hash collision), and the walk must end
// exactly at (nn, mm). Returns true when the ops are a valid diff.
function verifyOps(
  ops: i32, nops: i32,
  aText: i32, aOff: i32, aLen: i32, aHash: i32, nn: i32,
  bText: i32, bOff: i32, bLen: i32, bHash: i32, mm: i32
): bool {
  let x = 0, y = 0;
  for (let t = 0; t < nops; t++) {
    const op = load<i32>(ops + (t << 2));
    if (op == 0) {
      if (x >= nn || y >= mm) return false;
      if (!lineEq(aText, aOff, aLen, aHash, x, bText, bOff, bLen, bHash, y)) return false;
      x += 1; y += 1;
    } else if (op == 1) {
      if (x >= nn) return false;
      x += 1;
    } else {
      if (y >= mm) return false;
      y += 1;
    }
  }
  return x == nn && y == mm;
}

// ---- Patch emit (directly into the answers JSON, escaped) ----

// Write an ASCII string literal (all chars < 128) to the output.
function writeAscii(out: i32, w: i32, s: string): i32 {
  const p = changetype<usize>(s);
  const n = s.length;
  for (let i = 0; i < n; i++) {
    store<u8>(out + w, load<u16>(p + (i << 1)));
    w += 1;
  }
  return w;
}

// Write a u32 in decimal, no leading zeros.
function writeU32(out: i32, w: i32, v: i32): i32 {
  if (v == 0) { store<u8>(out + w, 48); return w + 1; }
  let digits = 0;
  let tmp = v;
  while (tmp > 0) { tmp /= 10; digits += 1; }
  let p = w + digits - 1;
  tmp = v;
  while (tmp > 0) {
    store<u8>(out + p, 48 + (tmp % 10));
    tmp /= 10;
    p -= 1;
  }
  return w + digits;
}

// Write a patch newline as its JSON escape (backslash + 'n').
function writeJsonNl(out: i32, w: i32): i32 {
  store<u8>(out + w, 0x5C);
  store<u8>(out + w + 1, 0x6E);
  return w + 2;
}

// Copy len bytes at ptr to the output as a JSON string fragment: bytes
// that are '"', '\\', or < 0x20 are escaped; the rest are copied raw.
// Matches JSON.stringify's escaping. Returns the new write position.
function emitEscaped(out: i32, w: i32, ptr: i32, len: i32): i32 {
  const end = ptr + len;
  let p = ptr;
  while (p < end) {
    const q = findStrSpecial(p, end);
    const runLen = q - p;
    if (runLen > 0) {
      copyBytes(out + w, p, runLen);
      w += runLen;
      p = q;
    }
    if (p >= end) break;
    const c = load<u8>(p);
    if (c == 0x22) { // '"'
      store<u8>(out + w, 0x5C); store<u8>(out + w + 1, 0x22); w += 2;
    } else if (c == 0x5C) { // '\\'
      store<u8>(out + w, 0x5C); store<u8>(out + w + 1, 0x5C); w += 2;
    } else if (c == 0x0A) { // '\n'
      store<u8>(out + w, 0x5C); store<u8>(out + w + 1, 0x6E); w += 2;
    } else if (c == 0x0D) { // '\r'
      store<u8>(out + w, 0x5C); store<u8>(out + w + 1, 0x72); w += 2;
    } else if (c == 0x09) { // '\t'
      store<u8>(out + w, 0x5C); store<u8>(out + w + 1, 0x74); w += 2;
    } else if (c == 0x08) { // '\b'
      store<u8>(out + w, 0x5C); store<u8>(out + w + 1, 0x62); w += 2;
    } else if (c == 0x0C) { // '\f'
      store<u8>(out + w, 0x5C); store<u8>(out + w + 1, 0x66); w += 2;
    } else {
      // other control byte: \u00XX (lowercase hex, as JSON.stringify)
      store<u8>(out + w, 0x5C); store<u8>(out + w + 1, 0x75);
      store<u8>(out + w + 2, 0x30); store<u8>(out + w + 3, 0x30);
      const hi = (c >> 4) & 0xF;
      const lo = c & 0xF;
      store<u8>(out + w + 4, hi < 10 ? 48 + hi : 87 + hi);
      store<u8>(out + w + 5, lo < 10 ? 48 + lo : 87 + lo);
      w += 6;
    }
    p += 1;
  }
  return w;
}

// Emit one patch line: prefix byte ('=', '-', '+'), then the line bytes
// (JSON-escaped). A line with no trailing '\n' gets '\n' + '%' + '\n'
// (the '%' marker), escaped as JSON.
function emitLineJson(
  out: i32, w: i32, prefix: i32, textPtr: i32, off: i32, len: i32
): i32 {
  store<u8>(out + w, prefix); w += 1;
  w = emitEscaped(out, w, textPtr + off, len);
  if (len == 0 || load<u8>(textPtr + off + len - 1) != 0x0A) {
    store<u8>(out + w, 0x5C); store<u8>(out + w + 1, 0x6E); w += 2; // \n
    store<u8>(out + w, 0x25); w += 1; // '%'
    store<u8>(out + w, 0x5C); store<u8>(out + w + 1, 0x6E); w += 2; // \n
  }
  return w;
}

// Build the makefun-diff patch from the op stream (trimmed coords) and
// write it JSON-escaped to the output. ops are 0 keep, 1 delete,
// 2 insert. The full line tables are given plus the trim offsets i0/j0.
function buildPatch(
  ops: i32, nops: i32,
  aText: i32, aOff: i32, aLen: i32, nnFull: i32, i0: i32,
  bText: i32, bOff: i32, bLen: i32, mmFull: i32, j0: i32,
  out: i32, w: i32
): i32 {
  // change segments: maximal runs of non-keep ops, as [start, end)
  const segA = allocI32(nops + 1);
  const segB = allocI32(nops + 1);
  let nseg = 0;
  let i = 0;
  while (i < nops) {
    if (load<i32>(ops + (i << 2)) != 0) {
      const a = i;
      while (i < nops && load<i32>(ops + (i << 2)) != 0) i += 1;
      store<i32>(segA + (nseg << 2), a);
      store<i32>(segB + (nseg << 2), i);
      nseg += 1;
    } else i += 1;
  }
  // merge segments at most 6 kept lines apart into hunks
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
      nh += 1;
    }
  }
  // prefix counts over the trimmed ops, computed ONCE (a per-hunk rescan
  // from zero would be quadratic in the number of hunks)
  const oldPos = allocI32(nops + 1);
  const newPos = allocI32(nops + 1);
  store<i32>(oldPos, 0);
  store<i32>(newPos, 0);
  let del = 0, ins = 0;
  for (let t = 0; t < nops; t++) {
    const op = load<i32>(ops + (t << 2));
    if (op == 1) del += 1;
    else if (op == 2) ins += 1;
    store<i32>(oldPos + ((t + 1) << 2),
      load<i32>(oldPos + (t << 2)) + (op == 2 ? 0 : 1));
    store<i32>(newPos + ((t + 1) << 2),
      load<i32>(newPos + (t << 2)) + (op == 1 ? 0 : 1));
  }
  // header: makefun-diff/1 old=N new=M hunks=H deleted=D inserted=I
  w = writeAscii(out, w, "makefun-diff/1 old=");
  w = writeU32(out, w, nnFull);
  w = writeAscii(out, w, " new=");
  w = writeU32(out, w, mmFull);
  w = writeAscii(out, w, " hunks=");
  w = writeU32(out, w, nh);
  w = writeAscii(out, w, " deleted=");
  w = writeU32(out, w, del);
  w = writeAscii(out, w, " inserted=");
  w = writeU32(out, w, ins);
  w = writeJsonNl(out, w);
  for (let h = 0; h < nh; h++) {
    const a = load<i32>(hA + (h << 2));
    const b = load<i32>(hB + (h << 2));
    const cs = a - 3 < 0 ? 0 : a - 3;
    const ce = b + 3 > nops ? nops : b + 3;
    const oldBefore = i0 + load<i32>(oldPos + (cs << 2));
    const newBefore = j0 + load<i32>(newPos + (cs << 2));
    const ol = load<i32>(oldPos + (ce << 2)) - load<i32>(oldPos + (cs << 2));
    const nl = load<i32>(newPos + (ce << 2)) - load<i32>(newPos + (cs << 2));
    w = writeAscii(out, w, "@ ");
    w = writeU32(out, w, oldBefore + 1);
    w = writeAscii(out, w, " ");
    w = writeU32(out, w, ol);
    w = writeAscii(out, w, " ");
    w = writeU32(out, w, newBefore + 1);
    w = writeAscii(out, w, " ");
    w = writeU32(out, w, nl);
    w = writeJsonNl(out, w);
    // context before the change
    let oi = oldBefore, ni = newBefore;
    for (let t = cs; t < a; t++) {
      w = emitLineJson(out, w, 61, aText,
        load<i32>(aOff + (oi << 2)), load<i32>(aLen + (oi << 2)));
      oi += 1; ni += 1;
    }
    // the change region: deletions before insertions inside each run
    let fi = a;
    while (fi < b) {
      const op = load<i32>(ops + (fi << 2));
      if (op == 0) {
        w = emitLineJson(out, w, 61, aText,
          load<i32>(aOff + (oi << 2)), load<i32>(aLen + (oi << 2)));
        oi += 1; ni += 1; fi += 1;
      } else {
        let rj = fi;
        while (rj < b && load<i32>(ops + (rj << 2)) != 0) rj += 1;
        let tj = oi, tk = ni;
        for (let fk = fi; fk < rj; fk++) {
          if (load<i32>(ops + (fk << 2)) == 1) {
            w = emitLineJson(out, w, 45, aText,
              load<i32>(aOff + (tj << 2)), load<i32>(aLen + (tj << 2)));
            tj += 1;
          }
        }
        for (let fk = fi; fk < rj; fk++) {
          if (load<i32>(ops + (fk << 2)) == 2) {
            w = emitLineJson(out, w, 43, bText,
              load<i32>(bOff + (tk << 2)), load<i32>(bLen + (tk << 2)));
            tk += 1;
          }
        }
        oi = tj; ni = tk; fi = rj;
      }
    }
    // context after the change
    for (let t = b; t < ce; t++) {
      w = emitLineJson(out, w, 61, aText,
        load<i32>(aOff + (oi << 2)), load<i32>(aLen + (oi << 2)));
      oi += 1; ni += 1;
    }
  }
  return w;
}

// ---- Per-case solver ----
// Solve one case (old/new as escaped JSON spans) and write the patch
// (JSON-escaped) to the output at position w. Returns the new write
// position, or -1 on failure. The arena is reset on exit.
function solveCaseJson(
  oldEscPtr: i32, oldEscLen: i32,
  newEscPtr: i32, newEscLen: i32,
  out: i32, w: i32
): i32 {
  const caseBase = heapPtr;
  const aOut = allocI32(4);
  const nnFull = buildText(oldEscPtr, oldEscLen, aOut);
  if (nnFull < 0) return -1;
  const aText = load<i32>(aOut);
  const aOff = load<i32>(aOut + 4);
  const aLen = load<i32>(aOut + 8);
  const aHash = load<i32>(aOut + 12);
  const bOut = allocI32(4);
  const mmFull = buildText(newEscPtr, newEscLen, bOut);
  if (mmFull < 0) return -1;
  const bText = load<i32>(bOut);
  const bOff = load<i32>(bOut + 4);
  const bLen = load<i32>(bOut + 8);
  const bHash = load<i32>(bOut + 12);
  // trim the common prefix and suffix
  const trimOut = allocI32(4);
  trimLines(aLen, aHash, nnFull, bLen, bHash, mmFull, trimOut);
  const i0 = load<i32>(trimOut);
  const j0 = load<i32>(trimOut + 4);
  const nn = load<i32>(trimOut + 8);
  const mm = load<i32>(trimOut + 12);
  // trimmed views (pointer arithmetic on the line tables)
  const mOff = aOff + (i0 << 2);
  const mLen = aLen + (i0 << 2);
  const mHash = aHash + (i0 << 3);
  const nOff = bOff + (j0 << 2);
  const nLen = bLen + (j0 << 2);
  const nHash = bHash + (j0 << 3);
  // guide
  const scratch = allocI32((nn + mm + 16) * 4 + 16);
  const keptI = allocI32(nn + mm + 2);
  const keptJ = allocI32(nn + mm + 2);
  const nk = cheapGuide(
    mOff, mLen, mHash, nn, nOff, nLen, nHash, mm,
    keptI, keptJ, scratch, GENTAB_PTR);
  const gOps = allocI32(nn + mm + 2);
  const nops = buildGuideOps(keptI, keptJ, nk, nn, mm, gOps);
  const kg = allocI32(nops + 2);
  const Dg = guideKg(gOps, nops, kg);
  // width ladder: 16 first (the measured guide deviation is at most 6, so
  // a 16-wide band always contains the true greedy path), then wider,
  // then the full search. Starting narrower (4/8) is unsound with the
  // max-deviation certificate: a too-narrow band can find a different
  // minimal path that stays inside the band and certifies wrongly.
  // The certificate (max deviation <= W) plus the byte-exact verify make
  // every accepted answer the true greedy diff.
  const ops = allocI32(nops + nn + mm + 4);
  const offs = allocI32(Dg + 2);
  let foundOps = -1;
  for (let wi = 0; wi < 4; wi++) {
    const isFull = wi == 3;
    const W = isFull ? 0
      : wi == 0 ? 16 : wi == 1 ? 64 : 256;
    const total = buildRowOffs(offs, Dg, W, isFull);
    const rows = allocI32(total + 1);
    const D = forwardSearch(
      mLen, mHash, nn, nLen, nHash, mm,
      W, kg, Dg, isFull, rows, offs);
    if (D < 0) continue;
    const maxDevPtr = allocI32(1);
    const nops2 = backtrack(
      rows, offs, D, W, kg, Dg, isFull, nn, mm, ops, maxDevPtr);
    if (nops2 < 0) continue;
    if (!isFull && load<i32>(maxDevPtr) > W) continue;
    if (!verifyOps(ops, nops2,
      aText, mOff, mLen, mHash, nn,
      bText, nOff, nLen, nHash, mm)) continue;
    foundOps = nops2;
    break;
  }
  if (foundOps < 0) { heapPtr = caseBase; return -1; }
  // The patch is built from the FULL op stream: the trimmed prefix and
  // suffix are keeps, and a hunk's 3 lines of context may reach into
  // them (the first hunk can start before the trimmed region).
  const suf = nnFull - i0 - nn;
  const fullNops = i0 + foundOps + suf;
  const fullOps = allocI32(fullNops + 1);
  for (let t = 0; t < i0; t++) store<i32>(fullOps + (t << 2), 0);
  for (let t = 0; t < foundOps; t++)
    store<i32>(fullOps + ((i0 + t) << 2), load<i32>(ops + (t << 2)));
  for (let t = 0; t < suf; t++)
    store<i32>(fullOps + ((i0 + foundOps + t) << 2), 0);
  w = buildPatch(fullOps, fullNops,
    aText, aOff, aLen, nnFull, 0,
    bText, bOff, bLen, mmFull, 0,
    out, w);
  heapPtr = caseBase;
  return w;
}

// ---- Whole-input entry point ----
// Scan the raw cases.json, solve every case, and write the answers JSON
// array to the output buffer. Returns the output length, or -1.
export function solveAll(inPtr: i32, inLen: i32, outPtr: i32): i32 {
  resetArena();
  const casesOut = allocI32(8192 * 4);
  const nCases = scanCases(inPtr, inLen, casesOut);
  if (nCases < 0) return -1;
  let w = 0;
  store<u8>(outPtr + w, 0x5B); w += 1; // '['
  for (let c = 0; c < nCases; c++) {
    const oldPtr = load<i32>(casesOut + (c << 4));
    const oldLen = load<i32>(casesOut + (c << 4) + 4);
    const newPtr = load<i32>(casesOut + (c << 4) + 8);
    const newLen = load<i32>(casesOut + (c << 4) + 12);
    if (c > 0) { store<u8>(outPtr + w, 0x2C); w += 1; } // ','
    store<u8>(outPtr + w, 0x22); w += 1; // '"'
    const w2 = solveCaseJson(oldPtr, oldLen, newPtr, newLen, outPtr, w);
    if (w2 < 0) return -1;
    w = w2;
    store<u8>(outPtr + w, 0x22); w += 1; // '"'
  }
  store<u8>(outPtr + w, 0x5D); w += 1; // ']'
  return w;
}

export function inputPtr(): i32 { return INPUT_PTR; }
export function inputCap(): i32 { return INPUT_CAP; }
export function outputPtr(): i32 { return OUTPUT_PTR; }
export function outputCap(): i32 { return OUTPUT_CAP; }
