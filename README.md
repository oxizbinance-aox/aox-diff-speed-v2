# Diff Speed v2 — Round 2 (streaming rewrite)

Single-pass streaming solver for the make.fun `diff-speed-01-run-20261126`
competition. One WASM call solves the whole input: the driver hands over
the raw `cases.json` bytes and gets the `answers.json` bytes back.

## How it works

- **No `JSON.parse`, no `JSON.stringify`, no `TextEncoder`/`TextDecoder`.**
  A SIMD-assisted scanner finds each case's `old`/`new` string spans in
  the raw JSON; the unescaper splits lines and folds the FxHash in the
  same pass; the patch is emitted straight into the output buffer with
  JSON escaping on the fly.
- **Exact diff.** Lines split on `\n` only (a line's length includes its
  trailing `\n`); common prefix/suffix trimmed; a LIS guide (unique-line
  anchors + exact LIS inside each gap) steers a banded forward greedy
  Myers search (deletion wins ties, no diagonal pruning — the house
  greedy order). Band ladder 16 → 64 → 256 → full, certified by the
  backtracked path's max diagonal deviation from the guide, and the kept
  pairs are re-verified byte-for-byte before the patch is emitted.
- **Fixed memory.** One 64 MB WASM memory, fixed regions, a bump arena
  reset per case; the guide hash table is generation-stamped and never
  re-zeroed. No per-case allocation from the host, no memory growth in
  the hot path.

## Validation (28 Nov 2026)

- Byte-identical on **104/104** cases: 4 practice + 32 generated from 8
  other drand rounds + 68 small random/edge cases (vs the kit baseline).
- Byte-identical output across two runs (determinism), also from a
  different working directory.

## Speed (local, 4 practice cases, Node 24, this VM)

- Fresh process, gross CPU ≈ 298 ms; null control (`node -e ''`) ≈ 100 ms;
  **net ≈ 198 ms**. In-process phases: read ≈ 6 ms, WASM compile ≈ 4 ms,
  `solveAll` ≈ 94–102 ms, write ≈ 1 ms.
- Round 1 staging measured the same way: gross ≈ 445 ms, net ≈ 345 ms.
  Round 2 is **≈ 1.7× faster (net)**.
- **Not submitted.** The submit gate was net ≤ ~25 ms local (a real shot
  at top-50); 198 ms is ~8× over it. This entry is a genuine improvement
  over Round 1 but not a paid entry.

## Round 1's 3× mystery — solved

The staging build was ~2× slower per `run()` than the prototype for the
same algorithm. Two causes, both measured:

1. **Quadratic `buildPatch` (the big one, ~90 ms of the gap).** The
   Round 1 rewrite dropped the precomputed prefix-count arrays and
   re-scanned the op stream from zero for every hunk — O(hunks × ops),
   ~17M iterations per case. Fixed here with one prefix-count pass.
2. **Measurement artifact.** The "81 ms vs 185 ms" headline compared
   different things (in-process `run()`-only vs end-to-end). Measured
   the same way (fresh process, end to end) the gap was ~270 ms vs
   ~445 ms, not 3×.

A narrow band start (W=4/8) was also tried and **rejected**: with the
max-deviation certificate it can certify a different minimal path in
repeated-line regions (3 of 36 generated cases failed). The ladder
starts at W=16, where the measured guide deviation (≤ 6) leaves margin.

## Build

```sh
# AssemblyScript 0.27.35 (in diff-v2-asc/node_modules)
asc solver.ts --outFile solver.wasm --optimize --runtime stub \
  --enable simd --initialMemory 1024
```

Run locally:

```sh
MAKEFUN_INPUT_DIR=<dir with cases.json> \
MAKEFUN_OUTPUT_DIR=<out dir> node main.ts
```

Repo ≤ 1 MiB. Entry point is `main.ts`; `solve.js` loads `solver.wasm`
once (paths resolve from `import.meta.url`, never from `process.cwd()`).
