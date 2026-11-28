# Diff Speed v2 — LIS-guided banded Myers (exact)

[![make.fun](https://make.fun/badge/competition/diff-speed-01-run-20261126)](https://make.fun/c/diff-speed-01-run-20261126)
[![make.fun](https://make.fun/badge/entries/diff-speed-01-run-20261126)](https://make.fun/c/diff-speed-01-run-20261126)
[![make.fun](https://make.fun/badge/results/diff-speed-01-run-20261126)](https://make.fun/c/diff-speed-01-run-20261126)

Entry for [diff-speed-01-run-20261126](https://make.fun/c/diff-speed-01-run-20261126)
("Diff two texts faster"). The answer is byte-identical to makefun-diff
1.0.0's greedy Myers on every case, and much faster than the house
baseline's plain O(D^2) search.

## The idea

The house greedy Myers walks diagonals from (0,0); the first path to the
far corner wins, deletions winning ties. A longest-increasing-subsequence
(LIS) over the lines the two texts share gives a guide alignment that
stays within a few diagonals of that greedy path: the deviation is bounded
by local ambiguity (a moved block is at most 30 lines, a repeated run
grows by at most a few copies). So a band of half-width 16 around the
guide contains the true greedy path, and searching only that band costs
O(D*W) instead of O(D^2) — roughly 30–60x fewer cell visits.

The guide itself is cheap: unique lines (appearing exactly once on each
side) give anchors via LIS, and each gap between anchors is filled with
an exact LIS over the matching pairs inside that small rectangle. The
result is a maximum matching, so its edit distance D equals the true one.

A certificate guards the band: after the backtrack, the maximum diagonal
deviation of the found path against the guide must be at most W-3, and
the found distance must equal the guide's. If the certificate fails, the
width widens (16 → 64 → 256) and finally a full Myers search runs, so an
unverified answer is never returned. Every backtracked path is also
re-verified byte-for-byte (a hash collision would be caught there).

## Files

- `main.ts` — the driver. Keeps the house contract: reads
  `/input/cases.json`, answers each case alone with `run()` from
  `solve.js`, writes `/output/answers.json`. Paths resolve from
  `import.meta.url` or the `MAKEFUN_*` env dirs, never from
  `process.cwd()`.
- `solve.js` — per-case entry point. Receives the two already-decoded
  strings, encodes them to UTF-8, hands them to the WASM solver, and
  returns the patch string. JSON parsing stays in the driver (native,
  fast).
- `solver.ts` — the WASM source (AssemblyScript). Line split + FxHash,
  exact prefix/suffix trim, cheap guide, banded forward Myers with
  certificate + full fallback, exact verification, patch emission.
- `solver.wasm` — compiled from `solver.ts` with
  `asc --runtime stub --enable simd --optimize --noAssert`.
  Zero imports, pure computation.

## Correctness

Byte-identical to makefun-diff 1.0.0 on 104 cases: the 4 practice cases,
68 small random cases, and 32 cases generated from 8 other public drand
rounds with the competition's own generator. One wrong case would score
zero, so the certificate + full fallback + exact verification are the
point, not an ornament.

## Speed

Local (this VM, CPU time, 4 practice cases): cold ~85 ms, warm ~40 ms
per run, against v1's ~394 ms — about 5–6x faster. The server is roughly
3.3x slower than this VM, so the projected server time is ~200,000 µs
(rank roughly #150). That is well short of the top-50 pay line
(32,900 µs, ~10 ms local), which would need a single-pass streaming
design; this entry is a solid, correct improvement over v1, not a
top-10 contender, and it is reported as such.

## Build

```sh
asc solver.ts --outFile solver.wasm --runtime stub \
  --initialMemory 1024 --maximumMemory 8192 \
  --enable simd --optimize --noAssert
```

Then `node main.ts` with `MAKEFUN_INPUT_DIR` / `MAKEFUN_OUTPUT_DIR`
set (or `/input` and `/output` in the sandbox).
