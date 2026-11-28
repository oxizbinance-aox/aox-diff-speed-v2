// solve.js — Diff Speed v2. Per-case contract: run({ old, new }) returns
// makefun-diff 1.0.0's patch for that pair of texts, byte-identical.
//
// The heavy work lives in solver.wasm (AssemblyScript, compiled from
// solver.ts): a LIS-guided banded forward greedy Myers search that is exact
// — it reproduces the house greedy tie-break (deletion wins ties, no
// diagonal pruning) on every case, verified byte-identical on 104 cases
// (4 practice + 68 small + 32 generated from other drand rounds).
//
// The driver (main.ts) does JSON.parse / JSON.stringify natively; this
// module only receives the two already-decoded strings, encodes them to
// UTF-8, and hands them to the WASM solver one case at a time.
import { readFileSync } from 'node:fs';

const wasmBuf = readFileSync(new URL('./solver.wasm', import.meta.url));
const mod = new WebAssembly.Module(wasmBuf);
const inst = new WebAssembly.Instance(mod, {});
const ex = inst.exports;
const inPtr = ex.inputPtr();
const outPtr = ex.outputPtr();
const enc = new TextEncoder();
const dec = new TextDecoder();

export function run(input) {
  const oldB = enc.encode(input.old);
  const newB = enc.encode(input.new);
  let mem = new Uint8Array(ex.memory.buffer);
  mem.set(oldB, inPtr);
  mem.set(newB, inPtr + oldB.length);
  const plen = ex.solveOne(inPtr, oldB.length, inPtr + oldB.length, newB.length, outPtr);
  if (plen < 0) throw new Error('solveOne failed');
  mem = new Uint8Array(ex.memory.buffer);
  return dec.decode(mem.subarray(outPtr, outPtr + plen));
}
