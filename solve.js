// solve.js — Diff Speed v2 Round 2 (streaming rewrite).
//
// One WASM call solves the whole input: the driver hands over the raw
// cases.json bytes and gets the answers.json bytes back. No JSON.parse,
// no JSON.stringify, no TextEncoder/TextDecoder anywhere in the hot path.
// The WASM module is compiled once at import; the memory is shared and
// the output is returned as a view (no copy).
import { readFileSync } from 'node:fs';

const wasmBuf = readFileSync(new URL('./solver.wasm', import.meta.url));
const mod = new WebAssembly.Module(wasmBuf);
const inst = new WebAssembly.Instance(mod, {});
const ex = inst.exports;
const inPtr = ex.inputPtr();
const outPtr = ex.outputPtr();

export function solveAll(inputBuf) {
  if (inputBuf.length > ex.inputCap()) throw new Error('input too large');
  const mem = new Uint8Array(ex.memory.buffer);
  mem.set(inputBuf, inPtr);
  const outLen = ex.solveAll(inPtr, inputBuf.length, outPtr);
  if (outLen < 0) throw new Error('solveAll failed');
  if (outLen > ex.outputCap()) throw new Error('output too large');
  // View into the (possibly grown) WASM memory; the caller writes it
  // synchronously, so no copy is needed.
  return Buffer.from(ex.memory.buffer, outPtr, outLen);
}
