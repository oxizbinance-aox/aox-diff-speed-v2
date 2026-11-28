// main.ts — Diff Speed v2 Round 2 (streaming rewrite).
//
// Reads /input/cases.json (or $MAKEFUN_INPUT_DIR/cases.json outside a
// container), solves every case in a single WASM call, and writes
// /output/answers.json (or $MAKEFUN_OUTPUT_DIR/answers.json).
// Paths resolve from the environment, never from process.cwd().
import { readFileSync, writeFileSync, mkdirSync } from 'node:fs';
import { join } from 'node:path';
import { solveAll } from './solve.js';

const inputDir = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const outputDir = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

let casesBuf;
try {
  casesBuf = readFileSync(join(inputDir, 'cases.json'));
} catch (err) {
  console.error(`diff-speed-v2: cannot read ${join(inputDir, 'cases.json')}: ${err.message}`);
  process.exit(1);
}
mkdirSync(outputDir, { recursive: true });
let outBuf;
try {
  outBuf = solveAll(casesBuf);
} catch (err) {
  console.error(`diff-speed-v2: solve failed: ${err.message}`);
  process.exit(1);
}
writeFileSync(join(outputDir, 'answers.json'), outBuf);
