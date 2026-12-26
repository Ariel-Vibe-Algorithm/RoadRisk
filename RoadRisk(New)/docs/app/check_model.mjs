// Does model.js give the saved model's numbers?
//   node check_model.mjs data.json model.bin expected.json
// build.py runs it; expected.json holds predict_cells' expected accidents per year (segment x cell).
import { readFileSync } from "node:fs";
import vm from "node:vm";

vm.runInThisContext(readFileSync(new URL("model.js", import.meta.url), "utf8"));
const [dataPath, binPath, expPath] = process.argv.slice(2);
const D = JSON.parse(readFileSync(dataPath, "utf8"));
const b = readFileSync(binPath), buf = b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength);
const t0 = performance.now();
const got = RRModel.run(RRModel.load(buf), D);
const ms = performance.now() - t0;
const exp = JSON.parse(readFileSync(expPath, "utf8")).flat();
let worst = 0;
exp.forEach((e, i) => { worst = Math.max(worst, Math.abs(got[i] - e) / Math.max(Math.abs(e), 1e-6)); });
console.log(`model.js: ${got.length} cells in ${ms.toFixed(0)} ms; largest relative difference from predict_cells: ${worst.toExponential(1)}`);
if (got.length !== exp.length || !(worst < 1e-9)) process.exit(1);
