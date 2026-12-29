// Does match.js put drives on the right road, and keep drives on other roads off the interurban roads?
//   node docs/app/check_match.mjs            (from RoadRisk(New)/; needs roads.bin and data.json)
// Simulated drives on the roads of roads.bin, with GPS noise: an error that drifts (AR(1), 5 m on each
// axis, correlation 0.8 from one second to the next), heading noise 4 degrees, one fix a second.
// Each number is compared with the app's old rule: the nearest line between segment centres, within 500 m.
// These are simulations on the map itself. Real drives can be harder: tunnels, multipath next to
// buildings, roads that OSM maps differently from where they are.
import { readFileSync } from "node:fs";
import vm from "node:vm";

vm.runInThisContext(readFileSync(new URL("match.js", import.meta.url), "utf8"));
const file = p => readFileSync(new URL(p, import.meta.url));
const b = file("roads.bin"), R = RRMatch.load(b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength));
const D = JSON.parse(file("data.json").toString("utf8"));
const M = RRMatch.create(R);

let seed = 20261229;
const rnd = () => { seed |= 0; seed = seed + 0x6D2B79F5 | 0; let t = Math.imul(seed ^ seed >>> 15, 1 | seed); t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296; };
const gauss = () => Math.sqrt(-2 * Math.log(1 - rnd())) * Math.cos(2 * Math.PI * rnd());

/* ---------- the old rule, as index.html had it (km units) ---------- */
const KX = 111.320 * Math.cos(31.5 * Math.PI / 180), KY = 110.900;
const S = D.segments.map(([road, km, lat, lon]) => ({ road, km, x: (lon - 35) * KX, y: (31.5 - lat) * KY }));
const roads = new Map(); S.forEach(s => { roads.has(s.road) || roads.set(s.road, []); roads.get(s.road).push(s); });
roads.forEach(a => { for (let i = 1; i < a.length; i++) { const p = a[i - 1], s = a[i]; if (s.km - p.km <= 14 && Math.hypot(s.x - p.x, s.y - p.y) <= Math.max(5, (s.km - p.km) * 1.3)) { p.next = s; s.prev = p; } } });
const distTo = (x, y, s) => { let b = Math.hypot(s.x - x, s.y - y); const p = s.next; if (p) { const dx = p.x - s.x, dy = p.y - s.y, L = dx * dx + dy * dy, t = L ? Math.max(0, Math.min(1, ((x - s.x) * dx + (y - s.y) * dy) / L)) : 0; b = Math.hypot(s.x + dx * t - x, s.y + dy * t - y); if (t > .5) return [b, p]; } return [b, s]; };
function oldRule(xm, ym) { const x = xm / 1000, y = ym / 1000, m = new Map(); S.forEach(s => { if (Math.abs(s.x - x) > 40 || Math.abs(s.y - y) > 40) return; const r = distTo(x, y, s), o = m.get(s.road); if (!o || r[0] < o[0]) m.set(s.road, r); }); const l = [...m.values()].sort((a, b) => a[0] - b[0]); return l.length && l[0][0] <= .5 ? l[0][1] : null; }

/* ---------- drives ---------- */
const real = i => !(i < R.K && R.AP[i]);
const stepLen = i => Math.hypot(R.X[i + 1] - R.X[i], R.Y[i + 1] - R.Y[i]);
function pickLine(kinds, minLen) {
  const ls = [];
  let tot = 0;
  for (let l = 0; l < R.nL; l++) {
    if (!kinds.includes(R.kind[l])) continue;
    let L = 0;
    for (let i = R.start[l], e = i + R.count[l] - 1; i < e; i++) if (real(i)) L += stepLen(i);
    if (L >= minLen) { ls.push([l, L]); tot += L; }
  }
  return () => { let r = rnd() * tot; for (const [l, L] of ls) if ((r -= L) < 0) return l; return ls[ls.length - 1][0]; };
}
/* the true positions, one a second at v m/s, for up to len metres along line l from a random point;
   stops at an approximate stretch */
function path(l, len, v) {
  const s = R.start[l], e = s + R.count[l] - 1;
  let i = s + Math.floor(rnd() * (e - s)), t = 0, out = [], gone = 0;
  while (i < e && real(i) && gone <= len) {
    const L = stepLen(i);
    while (t <= L && gone <= len) {
      const f = L ? t / L : 0, ex = R.X[i + 1] - R.X[i], ey = R.Y[i + 1] - R.Y[i];
      out.push({ x: R.X[i] + ex * f, y: R.Y[i] + ey * f, h: (Math.atan2(ex, -ey) * 180 / Math.PI + 360) % 360,
        km: i < R.K ? R.KM[i] + (R.KM[i + 1] - R.KM[i]) * f : null, i });
      t += v; gone += v;
    }
    t -= L; i++;
  }
  return out;
}
function noisy(p, v) {
  let ex = gauss() * 5, ey = gauss() * 5;
  return p.map((q, k) => { if (k) { ex = .8 * ex + gauss() * 3; ey = .8 * ey + gauss() * 3; }
    return { x: q.x + ex, y: q.y + ey, acc: 8, heading: (q.h + gauss() * 4 + 360) % 360, speed: v, t: k * 1000 }; });
}
/* distance from (x, y) to the nearest interurban step that runs within 20 degrees of heading h
   (the real steps on a 400 m grid) */
const GRID = new Map();
for (let i = 0; i < R.K - 1; i++) {
  if (R.line[i + 1] !== R.line[i] || !real(i)) continue;
  const k = Math.floor(R.X[i] / 400) + "," + Math.floor(R.Y[i] / 400);
  if (!GRID.has(k)) GRID.set(k, []);
  GRID.get(k).push(i);
}
function parallelGap(x, y, h) {
  let best = Infinity;
  const u = [Math.sin(h * Math.PI / 180), -Math.cos(h * Math.PI / 180)], cx = Math.floor(x / 400), cy = Math.floor(y / 400);
  for (let gx = cx - 2; gx <= cx + 2; gx++) for (let gy = cy - 2; gy <= cy + 2; gy++) for (const i of GRID.get(gx + "," + gy) || []) {
    if (Math.abs(R.X[i] - x) > 400 || Math.abs(R.Y[i] - y) > 400) continue;
    const ex = R.X[i + 1] - R.X[i], ey = R.Y[i + 1] - R.Y[i], L = ex * ex + ey * ey;
    if (!L || Math.abs(u[0] * ex + u[1] * ey) / Math.sqrt(L) < Math.cos(20 * Math.PI / 180)) continue;
    const t = Math.max(0, Math.min(1, ((x - R.X[i]) * ex + (y - R.Y[i]) * ey) / L));
    best = Math.min(best, Math.hypot(R.X[i] + ex * t - x, R.Y[i] + ey * t - y));
  }
  return best;
}
const pct = (a, n) => n ? (100 * a / n).toFixed(1) + "%" : "-";
const segOf = km => Math.floor(km / 2) * 2;

/* A: drives on interurban roads, 90 km/h, 3 km each */
{
  const pick = pickLine([0, 1], 1000);
  let n = 0, road = 0, seg = 0, dirOk = 0, dirN = 0, oldRoad = 0, oldSeg = 0;
  for (let k = 0; k < 400; k++) {
    const l = pick(), p = path(l, 3000, 25), q = noisy(p, 25), want = R.road[l], wantDir = R.kind[l] === 0 ? 1 : -1;
    M.reset();
    q.forEach((f, j) => {
      const r = M.fix(f);
      if (j < 3) return;
      n++;
      if (r.road === want) { road++; if (segOf(r.km) === segOf(p[j].km) || Math.abs(r.km - p[j].km) < .1) seg++; if (r.dir) { dirN++; dirOk += r.dir === wantDir; } }
      const o = oldRule(f.x, f.y);
      if (o && o.road === want) { oldRoad++; if (o.km === segOf(p[j].km)) oldSeg++; }
    });
  }
  console.log(`A. On an interurban road (400 drives, ${n} fixes):`);
  console.log(`   right road     new ${pct(road, n)}   old ${pct(oldRoad, n)}`);
  console.log(`   right segment  new ${pct(seg, n)}   old ${pct(oldSeg, n)}   (within 100 m of the boundary counts)`);
  console.log(`   direction      known in ${pct(dirN, road)} of the matched fixes, right in ${pct(dirOk, dirN)}`);
}
/* B: drives on other roads (local streets, service roads) next to interurban roads, 50 km/h */
for (const [kind, name] of [[2, "other roads next to them (streets, service roads, tracks)"], [3, "ramps"]]) {
  const pick = pickLine([kind], kind === 2 ? 300 : 150);
  let n = 0, fp = 0, oldFp = 0, nd = 0, fpd = 0;
  for (let k = 0; k < 400; k++) {
    const l = pick(), p = path(l, 1500, 14), q = noisy(p, 14);
    M.reset();
    q.forEach((f, j) => {
      const r = M.fix(f);
      if (j < 3) return;
      n++;
      const on = r.road !== 0;
      fp += on;
      oldFp += !!oldRule(f.x, f.y);
      if (parallelGap(p[j].x, p[j].y, p[j].h) > 25) { nd++; fpd += on; }   // 25 m or more from any interurban road going the same way
    });
  }
  console.log(`B. On ${name} (400 drives, ${n} fixes): said "on an interurban road"`);
  console.log(`   all fixes                                         new ${pct(fp, n)}   old ${pct(oldFp, n)}`);
  console.log(`   fixes 25 m or more from a parallel interurban road  new ${pct(fpd, nd)}   (${nd} fixes)`);
}
/* C: standing still 50-500 m from an interurban road (a town, a field, a parking lot), one fix, accuracy 10 m */
{
  const pick = pickLine([0, 1], 1000);
  const bands = [[50, 100], [100, 200], [200, 500]];
  for (const [a, z] of bands) {
    let n = 0, fp = 0, oldFp = 0;
    for (let k = 0; k < 400; k++) {
      const l = pick(), p = path(l, 0, 1)[0];
      if (!p) continue;
      const h = p.h * Math.PI / 180, side = rnd() < .5 ? 1 : -1, d = a + rnd() * (z - a);
      const x = p.x + side * Math.cos(h) * d, y = p.y + side * Math.sin(h) * d;
      if (M.nearest(x, y)[0] < a) continue;            // landed near another interurban road
      M.reset();
      n++;
      fp += M.fix({ x, y, acc: 10, heading: null, speed: 0, t: 0 }).road !== 0;
      oldFp += !!oldRule(x, y);
    }
    console.log(`C. Standing ${a}-${z} m from an interurban road (${n} points): said "on an interurban road"   new ${pct(fp, n)}   old ${pct(oldFp, n)}`);
  }
}
/* speed on this computer */
{
  const pick = pickLine([0, 1], 1000), q = noisy(path(pick(), 20000, 25), 25);
  M.reset();
  const t0 = performance.now();
  q.forEach(f => M.fix(f));
  console.log(`match.js: ${((performance.now() - t0) / q.length).toFixed(2)} ms a fix`);
}
