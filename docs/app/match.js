/* RoadRisk IL: which road is the driver on? Map matching on the device, the way navigation apps do it.
   roads.bin (build_roads.py, from OpenStreetMap) holds every interurban road as it is, in each direction,
   and the other drivable roads within 150 m of them (ramps, service roads, local streets).
   Each GPS fix is scored against the roads near it: by its distance from the road, measured against the
   fix's accuracy, and, when moving, by the angle between the direction of travel and the road. The
   states are the interurban roads and "not on an interurban road" (every other road, or none). A
   hidden-Markov filter over the fixes (online Viterbi) keeps the driver on a road through GPS noise and
   moves them to another road, or off it, only when the fixes keep pointing there (SWITCH).
   So a fix on a ramp or on a street next to a highway goes to that road and not to the highway.
   Stretches flagged approximate (no OSM way for the road) are drawn but never matched.
   check_match.mjs tests it on simulated drives. */
(function (root) {
  "use strict";
  const CELL = 128;          // metres, grid of the road index
  const SWITCH = 4;          // evidence (log-likelihood) needed to move to another state
  const FORGET = 30000;      // ms without a fix: start again
  const MOVING = 2.5;        // m/s: slower than this, heading is not used

  function load(buf) {
    const h = new Uint32Array(buf, 0, 4);
    if (h[0] !== 0x31445252) throw new Error("roads.bin: not RoadRisk roads");
    const nL = h[1], nP = h[2], K = h[3];
    let o = 16;
    const T = new Uint32Array(buf, o, nL * 3); o += nL * 12;
    const F = new Int32Array(buf, o, nL * 2); o += nL * 8;
    const Dl = new Int16Array(buf, o, nP * 2); o += nP * 4;
    const KR = new Uint16Array(buf, o, K); o += K * 2;
    const AP = new Uint8Array(buf, o, K);
    const R = { nL, nP, K, road: new Uint16Array(nL), kind: new Uint8Array(nL), start: new Uint32Array(nL), count: new Uint32Array(nL),
      X: new Float64Array(nP), Y: new Float64Array(nP), KM: new Float32Array(K), AP, line: new Int32Array(nP) };
    for (let l = 0; l < nL; l++) {
      R.road[l] = T[3 * l] & 0xffff; R.kind[l] = T[3 * l] >>> 16; R.start[l] = T[3 * l + 1]; R.count[l] = T[3 * l + 2];
      let x = F[2 * l], y = F[2 * l + 1];
      for (let i = R.start[l], e = i + R.count[l]; i < e; i++) {
        x += Dl[2 * i]; y += Dl[2 * i + 1]; R.X[i] = x; R.Y[i] = y; R.line[i] = l;
        if (i < K) R.KM[i] = KR[i] / 40;
      }
    }
    return R;
  }

  /* the steps (point i to i + 1 of a line) in a grid of CELL metres; approximate stretches are left out */
  function index(R) {
    const G = new Map(), key = (a, b) => (a + 5000) * 10000 + b + 5000;
    for (let l = 0; l < R.nL; l++) for (let i = R.start[l], e = i + R.count[l] - 1; i < e; i++) {
      if (i < R.K && R.AP[i]) continue;
      const a0 = Math.floor(Math.min(R.X[i], R.X[i + 1]) / CELL), a1 = Math.floor(Math.max(R.X[i], R.X[i + 1]) / CELL);
      const b0 = Math.floor(Math.min(R.Y[i], R.Y[i + 1]) / CELL), b1 = Math.floor(Math.max(R.Y[i], R.Y[i + 1]) / CELL);
      for (let a = a0; a <= a1; a++) for (let b = b0; b <= b1; b++) { const k = key(a, b); let v = G.get(k); if (!v) G.set(k, v = []); v.push(i); }
    }
    return { G, key };
  }

  function create(R) {
    const { G, key } = index(R), stamp = new Uint32Array(R.nP);
    let tick = 0, score = new Map(), win = 0, last = null, lastRoad = 0, lastKm = null, dir = 0;

    /* every step within r metres of (x, y): [step, distance, projected x, y, t along the step] */
    function near(x, y, r) {
      const out = [];
      tick++;
      for (let a = Math.floor((x - r) / CELL), a1 = Math.floor((x + r) / CELL); a <= a1; a++)
        for (let b = Math.floor((y - r) / CELL), b1 = Math.floor((y + r) / CELL); b <= b1; b++) {
          const v = G.get(key(a, b));
          if (v) for (const i of v) {
            if (stamp[i] === tick) continue;
            stamp[i] = tick;
            const ex = R.X[i + 1] - R.X[i], ey = R.Y[i + 1] - R.Y[i], L = ex * ex + ey * ey;
            const t = L ? Math.max(0, Math.min(1, ((x - R.X[i]) * ex + (y - R.Y[i]) * ey) / L)) : 0;
            const px = R.X[i] + ex * t, py = R.Y[i] + ey * t, d = Math.hypot(px - x, py - y);
            if (d <= r) out.push([i, d, px, py, t]);
          }
        }
      return out;
    }

    /* f: {x, y (metres, the page's projection), acc (m), heading (degrees from north, or null), speed (m/s or null), t (ms)}
       Returns {road (0: not on an interurban road), x, y (on the road when on one), km, dir (+1 km rising,
       -1 falling, 0 unknown), a (direction of travel, radians in the page's x/y, or null), alts (other
       interurban roads that nearly fit, best first: [{road, km}]), ramp (not on an interurban road, and the
       road that fits best is a ramp: the driver is changing roads at an interchange)}. */
    function fix(f) {
      const acc = f.acc > 0 ? f.acc : 30, sig = Math.min(Math.max(acc, 5), 50) * 0.6 + 3, r = Math.min(3 * sig + 20, 120);
      // the direction of travel: the GPS heading when moving, else the step from the last fix
      let u = null, v = f.speed != null && isFinite(f.speed) ? f.speed : null;
      const fresh = !last || f.t - last.t > FORGET || !score.size;
      if (f.heading != null && isFinite(f.heading) && (v == null || v >= MOVING)) { const h = f.heading * Math.PI / 180; u = [Math.sin(h), -Math.cos(h)]; }
      if (!fresh) {
        const dx = f.x - last.x, dy = f.y - last.y, dd = Math.hypot(dx, dy);
        if (v == null) v = dd / Math.max((f.t - last.t) / 1000, 0.5);
        if (!u && dd >= 15 && f.t - last.t < 15000) u = [dx / dd, dy / dd];
      }
      const moving = !!u && (v == null || v >= MOVING), sth = v != null && v > 10 ? 20 : 35;
      // the best place on each interurban road, and on everything else together (state 0)
      const best = new Map();
      for (const c of near(f.x, f.y, r)) {
        const i = c[0], l = R.line[i];
        let ll = -0.5 * (c[1] / sig) ** 2;
        if (moving) {
          const ex = R.X[i + 1] - R.X[i], ey = R.Y[i + 1] - R.Y[i], el = Math.hypot(ex, ey) || 1;
          const ang = Math.acos(Math.min(1, Math.abs(u[0] * ex + u[1] * ey) / el)) * 180 / Math.PI;
          ll -= Math.min(0.5 * (ang / sth) ** 2, 8);
        }
        const s = R.kind[l] <= 1 ? R.road[l] : 0, b = best.get(s);
        if (!b || ll > b.ll) best.set(s, { ll, c });
      }
      // no road at all fits about as well as a road d0 away
      const d0 = Math.min(Math.max(2.5 * sig, 20), 45), none = -0.5 * (d0 / sig) ** 2;
      if (!best.has(0) || best.get(0).ll < none) best.set(0, { ll: none, c: null });
      let top = -Infinity;
      for (const s of score.values()) top = Math.max(top, s);
      const next = new Map();
      for (const [s, b] of best) next.set(s, b.ll + (fresh ? 0 : Math.max(score.get(s) ?? -Infinity, top - SWITCH)));
      let w = 0, wv = -Infinity;
      for (const [s, sv] of next) if (sv > wv || (sv === wv && s === win)) { wv = sv; w = s; }
      for (const [s, sv] of next) next.set(s, sv - wv);
      score = next; win = w; last = { x: f.x, y: f.y, t: f.t };

      const out = { road: w, x: f.x, y: f.y, km: null, dir: 0, a: u ? Math.atan2(u[1], u[0]) : null, alts: [], ramp: false };
      if (!w) { const b0 = best.get(0); out.ramp = !!(b0 && b0.c && R.kind[R.line[b0.c[0]]] === 3); lastRoad = 0; lastKm = null; dir = 0; return out; }
      const [i, , px, py, t] = best.get(w).c, ex = R.X[i + 1] - R.X[i], ey = R.Y[i + 1] - R.Y[i], dk = R.KM[i + 1] - R.KM[i];
      out.x = px; out.y = py; out.km = R.KM[i] + dk * t;
      let d = 0;
      if (moving && dk) { const al = (u[0] * ex + u[1] * ey) / (Math.hypot(ex, ey) || 1); if (Math.abs(al) > 0.5) d = Math.sign(al * dk); }
      if (!d && w === lastRoad && lastKm != null && Math.abs(out.km - lastKm) > 0.03) d = Math.sign(out.km - lastKm);
      if (!d && w === lastRoad) d = dir;
      dir = d; lastRoad = w; lastKm = out.km; out.dir = d;
      // the car points along the road, the way it is going
      const along = moving ? u[0] * ex + u[1] * ey >= 0 : d ? Math.sign(dk) === d : null;
      if (along != null) out.a = Math.atan2(along ? ey : -ey, along ? ex : -ex);
      out.alts = [...next].filter(([s, sv]) => s && s !== w && sv > -SWITCH).sort((a, b) => b[1] - a[1]).map(([s]) => {
        const [j, , , , tj] = best.get(s).c;
        return { road: s, km: R.KM[j] + (R.KM[j + 1] - R.KM[j]) * tj };
      });
      return out;
    }

    /* the driver says they are on this road (the "another road?" buttons) */
    function prefer(road) { if (!score.has(road)) return; for (const s of score.keys()) score.set(s, s === road ? 0 : -SWITCH - 1); win = road; lastRoad = road; lastKm = null; dir = 0; }
    function reset() { score = new Map(); win = 0; last = null; lastRoad = 0; lastKm = null; dir = 0; }
    /* the interurban road nearest (x, y), for "n km to the nearest interurban road": [metres, road, km].
       Its OSM stretches only (the ones the matcher can match), within 40 km. */
    function nearest(x, y) {
      let b = null;
      for (let i = 0; i < R.K - 1; i++) {
        if (R.AP[i] || R.line[i + 1] !== R.line[i]) continue;
        const x0 = R.X[i], y0 = R.Y[i], x1 = R.X[i + 1], y1 = R.Y[i + 1];
        if (Math.min(x0, x1) - x > 40000 || x - Math.max(x0, x1) > 40000 || Math.min(y0, y1) - y > 40000 || y - Math.max(y0, y1) > 40000) continue;
        const ex = x1 - x0, ey = y1 - y0, L = ex * ex + ey * ey, t = L ? Math.max(0, Math.min(1, ((x - x0) * ex + (y - y0) * ey) / L)) : 0;
        const d = Math.hypot(x0 + ex * t - x, y0 + ey * t - y);
        if (!b || d < b[0]) b = [d, R.road[R.line[i]], R.KM[i] + (R.KM[i + 1] - R.KM[i]) * t];
      }
      return b;
    }
    return { fix, prefer, reset, nearest };
  }

  root.RRMatch = { load, create };
})(typeof window !== "undefined" ? window : globalThis);
