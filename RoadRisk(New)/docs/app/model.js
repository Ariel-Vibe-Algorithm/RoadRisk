/* RoadRisk IL: the severe-accident model, run on the device.
   model.bin is the saved random forest (models/roadrisk_severe_model.joblib, 150 trees) as flat
   arrays, written by build.py. Each cell's 11 inputs are computed here from the segments' accident
   history in data.json, the way src/roadrisk_model.py does it (history_features, attach_features),
   and the trees are walked as scikit-learn walks them: inputs rounded to float32, left when
   x <= threshold, the forest's answer is the mean of its trees. build.py runs check_model.mjs,
   which compares this file's numbers with predict_cells. */
(function (root) {
  "use strict";
  const FEATURES = ["base_rate", "seg_rate", "seg_cell_share", "neigh_rate", "road_rate",
    "junction_share", "profile", "n_hist_years", "block", "day_type", "road_class"];
  const LEAF = 255, MISSING = -1;            // the pipeline's imputer puts -1 where an input is missing

  function load(buf) {
    const u = new Uint32Array(buf, 0, 4);
    if (u[0] !== 0x31465252) throw new Error("model.bin: not a RoadRisk forest");
    if (u[3] !== FEATURES.length) throw new Error("model.bin: wrong number of inputs");
    const T = u[1], N = u[2], start = new Uint32Array(buf, 16, T);
    let o = 16 + 4 * T; o += (8 - o % 8) % 8;
    const val = new Float64Array(buf, o, N); o += 8 * N;
    const right = new Uint16Array(buf, o, N); o += 2 * N;
    return { T, start, val, right, feat: new Uint8Array(buf, o, N) };
  }

  // The inputs of every row (row = segment * 24 + cell; cell = day type * 8 + 3-hour block).
  // A Float32Array, so every value is rounded to float32, as scikit-learn does before the trees.
  function inputs(D) {
    const H = D.hist, days = H.days, segs = D.segments, F = FEATURES.length;
    if (H.features.join() !== FEATURES.join()) throw new Error("data.json: the model's inputs changed");
    const rate = new Map(), road = new Map();
    for (const [r, km, , , n] of segs) {
      rate.set(r + ":" + km, n / days);
      const a = road.get(r) || [0, 0];
      a[0] += n; a[1]++; road.set(r, a);
    }
    const X = new Float32Array(segs.length * 24 * F);
    segs.forEach(([r, km, , , n, , jf, sc], s) => {
      const p = rate.get(r + ":" + (km - 2)), q = rate.get(r + ":" + (km + 2));
      const k = (p !== undefined) + (q !== undefined), segRate = n / days, rd = road.get(r);
      for (let i = 0; i < 24; i++) {
        const x = (s * 24 + i) * F;
        X[x] = segRate * H.profile[i];                   // the baseline: own rate x the network's hour profile
        X[x + 1] = segRate;                              // the segment's accidents per day
        X[x + 2] = n ? sc[i] / n : MISSING;              // its own share of its accidents in this cell
        X[x + 3] = k ? ((p ?? 0) + (q ?? 0)) / k : MISSING;   // its neighbours': the 2-km segments before and after
        X[x + 4] = rd[0] / rd[1] / days;                 // an average segment of the same road
        X[x + 5] = jf ?? MISSING;                        // the share of its accidents at junctions
        X[x + 6] = H.profile[i];
        X[x + 7] = H.years;
        X[x + 8] = i % 8;
        X[x + 9] = Math.floor(i / 8);
        X[x + 10] = Math.min(String(r).length, 4);       // road class: the number of digits
      }
    });
    return X;
  }

  // Expected severe accidents in a year, for the given cells of segments from..to-1, into out[segment * 24 + cell].
  // Each tree walks all the rows before the next tree, and the rows of one segment come one after the
  // other: they take nearly the same path down a tree, which makes this about twice as fast.
  // Every row still adds its trees in order, for the mean of the forest.
  function cells(m, X, D, list, out, from = 0, to = D.segments.length) {
    const { T, start, val, right, feat } = m, F = FEATURES.length;
    const rows = new Uint32Array((to - from) * list.length), sum = new Float64Array(rows.length);
    for (let s = from, r = 0; s < to; s++) for (const c of list) rows[r++] = s * 24 + c;
    for (let t = 0; t < T; t++) {
      const b = start[t];
      for (let r = 0; r < rows.length; r++) {
        const x = rows[r] * F;
        let i = b, f;
        while ((f = feat[i]) !== LEAF) i = X[x + f] <= val[i] ? i + 1 : b + right[i];
        sum[r] += val[i];
      }
    }
    for (let r = 0; r < rows.length; r++)          // a rate per day, times the days of that day type in a year
      out[rows[r]] = Math.max(0, sum[r] / T) * D.days[Math.floor(rows[r] % 24 / 8)];
    return out;
  }

  const run = (m, D) => cells(m, inputs(D), D, [...Array(24).keys()], new Float64Array(D.segments.length * 24));

  root.RRModel = { FEATURES, load, inputs, cells, run };
})(typeof window !== "undefined" ? window : globalThis);
