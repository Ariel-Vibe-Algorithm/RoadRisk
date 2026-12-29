"""The real road lines for the app: docs/app/roads.bin, from OpenStreetMap (ODbL).

    python docs/app/build_roads.py            (from RoadRisk(New)/; downloads once into data/raw/osm/)
    python docs/app/build_roads.py --fetch    (download again)

Until now the app drew each road as straight lines between segment centres (the median CBS accident
point of each 2-km segment), and said "you are on road R" for any fix within 500 m of that line.
This file gives it the roads as they are:

  - For every road in data.json, a path in each direction (km rising, km falling) along the OSM ways
    that carry the road's number: the shortest path between the centres of neighbouring segments
    that keeps to one-way rules. A dual carriageway gives two paths. Each point gets a km, calibrated
    on the segment centres (path length, shifted by the running median of the centres' offsets).
  - "Other roads": every drivable OSM way within OTHER_M of those paths that is not on them (ramps,
    service roads, local streets, roads without a number). The app matches a GPS fix against both,
    so a fix on a street next to a highway goes to the street and not to the highway.

Where OSM has no way with the road's number (80 small regional roads, 3% of the segments) or no
path is found, the line between centres is kept and flagged as approximate: the app draws it but
never says that a driver is on it.

roads.bin, little-endian:
  uint32 x4      magic "RRD1", number of lines, number of points, number of points with a km
  uint32 x3 x L  per line: road | kind << 16, first point, number of points
                 kind 0 = km rising, 1 = km falling where it is not the same way, 2 = other road, 3 = ramp
  int32 x2 x L   per line: its first point, metres, in the page's projection (px, py times 1000)
  int16 x2 x P   per point: metres from the previous point (0, 0 for a line's first point)
  uint16 x K     per point of kind 0 and 1 (they come first): km x 40
  uint8 x K      per point of kind 0 and 1: 1 when the stretch to the next point is approximate
"""
from __future__ import annotations

import argparse
import heapq
import json
import math
import re
import shutil
import struct
import sys
import urllib.parse
import urllib.request
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent                      # RoadRisk(New)/
RAW = ROOT / "data" / "raw" / "osm"            # git-ignored
OUT = HERE / "roads.bin"

BOX = "29.4,34.2,33.4,35.95"
MAIN = "motorway|trunk|primary|secondary|tertiary|unclassified|residential|road"
DRIVE = MAIN + "|living_street|service|track|busway|motorway_link|trunk_link|primary_link|secondary_link|tertiary_link"
QUERIES = {
    "numbered.json": f'[out:json][timeout:900];way["highway"~"^({MAIN})$"]["ref"]({BOX});out geom;',
    "near.json": (f'[out:json][timeout:1200][maxsize:2147483648];way["highway"~"^({MAIN})$"]["ref"]({BOX})->.m;'
                  f'way(around.m:120)["highway"~"^({DRIVE})$"];out geom;'),
}
OVERPASS = "https://overpass-api.de/api/interpreter"

KX = 111.320 * math.cos(math.radians(31.5)) * 1000      # metres per degree, as px/py in index.html
KY = 110.900 * 1000
SNAP_M = 1500       # a centre further than this from its road's ways is not used
CAND_M = 150        # nodes within the nearest + CAND_M of a centre are where a path piece may start or end
GAP_M = 100         # dead ends of a road's ways join other pieces of it within GAP_M (junctions without a number)
OTHER_M = 150       # other roads are kept within OTHER_M of an interurban path
SIMPLIFY_M = (2.0, 4.0)   # Douglas-Peucker tolerance: interurban paths, other roads
KM_SCALE = 40


def to_xy(lat, lon):
    return (lon - 35) * KX, (31.5 - lat) * KY


def fetch():
    RAW.mkdir(parents=True, exist_ok=True)
    for name, q in QUERIES.items():
        req = urllib.request.Request(OVERPASS, data=urllib.parse.urlencode({"data": q}).encode(),
                                     headers={"User-Agent": "roadrisk-build/1.0", "Accept": "*/*"})
        with urllib.request.urlopen(req, timeout=1500) as r:
            (RAW / name).write_bytes(r.read())
        print(f"downloaded {name}: {(RAW / name).stat().st_size / 1e6:.0f} MB")


def direction(tags):
    """1: one way along the nodes, -1: one way against them, 0: both ways."""
    o = tags.get("oneway", "")
    if o in ("yes", "true", "1"):
        return 1
    if o == "-1":
        return -1
    if o == "no":
        return 0
    return 1 if tags.get("highway") == "motorway" or tags.get("junction") in ("roundabout", "circular") else 0


def refs(tags):
    return {int(t) for t in re.split(r"[;,]", tags.get("ref", "")) if t.strip().isdigit()}


def load(name, node):
    ways = {}
    for e in json.loads((RAW / name).read_text(encoding="utf-8"))["elements"]:
        if e["type"] != "way":
            continue
        ns = []
        for n, p in zip(e["nodes"], e.get("geometry") or []):
            if p:
                node.setdefault(n, to_xy(p["lat"], p["lon"]))
                ns.append(n)
        if len(ns) >= 2:
            ways[e["id"]] = {"nodes": ns, "tags": e.get("tags", {}), "dir": direction(e.get("tags", {}))}
    return ways


def dist(node, a, b):
    (ax, ay), (bx, by) = node[a], node[b]
    return math.hypot(ax - bx, ay - by)


class Road:
    """One road number: its OSM graph, and the paths along it."""

    def __init__(self, road, ways, roundabouts, node):
        self.road, self.node = road, node
        self.adj = defaultdict(list)          # node -> [(next node, metres, synthetic)]
        und = defaultdict(set)
        for w in ways:
            self._add(w, und)
        mine = set(und)
        for w in roundabouts:                 # roundabouts that touch the road carry it, without its number
            if mine.intersection(w["nodes"]):
                self._add(w, und)
        self.ids = np.array(list(und))
        self.tree = cKDTree(np.array([node[n] for n in self.ids])) if len(self.ids) else None
        # the road's steps as points every 20 m: a centre's candidates are the ends of the steps near it
        # (nodes alone can be hundreds of metres apart on a highway, and the nearest may be on the other carriageway)
        self.steps = list({(a, b) if a < b else (b, a) for a in und for b in und[a]})
        pts, own = [], []
        for i, (a, b) in enumerate(self.steps):
            p, q = np.array(node[a]), np.array(node[b])
            n = max(1, int(math.hypot(*(q - p)) // 20))
            pts.append(p + (q - p) * (np.arange(n + 1)[:, None] / n))
            own.append(np.full(n + 1, i))
        self.etree = cKDTree(np.vstack(pts)) if pts else None
        self.own = np.concatenate(own) if own else None
        self._bridge(und)

    def _add(self, w, und):
        ns, d = w["nodes"], w["dir"]
        for a, b in zip(ns, ns[1:]):
            m = dist(self.node, a, b)
            if d >= 0:
                self.adj[a].append((b, m, False))
            if d <= 0:
                self.adj[b].append((a, m, False))
            und[a].add(b)
            und[b].add(a)

    def _bridge(self, und):
        """A dead end joins the nearest node of every other piece of the road within GAP_M, both ways."""
        comp, k = {}, 0
        for s in und:
            if s in comp:
                continue
            stack = [s]
            comp[s] = k
            while stack:
                for m in und[stack.pop()]:
                    if m not in comp:
                        comp[m] = k
                        stack.append(m)
            k += 1
        if k < 2:
            return
        for u in [n for n, nb in und.items() if len(nb) == 1]:
            best = {}
            for j in self.tree.query_ball_point(self.node[u], GAP_M):
                v = self.ids[j]
                if comp[v] != comp[u]:
                    m = dist(self.node, u, v)
                    if m < best.get(comp[v], (1e9,))[0]:
                        best[comp[v]] = (m, v)
            for m, v in best.values():
                self.adj[u].append((v, 1.5 * m, True))
                self.adj[v].append((u, 1.5 * m, True))

    def candidates(self, x, y):
        if self.etree is None:
            return {}
        d0, _ = self.etree.query((x, y))
        if d0 > SNAP_M:
            return {}
        steps = {int(self.own[j]) for j in self.etree.query_ball_point((x, y), d0 + CAND_M)}
        return {n: 0.0 for i in steps for n in self.steps[i]}

    def shortest(self, sources, targets, limit):
        best, prev, h = dict(sources), {}, [(c, n) for n, c in sources.items()]
        heapq.heapify(h)
        while h:
            c, n = heapq.heappop(h)
            if c > best.get(n, math.inf):
                continue
            if n in targets:
                path = [(n, False)]
                while path[-1][0] in prev:
                    p, syn = prev[path[-1][0]]
                    path[-1] = (path[-1][0], syn)    # syn: the step into this node was synthetic
                    path.append((p, False))
                return path[::-1]
            if c > limit:
                return None
            for m, d, syn in self.adj[n]:
                if c + d < best.get(m, math.inf):
                    best[m] = c + d
                    prev[m] = (n, syn)
                    heapq.heappush(h, (c + d, m))
        return None

    def path(self, centres, sign=1):
        """centres: [(K, x, y)] in the order of travel, K = the km at the centre. Returns points
        [(x, y, node or None, approx: the step to the next point is approximate)], anchors
        [(point index, K)] and the share of the path's length that follows OSM."""
        pts, anchors, ends = [], [], []
        cur = None

        def jump(x, y, n=None):
            if pts:
                pts[-1] = (*pts[-1][:3], True)
            pts.append((x, y, n, False))

        ext = []      # 1.2 km beyond each end, so the first and last half-segments are covered too
        if len(centres) >= 2:
            for a, b in ((centres[0], centres[1]), (centres[-1], centres[-2])):
                ext.append((a[1] + 0.6 * (a[1] - b[1]), a[2] + 0.6 * (a[2] - b[2])))
        elif self.etree is not None:     # a road of one segment: along the road step nearest its centre
            _, j = self.etree.query(centres[0][1:])
            a, b = self.steps[int(self.own[j])]
            u = np.subtract(self.node[b], self.node[a])
            u = sign * u / max(np.hypot(*u), 1e-9)
            c = np.array(centres[0][1:])
            ext = [tuple(c - 1200 * u), tuple(c + 1200 * u)]
        stops = ([(None, *ext[0])] if ext else []) + list(centres) + ([(None, *ext[1])] if ext else [])
        for i, (K, x, y) in enumerate(stops):
            cand = self.candidates(x, y)
            if K is None and not cand:
                ends.append(len(pts) - 1)
                continue
            if cur is None or not cand:
                if cand:
                    n = min(cand, key=lambda q: math.hypot(self.node[q][0] - x, self.node[q][1] - y))
                    jump(*self.node[n], n)
                    cur = n
                else:
                    jump(x, y)
                    cur = None
            else:
                (px, py), straight = self.node[cur], None
                straight = math.hypot(px - x, py - y)
                piece = self.shortest({cur: 0.0}, cand, max(4 * straight, straight + 3000))
                if piece is None:
                    n = min(cand, key=lambda q: math.hypot(self.node[q][0] - x, self.node[q][1] - y))
                    jump(*self.node[n], n)
                    cur = n
                else:
                    for n, syn in piece[1:]:
                        if syn:
                            pts[-1] = (*pts[-1][:3], True)
                        pts.append((*self.node[n], n, False))
                    cur = piece[-1][0]
            ends.append(len(pts) - 1)
        # anchors: where each real centre projects on the path (as a length along it), between the
        # previous anchor and the arrival at the next stop
        off = 1 if ext else 0
        P = np.array([(p[0], p[1]) for p in pts])
        L = np.r_[0, np.cumsum(np.hypot(*np.diff(P, axis=0).T))]
        lo, lastL = 0, 0.0
        for i, (K, x, y) in enumerate(centres):
            hi = max(ends[min(i + off + 1, len(ends) - 1)], lo + 1)
            A, Bq = P[lo:hi], P[lo + 1:hi + 1]
            if len(Bq) == 0:
                anchors.append((max(lastL, L[-1]), K))
                continue
            d = Bq - A
            l2 = (d ** 2).sum(1)
            t = np.clip((((x, y) - A) * d).sum(1) / np.where(l2 > 0, l2, 1), 0, 1)
            e = np.hypot(*(A + d * t[:, None] - (x, y)).T)
            j = int(np.argmin(e))
            at = max(lastL, L[lo + j] + t[j] * math.sqrt(l2[j]))
            anchors.append((at, K))
            lo, lastL = lo + j, at
        step = np.diff(L)
        real = step[[not p[3] for p in pts[:-1]]].sum() / max(step.sum(), 1e-9)
        return pts, anchors, L, real


def calibrate(L, anchors, sign):
    """km at every point: sign * length, shifted by the running median (5 centres) of the centres' offsets."""
    aL = np.array([a for a, _ in anchors], dtype=float)
    aK = np.array([K for _, K in anchors], dtype=float)
    aL = aL + np.arange(len(aL)) * 1e-6               # strictly increasing for np.interp
    off = aK * 1000 - sign * aL
    sm = np.array([np.median(off[max(0, i - 2):i + 3]) for i in range(len(off))])
    km = (sign * L + np.interp(L, aL, sm)) / 1000
    return np.maximum.accumulate(km) if sign > 0 else np.minimum.accumulate(km)


def cut(pts, km, flags, lo, hi):
    """Points within [lo, hi] km, plus a point at every even km and at lo and hi (kept by the simplifier).
    Returns [(x, y, km, approx, keep)]."""
    out = []

    def emit(x, y, k, a, keep):
        if not out or (abs(out[-1][0] - x) > 1e-6 or abs(out[-1][1] - y) > 1e-6):
            out.append([x, y, k, a, keep])
        else:
            out[-1][4] = out[-1][4] or keep

    for i in range(len(pts)):
        x, y, k, a = pts[i][0], pts[i][1], km[i], flags[i]
        if lo <= k <= hi:
            emit(x, y, k, a, False)
        if i + 1 == len(pts):
            break
        x2, y2, k2 = pts[i + 1][0], pts[i + 1][1], km[i + 1]
        if k2 == k:
            continue
        a_, b_ = sorted((k, k2))
        marks = [m for m in range(math.ceil(a_ / 2) * 2, int(math.floor(b_)) + 1, 2) if a_ < m < b_]
        marks += [m for m in (lo, hi) if a_ < m < b_ and m not in marks]
        for m in sorted(marks, reverse=k2 < k):
            t = (m - k) / (k2 - k)
            if lo <= m <= hi:
                emit(x + (x2 - x) * t, y + (y2 - y) * t, m, a, True)
    if out:
        out[0][4] = out[-1][4] = True
        out[-1][3] = False
    return out


def simplify(xy, tol, keep):
    """Douglas-Peucker on each run between kept points. Returns the indices to keep."""
    n = len(xy)
    mark = np.zeros(n, bool)
    mark[0] = mark[-1] = True
    mark |= keep
    idx = np.flatnonzero(mark)
    for a, b in zip(idx, idx[1:]):
        stack = [(a, b)]
        while stack:
            i, j = stack.pop()
            if j <= i + 1:
                continue
            p, q = xy[i], xy[j]
            d = q - p
            L = math.hypot(*d)
            r = xy[i + 1:j] - p
            e = np.abs(r[:, 0] * d[1] - r[:, 1] * d[0]) / L if L > 0 else np.hypot(r[:, 0], r[:, 1])
            k = int(np.argmax(e))
            if e[k] > tol:
                mark[i + 1 + k] = True
                stack += [(i, i + 1 + k), (i + 1 + k, j)]
    return np.flatnonzero(mark)


def approx(centres, lo, hi):
    """The line between centres, half a segment beyond each end, every step approximate."""
    pts = [(x, y, None, True) for _, x, y in centres]
    if len(centres) > 1:
        a, b = centres[0], centres[1]
        pts.insert(0, (1.5 * a[1] - .5 * b[1], 1.5 * a[2] - .5 * b[2], None, True))
        a, b = centres[-1], centres[-2]
        pts.append((1.5 * a[1] - .5 * b[1], 1.5 * a[2] - .5 * b[2], None, True))
        return pts, np.r_[lo, [c[0] for c in centres], hi]
    pts.append((pts[0][0] + 1, pts[0][1], None, True))
    return pts, np.array([lo, hi], float)


def runs(pts, km, lo, hi, other_way):
    """The path cut to the road's km range, split where it is the same OSM way as the other direction's
    path (other_way: its steps), simplified. Returns [(xy, km, approx)]."""
    n = len(pts)
    same = [(pts[i + 1][2], pts[i][2]) in other_way for i in range(n - 1)] + [False]
    pts2 = [(p[0], p[1], p[2], (p[3], same[i])) for i, p in enumerate(pts)]
    out, cur, parts = cut(pts2, km, [p[3] for p in pts2], lo, hi), [], []
    for p in out:
        if isinstance(p[3], tuple) and p[3][1]:      # the step from p on is the other path's way
            if cur:
                parts.append(cur + [p])
            cur = []
        else:
            cur.append(p)
    if cur:
        parts.append(cur)
    got = []
    for run in parts:
        if len(run) < 2:
            continue
        xy = np.array([(p[0], p[1]) for p in run])
        k = np.array([p[2] for p in run])
        ap_ = np.array([(p[3][0] if isinstance(p[3], tuple) else p[3]) for p in run], bool)
        ch = np.r_[ap_[1:] != ap_[:-1], False]
        keep = np.array([p[4] for p in run]) | ch | np.r_[False, ch[:-1]]
        ix = simplify(xy, SIMPLIFY_M[0], keep)
        # a kept point's step is approximate when any step it now stands for was
        a2 = np.array([ap_[ix[i]:ix[i + 1]].any() for i in range(len(ix) - 1)] + [False])
        if np.hypot(*(xy[ix][-1] - xy[ix][0])) > 0 or len(ix) > 2:
            got.append((xy[ix], k[ix], a2))
    return got


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fetch", action="store_true", help="download from Overpass again")
    args = ap.parse_args()
    if args.fetch or not all((RAW / n).exists() for n in QUERIES):
        fetch()

    D = json.loads((HERE / "data.json").read_text(encoding="utf-8"))
    segs = defaultdict(list)
    for road, km, lat, lon, *_ in D["segments"]:
        segs[road].append((km, *to_xy(lat, lon)))

    node = {}
    numbered = load("numbered.json", node)
    near = load("near.json", node)
    by_road = defaultdict(list)
    for w in numbered.values():
        if not w["tags"].get("highway", "").endswith("_link"):
            for r in refs(w["tags"]):
                by_road[r].append(w)
    rings = [w for w in near.values() if w["tags"].get("junction") in ("roundabout", "circular")
             and w["tags"].get("highway") in MAIN.split("|")]

    lines = []          # (road, kind, xy array, km array or None, approx array or None)
    used = set()        # OSM steps on a path, both orders
    stats = {"roads": 0, "osm_roads": 0, "real_fwd": [], "real_back": []}
    for road in sorted(segs):
        S = sorted(segs[road])
        lo, hi = S[0][0], S[-1][0] + 2
        stats["roads"] += 1
        R = Road(road, by_road.get(road, []), rings, node) if road in by_road else None
        fwd_steps = set()
        for kind, order, sign in ((0, S, 1), (1, S[::-1], -1)):
            centres = [(k + 1, x, y) for k, x, y in order]
            got = []
            if R is not None and R.tree is not None:
                pts, anchors, L, real = R.path(centres, sign)
                got = runs(pts, calibrate(L, anchors, sign), lo, hi, fwd_steps if kind == 1 else set())
            if not got and kind == 0:      # no OSM way, or the path is a point: the line between centres
                pts, km = approx(centres, lo, hi)
                got, real = runs(pts, km, lo, hi, set()), 0.0
            if not got:
                continue
            stats["real_fwd" if kind == 0 else "real_back"].append((real, 2 * len(S)))
            steps = [(pts[i][2], pts[i + 1][2]) for i in range(len(pts) - 1) if not pts[i][3]]
            steps = [s for s in steps if None not in s]
            if kind == 0:
                fwd_steps = set(steps)
            used.update(steps)
            used.update((b, a) for a, b in steps)
            lines += [(road, kind, *g) for g in got]
        if R is not None and R.tree is not None:
            stats["osm_roads"] += 1

    # other roads: OSM steps that are on no path, within OTHER_M of a path's OSM part
    P = []
    for road, kind, xy, k, a in lines:
        for i in range(len(xy) - 1):
            if a[i]:
                continue
            p, q = xy[i], xy[i + 1]
            n = max(1, int(math.hypot(*(q - p)) // 15))
            P.append(p + (q - p) * np.arange(n)[:, None] / n)
    tree = cKDTree(np.vstack(P))
    # every step that is on no path, as points every 20 m; one query for all of them
    cand, pts, owner = [], [], []
    for w in near.values():
        ns = w["nodes"]
        for i, (a, b) in enumerate(zip(ns, ns[1:])):
            if (a, b) in used:
                continue
            p, q = np.array(node[a]), np.array(node[b])
            n = max(1, int(math.hypot(*(q - p)) // 20))
            pts.append(p + (q - p) * (np.arange(n + 1)[:, None] / n))
            owner.append(np.full(n + 1, len(cand)))
            cand.append((w["nodes"][0], i))
    hit = np.isfinite(tree.query(np.vstack(pts), distance_upper_bound=OTHER_M)[0])
    on = {cand[c] for c in np.unique(np.concatenate(owner)[hit]).tolist()}
    other = []
    for w in near.values():
        ns = w["nodes"]
        near_step = np.array([(ns[0], i) in on for i in range(len(ns) - 1)])
        if not near_step.any():
            continue
        xy = np.array([node[n] for n in ns])
        kind = 3 if w["tags"].get("highway", "").endswith("_link") else 2
        i = 0
        while i < len(near_step):
            if not near_step[i]:
                i += 1
                continue
            j = i
            while j < len(near_step) and near_step[j]:
                j += 1
            seg = xy[i:j + 1]
            ix = simplify(seg, SIMPLIFY_M[1], np.zeros(len(seg), bool))
            other.append((0, kind, seg[ix], None, None))
            i = j
    lines += other
    write(lines)

    tot = lambda key: sum(r * n for r, n in stats[key]) / max(sum(n for _, n in stats[key]), 1)
    nv = sum(len(l[2]) for l in lines)
    print(f"{stats['roads']} roads, {stats['osm_roads']} with OSM ways; share of the length that follows OSM: "
          f"km rising {100 * tot('real_fwd'):.1f}%, km falling {100 * tot('real_back'):.1f}% (weighted by road length)")
    print(f"lines: {sum(l[1] == 0 for l in lines)} rising, {sum(l[1] == 1 for l in lines)} falling (other carriageway), "
          f"{sum(l[1] == 2 for l in lines)} other roads, {sum(l[1] == 3 for l in lines)} ramps; {nv} points")
    print(f"{OUT.name}: {OUT.stat().st_size / 1024:.0f} KB")
    # GitHub Pages serves docs/ in the repo root (as build.py does for the other files)
    pages = ROOT.parent / "docs" / "app"
    if pages.is_dir():
        shutil.copy(OUT, pages / OUT.name)
        shutil.copy(HERE / "match.js", pages / "match.js")


def write(lines):
    lines = sorted(lines, key=lambda l: (l[1] > 1, l[1], l[0]))
    K = sum(len(l[2]) for l in lines if l[1] <= 1)
    table, first, deltas, kms, flags = [], [], [], [], []
    start = 0
    for road, kind, xy, k, a in lines:
        m = np.round(xy).astype(np.int64)
        d = np.diff(m, axis=0)
        while (np.abs(d) > 32767).any():     # never for a real road; split a long straight step in two
            i = int(np.flatnonzero((np.abs(d) > 32767).any(axis=1))[0])
            m = np.insert(m, i + 1, (m[i] + m[i + 1]) // 2, axis=0)
            if k is not None:
                k = np.insert(k, i + 1, (k[i] + k[i + 1]) / 2)
                a = np.insert(a, i + 1, a[i])
            d = np.diff(m, axis=0)
        table.append((road | kind << 16, start, len(m)))
        first.append(m[0])
        deltas.append(np.vstack([[0, 0], d]))
        if kind <= 1:
            kms.append(np.round(np.asarray(k) * KM_SCALE))
            flags.append(np.asarray(a, np.uint8))
        start += len(m)
    with OUT.open("wb") as f:
        f.write(struct.pack("<4I", 0x31445252, len(lines), start, K))
        f.write(np.array(table, "<u4").tobytes())
        f.write(np.array(first, "<i4").tobytes())
        f.write(np.vstack(deltas).astype("<i2").tobytes())
        f.write(np.concatenate(kms).astype("<u2").tobytes())
        f.write(np.concatenate(flags).astype("u1").tobytes())


if __name__ == "__main__":
    sys.exit(main())
