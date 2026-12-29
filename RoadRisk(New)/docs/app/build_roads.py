"""The real road lines for the app: docs/app/roads.bin, from OpenStreetMap (ODbL).

    python docs/app/build_roads.py            (from RoadRisk(New)/; downloads once into data/raw/osm/)
    python docs/app/build_roads.py --fetch    (download again)

Until now the app drew each road as straight lines between segment centres (the median CBS accident
point of each 2-km segment), and said "you are on road R" for any fix within 500 m of that line.
This file gives it the roads as they are:

  - For every road in data.json, a path in each direction (km rising, km falling) along the OSM ways
    that carry the road's number: the shortest path between waypoints of neighbouring segments that
    keeps to one-way rules, from every candidate node near a waypoint (both carriageways). A dual
    carriageway gives two paths. A segment's waypoint is, of its CBS accident points within 1.5 km of
    its centre (CBS points lie on the road: median 5 m from it), the one nearest their middle. A
    segment without CBS points has only an interpolated centre: it is a waypoint only if that is
    within BARE_M of the road's ways.
  - Where the ways with the road's number do not connect two waypoints (OSM has no number there, or
    none at all for the road), the path goes through the general network (Net: every drivable way
    near the segments the numbered ways leave approximate): the road's own ways cost their length,
    other ways more. Such a piece is kept only if its length fits the km between the two waypoints,
    and over a gap of more than NET_SPAN_M only if it is mostly on main roads and hardly on roads
    with another number (nothing between the waypoints shows where the road goes).
  - Beyond the first and the last waypoint the path goes on along the ways, as far as the end segments
    need.
  - Each point gets a km: the length along the path, shifted by the running median of the offsets of
    the CBS accident points of 2020-2023 that lie on it (each has its km; points whose km is far from
    the km of the waypoints alone are dropped), and of the waypoints of segments without points. The
    2024 points are left out, to check the result.
  - "Other roads": every drivable OSM way within OTHER_M of those paths that is not on them (ramps,
    service roads, local streets, roads without a number). The app matches a GPS fix against both,
    so a fix on a street next to a highway goes to the street and not to the highway.

Where no path is found, and for segments the path does not reach, the line between centres is kept
and flagged as approximate: the app draws it but never says that a driver is on it.

The CBS points come from data/processed/roadrisk_accidents.parquet (python -m src.roadrisk_data,
from the raw CBS files). Without it the waypoints are the segment centres and the km is calibrated
on them. Only the road lines and their km come out of this file, no accident rows.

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
# every drivable way within 1.5 km of the segments that the numbered ways alone leave approximate, see fetch_extra()
EXTRA = "extra.json"
OVERPASS = "https://overpass-api.de/api/interpreter"

KX = 111.320 * math.cos(math.radians(31.5)) * 1000      # metres per degree, as px/py in index.html
KY = 110.900 * 1000
SNAP_M = 1500       # a centre further than this from its road's ways is not used
CAND_M = 150        # nodes within the nearest + CAND_M of a centre are where a path piece may start or end
GAP_M = 100         # dead ends of a road's ways join other pieces of it within GAP_M (junctions without a number)
OTHER_M = 150       # other roads are kept within OTHER_M of an interurban path
SIMPLIFY_M = (2.0, 4.0)   # Douglas-Peucker tolerance: interurban paths, other roads
KM_SCALE = 40
NET_SNAP_M = 300    # the general network is used only within this of a waypoint,
NET_SPAN_M = 4500   # between two waypoints further apart than this in km (two segments), a path through the
LONG_MAIN = 0.7     # general network is kept only if this share of it is on main roads (motorway to secondary)
LONG_OTHER = 0.25   # and at most this share on ways with another road's number
MAIN_ROADS = {"motorway", "trunk", "primary", "secondary"}
NET_LOG = []        # every path through the general network: road, K from, K to, length, shares, kept
# the cost of a metre on a way without the road's number, in the general network (a metre of the road's own ways costs 1)
COST = {"motorway": 1.2, "trunk": 1.2, "primary": 1.2, "secondary": 1.25, "tertiary": 1.3, "unclassified": 1.4,
        "road": 1.5, "residential": 2.0, "living_street": 2.5, "service": 2.5, "track": 2.5, "busway": 3.0}
CALIB_YEARS = range(2020, 2024)   # CBS points used for the waypoints and the km; 2024 is kept to check them
ON_PATH_M = 60      # a CBS point this close to a path calibrates its km,
KM_AGREE = 3.0      # if its km is within this of the km from the waypoints alone (else it is in the wrong place)
WAYPOINT_M = 1500   # a CBS point is a segment's waypoint only this close to the segment's centre
BARE_M = 300        # a segment without CBS points is a waypoint only this close to its road's ways
CBS_FILE = ROOT / "data" / "processed" / "roadrisk_accidents.parquet"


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


class Net:
    """Every drivable way downloaded, for the stretches where the ways with a road's number do not connect:
    a metre of the road's own ways costs 1, of other ways COST (ramps 1.5), so a path leaves the road's
    number only where it has to."""

    def __init__(self, ways, node):
        self.node, self.adj, self.radj, self.wref, self.hw = node, defaultdict(list), defaultdict(list), {}, {}
        und = set()
        for wid, w in ways.items():
            hw = w["tags"].get("highway", "")
            c = 1.5 if hw.endswith("_link") else COST.get(hw, 2.5)
            self.wref[wid] = set() if hw.endswith("_link") else refs(w["tags"])
            self.hw[wid] = hw
            ns, d = w["nodes"], w["dir"]
            for a, b in zip(ns, ns[1:]):
                m = dist(node, a, b)
                if d >= 0:
                    self.adj[a].append((b, m, c, wid))
                    self.radj[b].append((a, m, c, wid))
                if d <= 0:
                    self.adj[b].append((a, m, c, wid))
                    self.radj[a].append((b, m, c, wid))
                und.add((a, b) if a < b else (b, a))
        self.steps = list(und)
        pts, own = [], []
        for i, (a, b) in enumerate(self.steps):
            p, q = np.array(node[a]), np.array(node[b])
            n = max(1, int(math.hypot(*(q - p)) // 20))
            pts.append(p + (q - p) * (np.arange(n + 1)[:, None] / n))
            own.append(np.full(n + 1, i))
        self.etree, self.own = cKDTree(np.vstack(pts)), np.concatenate(own)

    def candidates(self, x, y):
        d0, _ = self.etree.query((x, y))
        if d0 > NET_SNAP_M:
            return {}
        return {n: 0.0 for i in {int(self.own[j]) for j in self.etree.query_ball_point((x, y), d0 + CAND_M)} for n in self.steps[i]}

    def share(self, road, piece):
        """A piece's length, and the shares of it on ways with another road's number, and on main roads."""
        tot = other = main = 0.0
        for (a, _), (b, _) in zip(piece, piece[1:]):
            m = dist(self.node, a, b)
            wid = next((e[3] for e in self.adj[a] if e[0] == b), None)
            r = self.wref.get(wid, set())
            tot += m
            other += m if r and road not in r else 0.0
            main += m if self.hw.get(wid) in MAIN_ROADS or road in r else 0.0
        return tot, other / max(tot, 1e-9), main / max(tot, 1e-9)

    def shortest(self, road, sources, targets, limit):
        best, prev, h = dict(sources), {}, [(c, n) for n, c in sources.items()]
        heapq.heapify(h)
        while h:
            c, n = heapq.heappop(h)
            if c > best.get(n, math.inf):
                continue
            if n in targets:
                path = [n]
                while path[-1] in prev:
                    path.append(prev[path[-1]])
                return [(q, False) for q in path[::-1]]
            if c > limit:
                return None
            for m, d, k, wid in self.adj[n]:
                cc = c + d * (1.0 if road in self.wref[wid] else k)
                if cc < best.get(m, math.inf):
                    best[m] = cc
                    prev[m] = n
                    heapq.heappush(h, (cc, m))
        return None


class Road:
    """One road number: its OSM graph, and the paths along it."""

    def __init__(self, road, ways, roundabouts, node):
        self.road, self.node = road, node
        self.adj = defaultdict(list)          # node -> [(next node, metres, synthetic)]
        self.radj = defaultdict(list)         # node -> [(previous node, metres, synthetic)]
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
                self.radj[b].append((a, m, False))
            if d <= 0:
                self.adj[b].append((a, m, False))
                self.radj[a].append((b, m, False))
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
                for p, q in ((u, v), (v, u)):
                    self.adj[p].append((q, 1.5 * m, True))
                    self.radj[q].append((p, 1.5 * m, True))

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

    def walk(self, start, u, reach, net=None, back=False):
        """From start along the road's ways (back: to start, against the one-way rules' direction of travel) to
        the node furthest along the direction u, up to reach metres along it; where the road's ways end sooner
        (OSM has its number on a short piece only), along the general network. Returns the nodes in the order
        of travel, whether each step is synthetic, and whether it is on the general network."""
        n_u = np.hypot(*u)
        if n_u == 0 or reach <= 0:
            return [start], [], False
        u = np.asarray(u) / n_u
        best = ([start], [], False, 0.0)
        for g in (self, net):
            if g is None or not (g.adj.get(start) or g.radj.get(start)):
                continue
            got = self._walk(g, start, u, reach, back)
            if got[3] > best[3] + 1:
                best = got
            if best[3] >= min(reach, 300):
                break
        return best[:3]

    def _walk(self, g, start, u, reach, back):
        adj = g.radj if back else g.adj
        p0 = np.array(self.node[start])
        best, prev, h = {start: 0.0}, {}, [(0.0, start)]
        top, arg = 30.0, None
        while h:
            c, n = heapq.heappop(h)
            if c > best[n]:
                continue
            ahead = float(np.dot(np.subtract(self.node[n], p0), u))
            if ahead > top:
                top, arg = ahead, n
                if ahead >= reach:
                    break
            for e in adj.get(n, ()):
                m, d = e[0], e[1]
                cc = c + d * (1.0 if g is self or self.road in g.wref[e[3]] else e[2])   # the network: main roads first
                if cc <= 1.5 * reach + 300 and cc < best.get(m, math.inf):
                    best[m] = cc
                    prev[m] = (n, e[2] if g is self else False)
                    heapq.heappush(h, (cc, m))
        if arg is None:
            return [start], [], False, 0.0
        nodes, flags = [arg], []
        while nodes[-1] != start:
            q, syn = prev[nodes[-1]]
            nodes.append(q)
            flags.append(syn)
        if not back:                     # found from start: reverse into the order of travel
            nodes, flags = nodes[::-1], flags[::-1]
        return nodes, flags, g is not self, top

    def path(self, centres, sign=1, net=None, reach=(1200, 1200)):
        """centres: the waypoints [(K, x, y)] in the order of travel, K = the km there. Returns points
        [[x, y, node or None, approx: the step to the next point is approximate, fallback: it goes
        through the general network]], anchors [(length along the path, K)] of the waypoints, the
        lengths L and the share of the path's length that follows OSM. reach: how far (m) the path
        should go beyond the first and the last waypoint."""
        pts, anchors, ends = [], [], []
        cur, prev = {}, None        # cur: the nodes a piece may start from (all candidates after a jump)
        near = lambda c, x, y: min(c, key=lambda q: math.hypot(self.node[q][0] - x, self.node[q][1] - y))

        def jump(x, y, n=None):
            if pts:
                pts[-1][3] = True
            pts.append([x, y, n, False, False])

        for K, x, y in centres:
            cand = self.candidates(x, y)
            ncand = net.candidates(x, y) if net is not None else {}
            piece, fb = None, False
            if cur:
                straight = math.hypot(prev[1] - x, prev[2] - y)
                span = abs(K - prev[0]) * 1000
                if cand:
                    piece = self.shortest(cur, cand, max(4 * straight, straight + 3000, 1.5 * span + 800))
                if piece is None and ncand:
                    # the general network, if the piece's length fits the km between the two waypoints (its cost:
                    # a metre off the road's ways costs up to 2.5). Over a long gap nothing between the two
                    # waypoints shows which way the road goes (on 29.12 road 356 went 20 km along road 60):
                    # there only along main roads, and hardly along roads with another number.
                    piece = net.shortest(self.road, cur, {**ncand, **cand}, 2.5 * (1.5 * span + 800))
                    if piece is not None:
                        length, other, main = net.share(self.road, piece)
                        fb = 0.6 * span - 800 <= length <= 1.5 * span + 800 and (
                            span <= NET_SPAN_M or (other <= LONG_OTHER and main >= LONG_MAIN))
                        NET_LOG.append((self.road, prev[0], K, length, other, main, fb))
                        if not fb:
                            piece = None
            if piece is not None:
                if pts[-1][2] != piece[0][0]:      # after a jump: it lands on the candidate the piece starts from
                    pts[-1][:3] = [*self.node[piece[0][0]], piece[0][0]]
                for n, syn in piece[1:]:
                    pts[-1][3] = pts[-1][3] or syn
                    pts[-1][4] = fb
                    pts.append([*self.node[n], n, False, False])
                cur = {piece[-1][0]: 0.0}
            elif cand or ncand:
                n = near(cand or ncand, x, y)
                jump(*self.node[n], n)
                cur = {**ncand, **cand}
            else:
                jump(x, y)
                cur = {}
            prev = (K, x, y)
            ends.append(len(pts) - 1)
        # beyond the first and the last waypoint, along the ways, so the end segments are covered too
        if len(centres) >= 2:
            u0, u1 = (np.subtract(a[1:], b[1:]) for a, b in ((centres[0], centres[1]), (centres[-1], centres[-2])))
        else:                       # one waypoint: the direction of the road step nearest it
            tree = self if self.etree is not None else net
            if tree is None:
                u0 = u1 = np.zeros(2)
            else:
                a, b = tree.steps[int(tree.own[tree.etree.query(centres[0][1:])[1]])]
                u1 = sign * np.subtract(self.node[b], self.node[a])
                u0 = -u1
        if pts and pts[0][2] is not None:
            nodes, flags, fb = self.walk(pts[0][2], u0, reach[0], net, back=True)
            pre = [[*self.node[n], n, f, fb] for n, f in zip(nodes[:-1], flags)]
            pts = pre + pts
            ends = [e + len(pre) for e in ends]
        if pts and pts[-1][2] is not None:
            nodes, flags, fb = self.walk(pts[-1][2], u1, reach[1], net)
            for n, f in zip(nodes[1:], flags):
                pts[-1][3], pts[-1][4] = pts[-1][3] or f, fb
                pts.append([*self.node[n], n, False, False])
        # anchors: where each waypoint projects on the path (as a length along it), between the
        # previous anchor and the arrival at the next waypoint
        P = np.array([(p[0], p[1]) for p in pts])
        L = np.r_[0, np.cumsum(np.hypot(*np.diff(P, axis=0).T))]
        lo, lastL = 0, 0.0
        for i, (K, x, y) in enumerate(centres):
            hi = max(ends[i + 1] if i + 1 < len(ends) else len(pts) - 1, lo + 1)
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


def calibrate(L, anchors, sign, w=4):
    """km at every point: sign * length, shifted by the running median (2w + 1 anchors) of the anchors' offsets.
    (Interpolating between the anchors' km instead fits the 2024 CBS points worse: 90% within 0.50 km, not
    0.14, check on 29.12.)"""
    anchors = sorted(anchors)
    aL = np.array([a for a, _ in anchors], dtype=float)
    aK = np.array([K for _, K in anchors], dtype=float)
    aL = aL + np.arange(len(aL)) * 1e-6               # strictly increasing for np.interp
    off = aK * 1000 - sign * aL
    sm = np.array([np.median(off[max(0, i - w):i + w + 1]) for i in range(len(off))])
    km = (sign * L + np.interp(L, aL, sm)) / 1000
    return np.maximum.accumulate(km) if sign > 0 else np.minimum.accumulate(km)


def on_path(P, L, xy, maxd=ON_PATH_M):
    """Points xy that lie within maxd of the polyline P: their length along it (to 10 m), and which they are."""
    if not len(xy) or len(P) < 2:
        return np.array([]), np.zeros(len(xy), bool)
    samples, Ls = [], []
    for i in range(len(P) - 1):
        seg = L[i + 1] - L[i]
        n = max(1, int(seg // 10))
        t = np.arange(n) / n
        samples.append(P[i] + (P[i + 1] - P[i]) * t[:, None])
        Ls.append(L[i] + seg * t)
    samples.append(P[-1:])
    Ls.append(L[-1:])
    d, j = cKDTree(np.vstack(samples)).query(xy, distance_upper_bound=maxd)
    ok = np.isfinite(d)
    return np.concatenate(Ls)[j[ok]], ok


def cbs_points():
    """The CBS accident points of CALIB_YEARS: {road: (xy array, km array, segment start array)}, or {}."""
    if not CBS_FILE.exists():
        return {}
    import pandas as pd
    sys.path.insert(0, str(ROOT))
    from src.roadrisk_anyway import TO_WGS
    a = pd.read_parquet(CBS_FILE, columns=["road", "km", "segment_start_km", "X", "Y", "year"]).dropna(subset=["X", "Y"])
    a = a[a["year"].isin(list(CALIB_YEARS))]
    lon, lat = TO_WGS.transform(a["X"].to_numpy(), a["Y"].to_numpy())
    a["x"], a["y"] = (lon - 35) * KX, (31.5 - lat) * KY
    return {int(r): (g[["x", "y"]].to_numpy(), g["km"].to_numpy(float), g["segment_start_km"].to_numpy(int))
            for r, g in a.groupby("road")}


def waypoint(seg_xy, seg_km, centre):
    """A segment's waypoint (K, x, y): of its CBS points within WAYPOINT_M of its centre (some CBS points
    are far from their road: a wrong km or a wrong place), the one nearest their middle; else the centre."""
    near = np.hypot(*(seg_xy - centre[1:]).T) <= WAYPOINT_M
    seg_xy, seg_km = seg_xy[near], seg_km[near]
    if not len(seg_xy):
        return centre
    m = np.median(seg_xy, axis=0)
    j = int(np.argmin(np.hypot(*(seg_xy - m).T)))
    return (float(seg_km[j]), float(seg_xy[j, 0]), float(seg_xy[j, 1]))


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
    segs_xy = {r: {k: (x, y) for k, x, y in v} for r, v in segs.items()}

    node = {}
    numbered = load("numbered.json", node)
    near = load("near.json", node)
    cbs = cbs_points()
    by_road = defaultdict(list)
    for w in numbered.values():
        if not w["tags"].get("highway", "").endswith("_link"):
            for r in refs(w["tags"]):
                by_road[r].append(w)
    if args.fetch or not (RAW / EXTRA).exists():
        # a first pass on the numbered ways alone, for where the general network is needed
        lines, _, _ = paths(segs, segs_xy, by_road, rings_of(near), node, cbs, None)
        fetch_extra(segs, segs_xy, cbs, approximate(lines, segs))
    extra = load(EXTRA, node)
    near = {**near, **extra}
    net = Net({**numbered, **extra}, node)
    print(f"{len(node)} nodes; general network: {len(extra)} extra ways; CBS points of "
          f"{CALIB_YEARS.start}-{CALIB_YEARS.stop - 1}: {sum(len(v[1]) for v in cbs.values())}")
    lines, used, stats = paths(segs, segs_xy, by_road, rings_of(near), node, cbs, net)
    other_roads(lines, used, near, node)
    write(lines)
    report(lines, stats)
    # GitHub Pages serves docs/ in the repo root (as build.py does for the other files)
    pages = ROOT.parent / "docs" / "app"
    if pages.is_dir():
        shutil.copy(OUT, pages / OUT.name)
        shutil.copy(HERE / "match.js", pages / "match.js")


def rings_of(ways):
    return [w for w in ways.values() if w["tags"].get("junction") in ("roundabout", "circular")
            and w["tags"].get("highway") in MAIN.split("|")]


def approximate(lines, segs):
    """The segments whose km-rising line is less than 90% OSM: [(road, km)]."""
    osm = defaultdict(lambda: [0.0, 0.0])
    for road, kind, xy, k, a in lines:
        if kind != 0:
            continue
        for i in range(len(xy) - 1):
            osm[(road, int(min(k[i], k[i + 1]) // 2 * 2))][0 if a[i] else 1] += math.hypot(*(xy[i + 1] - xy[i]))
    return [(r, k) for r in segs for k, *_ in segs[r] if osm[(r, k)][1] < 0.9 * sum(osm[(r, k)]) or not osm[(r, k)][1]]


def fetch_extra(segs, segs_xy, cbs, todo):
    """EXTRA: every drivable way within 1.5 km of the centres of the segments in todo and of their CBS points
    (on a 450 m grid)."""
    pts = [segs_xy[r][k] for r, k in todo]
    for r, k in todo:
        if r in cbs:
            pts += [tuple(p) for p in cbs[r][0][cbs[r][2] == k]]
    grid = {(round(y / 450), round(x / 450)): (31.5 - y / KY, 35 + x / KX) for x, y in pts}
    body = "".join(f'way(around:1500,{la:.5f},{lo:.5f})["highway"~"^({DRIVE})$"];' for la, lo in grid.values())
    q = f"[out:json][timeout:900][maxsize:1073741824];({body});out geom;"
    print(f"{len(todo)} approximate segments: downloading the general network around {len(grid)} points")
    req = urllib.request.Request(OVERPASS, data=urllib.parse.urlencode({"data": q}).encode(),
                                 headers={"User-Agent": "roadrisk-build/1.0", "Accept": "*/*"})
    with urllib.request.urlopen(req, timeout=1500) as r:
        (RAW / EXTRA).write_bytes(r.read())
    print(f"downloaded {EXTRA}: {(RAW / EXTRA).stat().st_size / 1e6:.0f} MB")


def paths(segs, segs_xy, by_road, rings, node, cbs, net):
    """The interurban lines of every road, in both directions."""
    lines = []          # (road, kind, xy array, km array or None, approx array or None)
    used = set()        # OSM steps on a path, both orders
    stats = {"roads": 0, "osm_roads": 0, "real_fwd": [], "real_back": [], "anchors": 0, "fallback": 0.0, "filled": 0}
    for road in sorted(segs):
        S = sorted(segs[road])
        lo, hi = S[0][0], S[-1][0] + 2
        stats["roads"] += 1
        R = Road(road, by_road.get(road, []), rings, node)
        cxy, ckm, cseg = cbs.get(road, (np.zeros((0, 2)), np.zeros(0), np.zeros(0, int)))
        wp = {k: waypoint(cxy[cseg == k], ckm[cseg == k], (k + 1, x, y)) for k, x, y in S}
        bare = {k for k, *_ in S if wp[k] == (k + 1, *segs_xy[road][k])}     # no CBS point: the waypoint is the centre
        # a centre without CBS points is a straight-line guess between known points: a waypoint only if it is on
        # the road's ways (else the path goes from the waypoint before it to the one after it)
        stop = [k for k, *_ in S if k not in bare or R.etree is None or R.etree.query(wp[k][1:])[0] <= BARE_M]
        if not stop:
            stop = [k for k, *_ in S]
        fwd_steps = set()
        for kind, order, sign in ((0, stop, 1), (1, stop[::-1], -1)):
            centres = [wp[k] for k in order]
            reach = ((wp[stop[0]][0] - lo) * 1000 + 600, (hi - wp[stop[-1]][0]) * 1000 + 600)
            got = []
            if R.etree is not None or net is not None:
                pts, anchors, L, real = R.path(centres, sign, net, reach if sign > 0 else reach[::-1])
                # the km: the CBS points on the path, and the waypoints of segments without points
                P = np.array([(p[0], p[1]) for p in pts])
                at, ok = on_path(P, L, cxy)
                rough = np.interp(at, L, calibrate(L, anchors, sign))     # the km from the waypoints alone
                agree = np.abs(ckm[ok] - rough) <= KM_AGREE
                cal = list(zip(at[agree], ckm[ok][agree]))
                cal += [a for a, k in zip(anchors, order) if k in bare]
                stats["anchors"] += len(cal)
                got = runs(pts, calibrate(L, cal or anchors, sign), lo, hi, fwd_steps if kind == 1 else set())
                if kind == 1:                # the other carriageway only where it is OSM
                    got = [g for g in got if not g[2][:-1].all()]
                stats["fallback"] += np.diff(L)[[p[4] and not p[3] for p in pts[:-1]]].sum() / 1000
            if not got and kind == 0:      # no OSM way, or the path is a point: the line between centres
                pts, km = approx([wp[k] for k, *_ in S], lo, hi)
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
            if kind == 0:
                # segments the path does not reach (OSM has a shorter road than the CBS km): the line
                # between their centres, approximate
                have = np.zeros(len(S), bool)
                for xy, k, a in got:
                    have |= np.array([((k >= s0) & (k <= s0 + 2)).sum() >= 2 for s0, *_ in S])
                i = 0
                while i < len(S):
                    if have[i]:
                        i += 1
                        continue
                    j = i
                    while j < len(S) and not have[j] and S[j][0] == S[i][0] + 2 * (j - i):
                        j += 1
                    grp = [wp[k] for k, *_ in S[i:j]]
                    pa, ka = approx(grp, S[i][0], S[j - 1][0] + 2)
                    lines += [(road, 0, *g) for g in runs(pa, ka, S[i][0], S[j - 1][0] + 2, set())]
                    stats["filled"] += j - i
                    i = j
        if R.etree is not None:
            stats["osm_roads"] += 1
    return lines, used, stats


def other_roads(lines, used, near, node):
    """Adds the other roads: OSM steps that are on no path, within OTHER_M of a path's OSM part."""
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
    for wid, w in near.items():
        ns = w["nodes"]
        for i, (a, b) in enumerate(zip(ns, ns[1:])):
            if (a, b) in used:
                continue
            p, q = np.array(node[a]), np.array(node[b])
            n = max(1, int(math.hypot(*(q - p)) // 20))
            pts.append(p + (q - p) * (np.arange(n + 1)[:, None] / n))
            owner.append(np.full(n + 1, len(cand)))
            cand.append((wid, i))           # by way id: ways that start at the same node are not the same
    hit = np.isfinite(tree.query(np.vstack(pts), distance_upper_bound=OTHER_M)[0])
    on = {cand[c] for c in np.unique(np.concatenate(owner)[hit]).tolist()}
    other = []
    for wid, w in near.items():
        ns = w["nodes"]
        near_step = np.array([(wid, i) in on for i in range(len(ns) - 1)])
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


def report(lines, stats):
    tot = lambda key: sum(r * n for r, n in stats[key]) / max(sum(n for _, n in stats[key]), 1)
    nv = sum(len(l[2]) for l in lines)
    print(f"{stats['roads']} roads, {stats['osm_roads']} with OSM ways; share of the length that follows OSM: "
          f"km rising {100 * tot('real_fwd'):.1f}%, km falling {100 * tot('real_back'):.1f}% (weighted by road length)")
    print(f"lines: {sum(l[1] == 0 for l in lines)} rising, {sum(l[1] == 1 for l in lines)} falling (other carriageway), "
          f"{sum(l[1] == 2 for l in lines)} other roads, {sum(l[1] == 3 for l in lines)} ramps; {nv} points")
    print(f"segments the paths do not reach (an approximate line): {stats['filled']}")
    print(f"km anchors: {stats['anchors']}; path length through the general network: {stats['fallback']:.0f} km")
    longs = [l for l in NET_LOG if abs(l[2] - l[1]) * 1000 > NET_SPAN_M]
    print(f"pieces through the general network between waypoints: {len(NET_LOG)}, kept {sum(l[6] for l in NET_LOG)}; "
          f"over long gaps {len(longs)}, kept {sum(l[6] for l in longs)}")
    print(f"{OUT.name}: {OUT.stat().st_size / 1024:.0f} KB")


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
