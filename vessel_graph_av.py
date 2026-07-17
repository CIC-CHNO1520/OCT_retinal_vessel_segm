"""
Graph-based artery/vein classification for IR-SLO vessel masks.

This replaces per-pixel appearance classification with segment-level features
plus topological label propagation, following the graph-based A/V literature
(Rothaus 2009; Dashtbozorg 2014; Estrada 2015).

Rationale
---------
The Heidelberg IR localizer images at ~815 nm, which sits right next to the
Hb/HbO2 isosbestic point (~800 nm). Arterial and venous blood therefore absorb
near-identically, and the local photometric contrast between the two classes is
only a few percent -- far weaker than the illumination gradients and caliber
variation on top of it. Classifying individual pixels on local intensity cannot
work reliably in this modality.

Topology is the strong signal instead:

  * a vessel segment carries one class along its entire length
  * at a bifurcation, all incident segments share the parent's class
  * at a crossing, the two through-paths carry *opposite* classes
    (arteries do not cross arteries, veins do not cross veins)

Those become same/opposite constraints over vessel segments, solved with a
parity union-find. Each resulting constraint component then has exactly two
consistent labelings (a labeling and its global flip), and a single user seed
anywhere in the component picks between them. Components with no seed fall back
to a segment-level random forest, scored under the same parity constraints so
the prediction stays anatomically consistent.

Entry point: `classify_av_graph`.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field

import numpy as np
from scipy.ndimage import distance_transform_edt, label as ndi_label, uniform_filter
from skimage.morphology import dilation, disk, skeletonize

ARTERY = 1
VEIN = 2
UNKNOWN = 3

_CONN8 = np.ones((3, 3), dtype=int)

# Number of skeleton pixels used to estimate a segment's outgoing direction at a
# node. Long enough to be robust to skeleton staircasing, short enough that a
# curving vessel still points the right way where it meets the node.
_DIR_SPAN = 12

# Two segment-ends are treated as one vessel passing through a node when their
# outgoing directions are this anti-parallel (dot product at or below). A true
# through-vessel scores near -1; -0.5 is ~120 degrees, permissive enough to
# survive skeleton staircasing without pairing up genuine bifurcation branches.
_THROUGH_DOT = -0.5

# Accepting a crossing *merge* is a much riskier call than reading an existing
# node, so it demands near-collinear through-pairs. A vessel running between two
# ordinary bifurcations can reach roughly -0.7 by chance; a real crossing scores
# -0.95 or better. -0.85 separates the two cleanly.
_MERGE_DOT = -0.85

# Segments shorter than this are skeletonisation debris at a junction, not
# vessels. They are absorbed into the adjoining node rather than kept as graph
# edges: a 1-pixel stub carries no reliable direction, and if it happens to
# touch the same node twice it manufactures a self-contradictory constraint
# ("A == B" and "A != B" at the same crossing).
_MIN_SEGMENT = 3

# Seeded segments required *per class* before the appearance-based forest is
# allowed to label unseeded components. Below this it has no real evidence and
# would fabricate confident labels for texture fragments.
_MIN_RF_SEGMENTS_PER_CLASS = 4

# A label is only asserted when the evidence for it beats this. Below it the
# segment is reported as UNKNOWN instead of guessing, because on this modality a
# confident wrong colour is far more costly to the user than an honest "I don't
# know" -- they can see grey and drop a seed on it, but they have to notice a
# wrong red before they can fix it. Confidence is a margin in [0, 1]:
#   * a segment the user seeded              -> 1.0 (authoritative)
#   * propagated inside a clean component    -> the seed-vote margin
#   * propagated inside a component that hit -> forced below the bar: the parity
#     a topology contradiction                  chain through it is untrustworthy
#   * labelled by the appearance forest      -> the forest's own class margin
_MIN_CONFIDENCE = 0.60

# Confidence assigned to segments propagated through a component in which the
# constraints contradicted each other. Deliberately under _MIN_CONFIDENCE.
_CONFLICTED_CONFIDENCE = 0.30


# ---------------------------------------------------------------------------
# Parity union-find: tracks, for every element, its label parity relative to the
# representative of its component. Lets us state "same class" and "opposite
# class" constraints and solve them all at once.
# ---------------------------------------------------------------------------
class ParityDSU:
    def __init__(self, n: int):
        self._parent = list(range(n))
        self._rank = [0] * n
        self._parity = [0] * n  # parity between element and its parent

    def find(self, x: int) -> tuple[int, int]:
        """Return (root, parity of x relative to root)."""
        root = x
        acc = 0
        while self._parent[root] != root:
            acc ^= self._parity[root]
            root = self._parent[root]
        # Path-compress, rewriting each parity to be relative to the root.
        cur, cur_acc = x, acc
        while self._parent[cur] != cur:
            nxt = self._parent[cur]
            nxt_acc = cur_acc ^ self._parity[cur]
            self._parent[cur] = root
            self._parity[cur] = cur_acc
            cur, cur_acc = nxt, nxt_acc
        return root, acc

    def union(self, x: int, y: int, parity: int) -> bool:
        """Constrain label(x) XOR label(y) == parity. False if it contradicts."""
        rx, px = self.find(x)
        ry, py = self.find(y)
        if rx == ry:
            return (px ^ py) == parity
        if self._rank[rx] < self._rank[ry]:
            rx, ry = ry, rx
            px, py = py, px
        self._parent[ry] = rx
        self._parity[ry] = px ^ py ^ parity
        if self._rank[rx] == self._rank[ry]:
            self._rank[rx] += 1
        return True


@dataclass
class Segment:
    """One vessel segment: a skeleton path between two graph nodes."""

    index: int
    path: list[tuple[int, int]]
    end_nodes: tuple[int, int] = (0, 0)  # 0 == no node (free end / isolated loop)
    # The junction each end physically touches. end_nodes gets rewritten when a
    # crossing is merged; this does not. Directions must be measured from the
    # real junction: a merged node's centroid sits midway along the overlap,
    # which for a shallow-angle crossing is nowhere near either branch.
    origin_nodes: tuple[int, int] = (0, 0)
    contracted: bool = False  # absorbed into a merged crossing node
    features: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float32))

    @property
    def length(self) -> int:
        return len(self.path)


def _neighbour_count(skel: np.ndarray) -> np.ndarray:
    s = skel.astype(np.uint8)
    h, w = s.shape
    padded = np.pad(s, 1)
    out = np.zeros((h, w), dtype=np.uint8)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dy == 0 and dx == 0:
                continue
            out += padded[1 + dy:1 + dy + h, 1 + dx:1 + dx + w]
    return out * s


def _walk_path(pixels: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """Order a set of skeleton pixels forming a simple path."""
    if len(pixels) <= 2:
        return pixels
    index_of = {p: i for i, p in enumerate(pixels)}
    adjacency: list[list[int]] = [[] for _ in pixels]
    for i, (y, x) in enumerate(pixels):
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dy == 0 and dx == 0:
                    continue
                j = index_of.get((y + dy, x + dx))
                if j is not None:
                    adjacency[i].append(j)
    ends = [i for i in range(len(pixels)) if len(adjacency[i]) == 1]
    start = ends[0] if ends else 0  # no end => closed loop, start anywhere
    ordered = [start]
    seen = {start}
    cur = start
    while True:
        nxt = next((j for j in adjacency[cur] if j not in seen), None)
        if nxt is None:
            break
        ordered.append(nxt)
        seen.add(nxt)
        cur = nxt
    return [pixels[i] for i in ordered]


def _adjacent_node(node_id: np.ndarray, y: int, x: int) -> int:
    h, w = node_id.shape
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dy == 0 and dx == 0:
                continue
            yy, xx = y + dy, x + dx
            if 0 <= yy < h and 0 <= xx < w and node_id[yy, xx] > 0:
                return int(node_id[yy, xx])
    return 0


def _build_segments(
    skel: np.ndarray,
) -> tuple[list[Segment], np.ndarray, dict[int, np.ndarray]]:
    """Split the skeleton at endpoints and junctions into segments (graph edges).

    Skeleton pixels with exactly two neighbours are segment interior; everything
    else (endpoints, junctions) becomes a graph node. Removing the node pixels
    leaves the segments as connected components, each a simple path.

    Also returns each node's pixel centroid, which the direction estimator
    anchors on.
    """
    neighbours = _neighbour_count(skel)
    node_px = skel & (neighbours != 2)

    # Absorb sub-pixel-scale stubs into the junction they hang off. Skeletonising
    # a crossing leaves tiny fragments between junction pixels; kept as edges they
    # carry meaningless directions and can even attach to one node at both ends.
    stub_id, n_stub = ndi_label(skel & ~node_px, structure=_CONN8)
    if n_stub:
        stub_sizes = np.bincount(stub_id.ravel(), minlength=n_stub + 1)
        is_stub = stub_sizes < _MIN_SEGMENT
        is_stub[0] = False
        node_px |= is_stub[stub_id]

    seg_px = skel & ~node_px
    seg_id, n_seg = ndi_label(seg_px, structure=_CONN8)
    node_id, n_node = ndi_label(node_px, structure=_CONN8)

    centroids: dict[int, np.ndarray] = {}
    if n_node:
        node_ys, node_xs = np.nonzero(node_id)
        node_ids = node_id[node_ys, node_xs]
        counts = np.bincount(node_ids, minlength=n_node + 1).astype(float)
        sum_y = np.bincount(node_ids, weights=node_ys, minlength=n_node + 1)
        sum_x = np.bincount(node_ids, weights=node_xs, minlength=n_node + 1)
        for node in range(1, n_node + 1):
            if counts[node]:
                centroids[node] = np.array(
                    [sum_y[node] / counts[node], sum_x[node] / counts[node]], dtype=float
                )

    segments: list[Segment] = []
    if n_seg == 0:
        return segments, seg_id.astype(np.int32), centroids

    ys, xs = np.nonzero(seg_id)
    ids = seg_id[ys, xs]
    order = np.argsort(ids, kind="stable")
    ys, xs, ids = ys[order], xs[order], ids[order]

    for s in range(1, n_seg + 1):
        lo = int(np.searchsorted(ids, s, side="left"))
        hi = int(np.searchsorted(ids, s, side="right"))
        pixels = list(zip(ys[lo:hi].tolist(), xs[lo:hi].tolist()))
        path = _walk_path(pixels)
        head, tail = path[0], path[-1]
        ends = (_adjacent_node(node_id, *head), _adjacent_node(node_id, *tail))
        segments.append(Segment(index=s, path=path, end_nodes=ends, origin_nodes=ends))
    return segments, seg_id.astype(np.int32), centroids


def _outgoing_direction(
    path: list[tuple[int, int]],
    from_head: bool,
    anchor: np.ndarray | None = None,
) -> np.ndarray:
    """Unit vector pointing away from a node, along one end of a segment.

    Measured from the *node centroid* rather than from the segment's own end
    pixel. That matters: a one- or two-pixel segment measured against itself
    yields a zero-length vector, which then has dot product 0.0 with everything
    and silently destroys the through-pair matching at that node.
    """
    if not path:
        return np.zeros(2, dtype=np.float64)

    end = np.array(path[0] if from_head else path[-1], dtype=float)
    span = min(_DIR_SPAN, len(path) - 1)
    far = np.array(path[span] if from_head else path[-1 - span], dtype=float)
    base = end if anchor is None else np.asarray(anchor, dtype=float)

    for target in (far, end):  # prefer the far point; fall back to the end pixel
        vec = target - base
        norm = float(np.linalg.norm(vec))
        if norm > 1e-6:
            return vec / norm
    return np.zeros(2, dtype=np.float64)


def _end_anchor(
    segment: Segment, is_head: bool, centroids: dict[int, np.ndarray]
) -> np.ndarray | None:
    """Centroid of the junction this segment-end physically touches.

    Always the *original* junction, never a merged node's centroid: after a
    shallow-angle crossing is merged, the merged centroid lies midway down the
    overlap and measuring directions from it distorts every branch.
    """
    node = segment.origin_nodes[0] if is_head else segment.origin_nodes[1]
    return centroids.get(node)


def _greedy_through_pairs(
    directions: list[np.ndarray],
    max_dot: float,
    limit: int = 2,
) -> list[tuple[int, int]]:
    """Match segment-ends into through-vessels, most anti-parallel pair first.

    Greedy and exclusive: once an end is claimed it cannot be claimed again, so
    two candidate pairs can never share an end (which would otherwise leave one
    of them silently dropped).
    """
    ranked = sorted(
        (
            (float(directions[i] @ directions[j]), i, j)
            for i in range(len(directions))
            for j in range(i + 1, len(directions))
        ),
        key=lambda item: item[0],
    )
    used: set[int] = set()
    pairs: list[tuple[int, int]] = []
    for dot, i, j in ranked:
        if len(pairs) == limit or dot > max_dot:
            break
        if i in used or j in used:
            continue
        pairs.append((i, j))
        used.update((i, j))
    return pairs


def _node_incidence(segments: list[Segment]) -> dict[int, list[tuple[int, bool]]]:
    """node id -> list of (segment index, is_head_end) attached to it."""
    incidence: dict[int, list[tuple[int, bool]]] = {}
    for seg in segments:
        if seg.contracted:
            continue
        head_node, tail_node = seg.end_nodes
        if head_node and head_node == tail_node:
            # Both ends on one node: a degenerate loop, not a through-vessel. Its
            # two ends are not independent, and pairing them against each other
            # yields contradictory "same" and "opposite" constraints at once.
            continue
        if head_node:
            incidence.setdefault(head_node, []).append((seg.index, True))
        if tail_node:
            incidence.setdefault(tail_node, []).append((seg.index, False))
    return incidence


def _node_constraints(directions: list[np.ndarray]) -> tuple[list[tuple[int, int, int]], bool]:
    """Derive same/opposite constraints among the segment-ends meeting at a node.

    A vessel that *passes through* a node leaves it in two near-opposite
    directions, so its two ends have a dot product near -1. Extracting those
    through-pairs first is what lets one rule cover every node degree:

      * two through-pairs        -> a crossing: the pairs take opposite classes
      * one through-pair + stubs -> a bifurcation off a straight vessel
      * no through-pair          -> a plain Y bifurcation: everything is one vessel

    Crucially, *every* end receives at least one constraint. An earlier version
    simply skipped nodes of degree >= 5, which silently cut the vessel graph
    into disconnected pieces and left whole trees unlabelled.

    Returns (constraints, is_crossing); each constraint is (i, j, parity) where
    parity 0 means "same class" and 1 means "opposite class".
    """
    n = len(directions)
    if n < 2:
        return [], False
    if n == 2:
        # Two ends meeting at a node is only one vessel continuing through it if
        # they actually leave in opposite directions. If they meet at an angle
        # the node is an artefact -- typically the fused masks of an artery and a
        # vein at a crossing -- and welding them "same" would merge the two trees
        # into one class. Assert nothing rather than assert something false.
        if float(directions[0] @ directions[1]) <= _THROUGH_DOT:
            return [(0, 1, 0)], False
        return [], False

    pairs = _greedy_through_pairs(directions, _THROUGH_DOT)
    used = {k for pair in pairs for k in pair}

    if not pairs:
        # Plain bifurcation: parent and children are all the same vessel.
        return [(0, k, 0) for k in range(1, n)], False

    constraints: list[tuple[int, int, int]] = [(i, j, 0) for i, j in pairs]
    is_crossing = len(pairs) == 2
    if is_crossing:
        # Two vessels through one node. Arteries do not cross arteries and veins
        # do not cross veins, so the two through-paths take opposite classes.
        constraints.append((pairs[0][0], pairs[1][0], 1))

    # Any remaining end branches off one of the through vessels and inherits its
    # class. Attach it to whichever through-pair it is most nearly collinear with.
    for k in range(n):
        if k in used:
            continue
        anchor = max(
            (
                (
                    max(
                        abs(float(directions[k] @ directions[i])),
                        abs(float(directions[k] @ directions[j])),
                    ),
                    i,
                )
                for i, j in pairs
            ),
        )[1]
        constraints.append((k, anchor, 0))
    return constraints, is_crossing


def _merge_split_crossings(
    segments: list[Segment],
    calibers: dict[int, float],
    centroids: dict[int, np.ndarray],
) -> int:
    """Contract a bridge between two 3-degree nodes into one 4-degree crossing.

    Skeletonisation almost never produces a clean X at a vessel crossing. It
    splits it into two adjacent T-junctions joined by a bridge segment. Left
    alone, both Ts look like bifurcations and force all four branches to the
    same class -- exactly backwards, since a crossing means the opposite. This
    is the node-type correction step from Dashtbozorg et al. (2014).

    A bridge cannot be recognised by its length: two vessels crossing at a
    shallow angle overlap for a long stretch, so a real crossing bridge can be
    far longer than the vessel is wide, while an ordinary vessel running between
    two bifurcations looks identical by length alone. Instead we *tentatively*
    merge and keep it only if the four surviving external ends genuinely form
    two near-collinear through-pairs -- i.e. only if the geometry really does
    look like two vessels passing through one another.

    Degrees are tracked as we go: a node that has already absorbed a bridge is
    degree 4 and must not absorb another, or crossings chain into degree-5+
    tangles that no rule can resolve cleanly.
    """
    lookup = {seg.index: seg for seg in segments}
    incidence: dict[int, list[tuple[int, bool]]] = {}
    for seg in segments:
        head_node, tail_node = seg.end_nodes
        if head_node:
            incidence.setdefault(head_node, []).append((seg.index, True))
        if tail_node:
            incidence.setdefault(tail_node, []).append((seg.index, False))

    node_alias: dict[int, int] = {}

    def resolve(node: int) -> int:
        while node in node_alias:
            node = node_alias[node]
        return node

    merged = 0
    for seg in segments:
        head_node, tail_node = seg.end_nodes
        if not head_node or not tail_node:
            continue
        a, b = resolve(head_node), resolve(tail_node)
        if a == b:
            continue
        # Only 3 + 3 merges, which yield exactly 3 + 3 - 2 = 4: a clean crossing.
        if len(incidence.get(a, ())) != 3 or len(incidence.get(b, ())) != 3:
            continue
        # Loose sanity bound only; the geometry test below is what decides.
        if seg.length > max(12.0, 8.0 * calibers.get(seg.index, 3.0)):
            continue

        external = [(i, h, a) for i, h in incidence[a] if i != seg.index]
        external += [(i, h, b) for i, h in incidence[b] if i != seg.index]
        if len(external) != 4:
            continue

        directions = [
            _outgoing_direction(lookup[i].path, h, _end_anchor(lookup[i], h, centroids))
            for i, h, _node in external
        ]
        if len(_greedy_through_pairs(directions, _MERGE_DOT)) != 2:
            continue  # not a crossing: leave the two bifurcations alone

        incidence[a] = [e for e in incidence[a] if e[0] != seg.index]
        incidence[a] += [e for e in incidence[b] if e[0] != seg.index]
        del incidence[b]
        node_alias[b] = a
        seg.contracted = True
        merged += 1

    # Rewrite every segment's endpoints onto the surviving node ids.
    for seg in segments:
        seg.end_nodes = (resolve(seg.end_nodes[0]), resolve(seg.end_nodes[1]))
    return merged


# ---------------------------------------------------------------------------
# Segment-level features
# ---------------------------------------------------------------------------
def _perivascular_background(ir: np.ndarray, vessel: np.ndarray, window: int = 41) -> np.ndarray:
    """Local mean of *non-vessel* pixels: the true background a vessel sits on.

    A plain box filter of the IR image is contaminated by the vessel itself,
    which is what makes a raw local-mean contrast feature so weak here.
    """
    outside = ~dilation(vessel, disk(3))
    weight = outside.astype(np.float32)
    total = uniform_filter(ir.astype(np.float32) * weight, size=window)
    count = uniform_filter(weight, size=window)
    background = total / np.maximum(count, 1e-3)
    # Where a window is entirely vessel, fall back to the global mean.
    background[count < 1e-2] = float(ir[outside].mean()) if outside.any() else float(ir.mean())
    return background.astype(np.float32)


def _segment_features(
    segments: list[Segment],
    seg_id: np.ndarray,
    candidate: np.ndarray,
    ir: np.ndarray,
    prob: np.ndarray,
) -> None:
    """Attach a physically-motivated feature vector to each segment, in place."""
    ir = ir.astype(np.float32)
    prob = prob.astype(np.float32)

    radius = distance_transform_edt(candidate).astype(np.float32)
    background = _perivascular_background(ir, candidate)

    # Relative optical density against the perivascular background. This is the
    # only photometric quantity with a real chance of separating A from V at
    # 815 nm, and only because it divides out the illumination gradient.
    optical_density = -np.log((ir + 1e-3) / (background + 1e-3))

    # Map every vessel pixel to its owning segment so we can profile the vessel
    # cross-section (needed for the arterial central light reflex).
    skel = seg_id > 0
    if skel.any():
        dist_to_skel, nearest = distance_transform_edt(~skel, return_indices=True)
        owner = seg_id[nearest[0], nearest[1]]
        radius_at_skel = radius[nearest[0], nearest[1]]
        rel_pos = np.clip(dist_to_skel / np.maximum(radius_at_skel, 1e-3), 0.0, 3.0)
    else:
        owner = np.zeros_like(seg_id)
        rel_pos = np.zeros(seg_id.shape, dtype=np.float32)

    # Pixels sitting in the vessel wall region, used as the reflex reference.
    wall = candidate & (rel_pos >= 0.35) & (rel_pos <= 0.75)

    wall_intensity: dict[int, float] = {}
    if wall.any():
        wall_owner = owner[wall]
        wall_values = ir[wall]
        order = np.argsort(wall_owner, kind="stable")
        wall_owner, wall_values = wall_owner[order], wall_values[order]
        for seg in segments:
            lo = int(np.searchsorted(wall_owner, seg.index, side="left"))
            hi = int(np.searchsorted(wall_owner, seg.index, side="right"))
            if hi > lo:
                wall_intensity[seg.index] = float(np.median(wall_values[lo:hi]))

    for seg in segments:
        rows = np.fromiter((p[0] for p in seg.path), dtype=np.intp, count=seg.length)
        cols = np.fromiter((p[1] for p in seg.path), dtype=np.intp, count=seg.length)

        seg_radius = radius[rows, cols]
        seg_od = optical_density[rows, cols]
        seg_ir = ir[rows, cols]
        seg_prob = prob[rows, cols]

        caliber = float(np.median(seg_radius)) * 2.0
        centre_intensity = float(np.median(seg_ir))
        reflex = centre_intensity - wall_intensity.get(seg.index, centre_intensity)

        head = np.array(seg.path[0], dtype=float)
        tail = np.array(seg.path[-1], dtype=float)
        chord = float(np.linalg.norm(tail - head))
        tortuosity = seg.length / chord if chord > 1.0 else 1.0

        seg.features = np.array(
            [
                caliber,
                float(np.std(seg_radius)),
                float(np.median(seg_od)),
                float(np.percentile(seg_od, 75) - np.percentile(seg_od, 25)) if seg.length > 3 else 0.0,
                reflex,                                   # arterial central light reflex
                reflex / max(caliber, 1e-3),              # reflex normalised by width
                float(np.median(seg_prob)),
                float(np.log1p(seg.length)),
                float(np.clip(tortuosity, 1.0, 4.0)),
                centre_intensity,
                float(np.median(background[rows, cols])) - centre_intensity,
            ],
            dtype=np.float32,
        )


# ---------------------------------------------------------------------------
# Constraint assembly and solving
# ---------------------------------------------------------------------------
def _apply_constraints(
    segments: list[Segment],
    dsu: ParityDSU,
    centroids: dict[int, np.ndarray],
) -> tuple[int, int, int, set[int]]:
    """Encode bifurcation (same) and crossing (opposite) rules. Returns counts."""
    lookup = {seg.index: seg for seg in segments}
    bifurcations = crossings = contradictions = 0
    conflicted: set[int] = set()

    for _node, ends in _node_incidence(segments).items():
        if len(ends) < 2:
            continue  # a free end constrains nothing
        directions = [
            _outgoing_direction(
                lookup[idx].path, is_head, _end_anchor(lookup[idx], is_head, centroids)
            )
            for idx, is_head in ends
        ]
        constraints, is_crossing = _node_constraints(directions)
        if is_crossing:
            crossings += 1
        elif len(ends) >= 3:
            bifurcations += 1

        for i, j, parity in constraints:
            if not dsu.union(ends[i][0] - 1, ends[j][0] - 1, parity):
                contradictions += 1
                # Remember who disagreed: everything propagated through this
                # component inherits a broken parity chain and must not be
                # asserted with confidence.
                conflicted.add(ends[i][0])
                conflicted.add(ends[j][0])

    return bifurcations, crossings, contradictions, conflicted


def _seed_votes(
    segments: list[Segment],
    seg_id: np.ndarray,
    seed_mask: np.ndarray,
) -> dict[int, dict[int, int]]:
    """Snap seed pixels onto the skeleton: segment index -> {label: pixel count}."""
    votes: dict[int, dict[int, int]] = {}
    seeded = seed_mask > 0
    if not seeded.any() or not (seg_id > 0).any():
        return votes

    _, nearest = distance_transform_edt(seg_id == 0, return_indices=True)
    owners = seg_id[nearest[0], nearest[1]][seeded]
    labels = seed_mask[seeded]
    for owner, label in zip(owners.tolist(), labels.tolist()):
        if owner <= 0:
            continue
        votes.setdefault(owner, {}).setdefault(int(label), 0)
        votes[owner][int(label)] += 1
    return votes


def _resolve_components(
    segments: list[Segment],
    dsu: ParityDSU,
    votes: dict[int, dict[int, int]],
    conflicted: set[int],
) -> tuple[dict[int, int], dict[str, int]]:
    """Pick, for each constraint component, which of its two labelings is right."""
    # base_scores[root][orientation] accumulates evidence for that orientation.
    components: dict[int, list[int]] = {}
    parities: dict[int, int] = {}
    for seg in segments:
        # Contracted crossing bridges are not graph edges any more; they take
        # their label from the through-vessel they lie on (_label_contracted).
        if seg.contracted:
            continue
        root, parity = dsu.find(seg.index - 1)
        components.setdefault(root, []).append(seg.index)
        parities[seg.index] = parity

    features = {seg.index: seg.features for seg in segments}
    lengths = {seg.index: seg.length for seg in segments}

    # Which labels actually had to travel through the broken part of the graph?
    # A contradiction does not invalidate a whole component -- segments between
    # the seed and the conflict are still carried by sound constraints. So delete
    # the conflicted segments and see what a seed can still reach: whatever is
    # only reachable *through* a conflict is the part we cannot stand behind.
    adjacency: dict[int, set[int]] = {}
    for ends in _node_incidence(segments).values():
        touching = [idx for idx, _is_head in ends]
        for a in touching:
            for b in touching:
                if a != b:
                    adjacency.setdefault(a, set()).add(b)

    seeded_segments = {
        idx for idx, v in votes.items() if any(k in (ARTERY, VEIN) for k in v)
    }
    trusted: set[int] = {i for i in seeded_segments if i not in conflicted}
    frontier = list(trusted)
    while frontier:
        nxt: list[int] = []
        for cur in frontier:
            for nb in adjacency.get(cur, ()):
                if nb in trusted or nb in conflicted:
                    continue
                trusted.add(nb)
                nxt.append(nb)
        frontier = nxt

    # Segment-level RF, trained only on the segments the user actually seeded.
    proba = _train_segment_rf(segments, votes, features)

    seg_label: dict[int, int] = {}
    confidence: dict[int, float] = {}
    stats = {
        "seeded_components": 0,
        "rf_components": 0,
        "unlabelled_components": 0,
        "low_confidence": 0,
    }

    for root, members in components.items():
        # ARTERY -> orientation bit 0, VEIN -> orientation bit 1.
        score = [0.0, 0.0]
        seeded = False
        for idx in members:
            member_votes = votes.get(idx, {})
            for label, count in member_votes.items():
                if label not in (ARTERY, VEIN):
                    continue
                seeded = True
                bit = 0 if label == ARTERY else 1
                score[bit ^ parities[idx]] += float(count)

        if seeded:
            stats["seeded_components"] += 1
        elif proba is not None:
            # No seed here: let the forest vote, but only over the two
            # topologically consistent labelings -- never per segment freely.
            for idx in members:
                p_artery, p_vein = proba[idx]
                weight = float(lengths[idx])
                score[parities[idx]] += weight * p_artery
                score[1 ^ parities[idx]] += weight * p_vein
            stats["rf_components"] += 1
        else:
            stats["unlabelled_components"] += 1
            for idx in members:
                seg_label[idx] = UNKNOWN
                confidence[idx] = 0.0
            continue

        # How decisively did this component pick its orientation? Unanimous seeds
        # (or a confident forest) give a margin near 1; a near-tie gives ~0.
        total = score[0] + score[1]
        margin = abs(score[0] - score[1]) / total if total > 0 else 0.0

        # A forest-labelled component has no seed to reach out from, so trust it
        # only if nothing in it contradicted.
        rf_broken = not seeded and any(idx in conflicted for idx in members)

        base = 0 if score[0] >= score[1] else 1
        for idx in members:
            seg_label[idx] = ARTERY if (base ^ parities[idx]) == 0 else VEIN
            if seeded:
                # Reachable from a seed without crossing a contradiction? Then the
                # constraints that carried this label are sound.
                confidence[idx] = margin if idx in trusted else _CONFLICTED_CONFIDENCE
            else:
                confidence[idx] = _CONFLICTED_CONFIDENCE if rf_broken else margin

    # The user's seeds are authoritative and always win, even against the
    # component's own orientation. Without this a seeded segment could still be
    # flipped by a bad constraint elsewhere in its component, so clicking the
    # wrong vessel would not fix it and the tool would never converge. Seeding a
    # segment now always pins that segment, at full confidence.
    for idx, member_votes in votes.items():
        if member_votes:
            seg_label[idx] = max(member_votes.items(), key=lambda kv: kv[1])[0]
            confidence[idx] = 1.0

    # Anything we cannot actually stand behind is reported as UNKNOWN rather than
    # guessed. Grey tells the user exactly where to look; a confident wrong colour
    # does not.
    for idx, label in list(seg_label.items()):
        if label in (ARTERY, VEIN) and confidence.get(idx, 0.0) < _MIN_CONFIDENCE:
            seg_label[idx] = UNKNOWN
            stats["low_confidence"] += 1

    return seg_label, stats


def _train_segment_rf(
    segments: list[Segment],
    votes: dict[int, dict[int, int]],
    features: dict[int, np.ndarray],
) -> dict[int, tuple[float, float]] | None:
    """Random forest over *segments* (not pixels), trained on the seeded ones."""
    train_x, train_y = [], []
    for idx, member_votes in votes.items():
        av = {k: v for k, v in member_votes.items() if k in (ARTERY, VEIN)}
        if not av or idx not in features or features[idx].size == 0:
            continue
        train_x.append(features[idx])
        train_y.append(max(av.items(), key=lambda kv: kv[1])[0])

    # Only trust the appearance model once it has actually seen enough of both
    # classes. Arteries and veins are near-indistinguishable at 815 nm, so a
    # forest fitted to two or three seeded segments does not generalise -- it
    # just paints every unseeded fragment a confident red or blue. On a real
    # scan that meant 84 components labelled from ~4 training segments and zero
    # pixels left "unknown". Grey is the honest answer: it tells the user
    # exactly where another seed is needed.
    per_class = Counter(train_y)
    if len(per_class) < 2 or min(per_class.values()) < _MIN_RF_SEGMENTS_PER_CLASS:
        return None

    try:
        from sklearn.ensemble import RandomForestClassifier
    except ImportError:
        return None

    clf = RandomForestClassifier(
        n_estimators=300,
        min_samples_leaf=1,
        class_weight="balanced",
        random_state=11,
        n_jobs=-1,
    )
    clf.fit(np.vstack(train_x), np.asarray(train_y))

    valid = [seg for seg in segments if seg.features.size]
    if not valid:
        return None
    predicted = clf.predict_proba(np.vstack([seg.features for seg in valid]))
    classes = list(clf.classes_)
    a_col = classes.index(ARTERY)
    v_col = classes.index(VEIN)
    return {
        seg.index: (float(row[a_col]), float(row[v_col]))
        for seg, row in zip(valid, predicted)
    }


def _label_contracted(
    segments: list[Segment],
    seg_label: dict[int, int],
    centroids: dict[int, np.ndarray],
) -> None:
    """Give each contracted crossing bridge the class of the vessel it lies on.

    The bridge is the overlap region at an A/V crossing. Geometrically it is
    part of whichever through-path runs most nearly parallel to it, so inherit
    that path's label rather than leaving a grey gap at every crossing.
    """
    lookup = {seg.index: seg for seg in segments}
    incidence = _node_incidence(segments)

    for seg in segments:
        if not seg.contracted or seg.index in seg_label:
            continue
        node = seg.end_nodes[0] or seg.end_nodes[1]
        ends = incidence.get(node, [])
        bridge_dir = _outgoing_direction(seg.path, from_head=True)

        best_label, best_alignment = UNKNOWN, -1.0
        for idx, is_head in ends:
            label = seg_label.get(idx)
            if label in (None, UNKNOWN):
                continue
            direction = _outgoing_direction(
                lookup[idx].path, is_head, _end_anchor(lookup[idx], is_head, centroids)
            )
            alignment = abs(float(bridge_dir @ direction))
            if alignment > best_alignment:
                best_alignment, best_label = alignment, label
        seg_label[seg.index] = best_label


def classify_av_graph(
    candidate: np.ndarray,
    ir: np.ndarray,
    prob: np.ndarray,
    seed_mask: np.ndarray,
) -> dict:
    """Label the vessel skeleton artery/vein by graph propagation from seeds.

    Parameters
    ----------
    candidate : bool HxW      binary vessel mask
    ir        : float HxW     IR localizer, normalised to [0, 1]
    prob      : float HxW     vessel probability map
    seed_mask : uint8 HxW     user seeds, 0 / 1=artery / 2=vein / 3=unknown

    Returns
    -------
    dict with:
      skel_labels : uint8 HxW  labels on the skeleton (0 off-skeleton)
      seg_id      : int32 HxW  segment index per skeleton pixel
      stats       : dict       segment/node/crossing counts and contradictions
    """
    candidate = np.asarray(candidate, dtype=bool)
    skel_labels = np.zeros(candidate.shape, dtype=np.uint8)
    empty_stats = {
        "segments": 0,
        "bifurcations": 0,
        "crossings": 0,
        "merged_crossings": 0,
        "contradictions": 0,
        "seeded_components": 0,
        "rf_components": 0,
        "unlabelled_components": 0,
        "low_confidence": 0,
    }
    if not candidate.any():
        return {"skel_labels": skel_labels, "seg_id": np.zeros(candidate.shape, np.int32), "stats": empty_stats}

    skel = skeletonize(candidate)
    if not skel.any():
        return {"skel_labels": skel_labels, "seg_id": np.zeros(candidate.shape, np.int32), "stats": empty_stats}

    segments, seg_id, centroids = _build_segments(skel)
    if not segments:
        return {"skel_labels": skel_labels, "seg_id": seg_id, "stats": empty_stats}

    _segment_features(segments, seg_id, candidate, ir, prob)
    calibers = {seg.index: float(seg.features[0]) for seg in segments if seg.features.size}
    merged = _merge_split_crossings(segments, calibers, centroids)

    dsu = ParityDSU(len(segments))
    bifurcations, crossings, contradictions, conflicted = _apply_constraints(
        segments, dsu, centroids
    )

    votes = _seed_votes(segments, seg_id, seed_mask)
    seg_label, resolve_stats = _resolve_components(segments, dsu, votes, conflicted)
    _label_contracted(segments, seg_label, centroids)

    # Paint segment labels back onto the skeleton. Anything the graph could not
    # decide stays UNKNOWN so the user can see exactly where to add a seed.
    lut = np.full(len(segments) + 1, UNKNOWN, dtype=np.uint8)
    lut[0] = 0
    for idx, label in seg_label.items():
        lut[idx] = np.uint8(label)
    skel_labels = lut[seg_id]
    skel_labels[~skel] = 0

    stats = {
        "segments": len(segments),
        "bifurcations": bifurcations,
        "crossings": crossings,
        "merged_crossings": merged,
        "contradictions": contradictions,
        **resolve_stats,
    }
    return {"skel_labels": skel_labels, "seg_id": seg_id, "stats": stats}
