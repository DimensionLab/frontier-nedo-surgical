# SPDX-License-Identifier: Apache-2.0
"""Arteries, veins and nerves on an organ surface, for the views.

Trees grow once on the rest surface by space colonisation (Runions et al. 2007): attractor
points sampled on the surface pull the nearest tree node within an influence radius, each
pulled node grows one step towards the mean direction of its attractors, and attractors
closer than a kill radius to any node are removed. Every new node is snapped back onto the
surface. Radii follow the pipe model, ``r_parent ** g = sum(r_child ** g)`` with ``g = 2.5``
(between Murray's 3 and da Vinci's 2), so radius falls off over the generations.

Every node is bound to a surface triangle by barycentric weights, so it follows the solver's
deformation. The organ scenarios hand the trees to rollouts through the problem hook
``surface_trees(points, triangles, bodies)`` (see ``frontier_train.learned_solver.detail``);
viewers draw them as tubes and offline renderers read the same objects.

The generator is deterministic for a seed. It is illustration detail, not anatomy: the trees
do not take part in the solve.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.spatial import KDTree

# Tree kinds: count of roots, root and leaf radius and growth step as fractions of the
# surface diagonal, attractor count (more attractors, denser tree), seed. Arteries and veins
# enter together on one side of the organ, the nerve runs in from one end.
KINDS: dict[str, dict[str, Any]] = {
    "vessel": {"roots": 1, "root": 0.008, "leaf": 0.0009, "step": 0.016, "attractors": 260,
               "seed": 1},
    "vein": {"roots": 1, "root": 0.01, "leaf": 0.001, "step": 0.016, "attractors": 200,
             "seed": 2},
    "nerve": {"roots": 1, "root": 0.0035, "leaf": 0.0009, "step": 0.02, "attractors": 45,
              "seed": 3},
}  # fmt: skip

ORGAN_TREES = ("vessel", "vein", "nerve")


@dataclass
class SurfaceTree:
    """Polylines bound to a triangle surface (the fields of
    ``frontier_train.learned_solver.detail.SurfaceTree``).

    ``tri (M,)`` triangle index of every node, ``bary (M, 3)`` its barycentric weights,
    ``radius (M,)`` tube radius in metres, ``depth (M,)`` branching depth (0 at the root),
    ``segments (S, 2)`` (parent, child) node pairs.
    """

    kind: str
    tri: np.ndarray
    bary: np.ndarray
    radius: np.ndarray
    depth: np.ndarray
    segments: np.ndarray

    @property
    def n_points(self) -> int:
        return int(self.tri.shape[0])


def _areas(points: np.ndarray, tris: np.ndarray) -> np.ndarray:
    a, b, c = (points[tris[:, i]] for i in range(3))
    return 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)


def normals(points: np.ndarray, tris: np.ndarray) -> np.ndarray:
    """Unit face normals."""
    a, b, c = (points[tris[:, i]] for i in range(3))
    n = np.cross(b - a, c - a)
    return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-20)


def sample_surface(
    points: np.ndarray, tris: np.ndarray, n: int, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``n`` area-uniform samples: (positions, triangle index, barycentric weights)."""
    area = _areas(points, tris)
    t = rng.choice(len(tris), size=n, p=area / area.sum())
    u, v = rng.random(n), rng.random(n)
    flip = u + v > 1
    u[flip], v[flip] = 1 - u[flip], 1 - v[flip]
    bary = np.stack([1 - u - v, u, v], axis=1)
    pos = np.einsum("nk,nkd->nd", bary, points[tris[t]])
    return pos, t, bary


def _pipe_radii(parent: np.ndarray, leaf: float, g: float = 2.5) -> np.ndarray:
    """Pipe-model radii: leaves get ``leaf``, a parent ``(sum r_child ** g) ** (1/g)``.
    Nodes are created after their parents, so a reverse sweep sees children first."""
    acc = np.zeros(len(parent))
    has_child = np.zeros(len(parent), bool)
    has_child[parent[parent >= 0]] = True
    acc[~has_child] = leaf**g
    for i in range(len(parent) - 1, -1, -1):
        if parent[i] >= 0:
            acc[parent[i]] += acc[i]
    return acc ** (1.0 / g)


def _smooth(
    tri: np.ndarray, bary: np.ndarray, parent: np.ndarray, points: np.ndarray, tris: np.ndarray,
    passes: int,
) -> None:  # fmt: skip
    """Relax node positions along the tree and re-snap them, which removes the zig-zag the
    snapping leaves. Roots, forks and leaves stay."""
    size = float(np.linalg.norm(points.max(0) - points.min(0)))
    dense_p, dense_t, dense_b = sample_surface(points, tris, 60_000, np.random.default_rng(0))
    snap = KDTree(dense_p)
    child_count = np.bincount(parent[parent >= 0], minlength=len(parent))
    only_child = np.full(len(parent), -1)
    for i, p in enumerate(parent):
        if p >= 0 and child_count[p] == 1:
            only_child[p] = i
    inner = np.flatnonzero((parent >= 0) & (only_child >= 0))
    for _ in range(passes):
        pos = np.einsum("mk,mkd->md", bary, points[tris[tri]])
        target = 0.5 * pos[inner] + 0.25 * (pos[parent[inner]] + pos[only_child[inner]])
        dist, j = snap.query(target)
        ok = dist < 0.05 * size
        tri[inner[ok]] = dense_t[j[ok]]
        bary[inner[ok]] = dense_b[j[ok]]


def grow_trees(
    points: np.ndarray,
    tris: np.ndarray,
    kind: str = "vessel",
    *,
    seed: int | None = None,
    root_at: np.ndarray | None = None,
    smooth: int = 6,
    max_iterations: int = 400,
) -> SurfaceTree:
    """Grow a tree of ``kind`` (:data:`KINDS`) on the surface ``points (N, 3)``,
    ``tris (F, 3)``, starting near ``root_at`` (default: a random surface point)."""
    spec = KINDS[kind]
    points = np.asarray(points, np.float64)
    rng = np.random.default_rng(spec["seed"] if seed is None else seed)
    size = float(np.linalg.norm(points.max(0) - points.min(0)))
    d = spec["step"] * size
    influence, kill = 6.0 * d, 1.5 * d
    dense_p, dense_t, dense_b = sample_surface(points, tris, 60_000, rng)
    snap = KDTree(dense_p)
    attr_p, _, _ = sample_surface(points, tris, spec["attractors"], rng)
    alive = np.ones(len(attr_p), bool)
    face_n = normals(points, tris)
    roots = spec["roots"]
    start = root_at if root_at is not None else dense_p[rng.integers(len(dense_p))]
    _, near = snap.query(np.asarray(start)[None], k=max(roots * 40, 1))
    root_ids = rng.choice(np.atleast_1d(np.asarray(near)).ravel(), size=roots, replace=False)
    pos = [dense_p[i] for i in root_ids]
    tri = [int(dense_t[i]) for i in root_ids]
    bary = [dense_b[i] for i in root_ids]
    parent = [-1] * roots

    for _ in range(max_iterations):
        if not alive.any():
            break
        nodes = np.asarray(pos)
        tree = KDTree(nodes)
        ap = attr_p[alive]
        dist, owner = tree.query(ap, distance_upper_bound=influence)
        pulled = np.isfinite(dist)
        if not pulled.any():
            # nothing in reach: the node nearest to any attractor grows towards it
            dist, owner = tree.query(ap)
            pulled = np.arange(len(ap)) == int(np.argmin(dist))
        pull = np.zeros_like(nodes)
        vec = ap[pulled] - nodes[owner[pulled]]
        vec /= np.maximum(np.linalg.norm(vec, axis=1, keepdims=True), 1e-12)
        np.add.at(pull, owner[pulled], vec)
        grew = 0
        for i in np.flatnonzero(np.linalg.norm(pull, axis=1) > 1e-9):
            # grow along the surface: drop the normal part of the pull
            nrm = face_n[tri[i]]
            direction = pull[i] - np.dot(pull[i], nrm) * nrm
            if np.linalg.norm(direction) < 1e-9:
                continue
            direction /= np.linalg.norm(direction)
            _, j = snap.query(nodes[i] + d * direction)
            p = dense_p[j]
            if np.linalg.norm(p - nodes[i]) < 0.3 * d:
                continue  # snapped back onto itself
            pos.append(p)
            tri.append(int(dense_t[j]))
            bary.append(dense_b[j])
            parent.append(int(i))
            grew += 1
        if not grew:
            break
        reached = KDTree(np.asarray(pos)).query(attr_p, distance_upper_bound=kill)[0]
        alive &= ~np.isfinite(reached)

    parent_a = np.asarray(parent, np.int64)
    tri_a = np.asarray(tri, np.int64)
    bary_a = np.asarray(bary, np.float64).reshape(-1, 3)
    if smooth:
        _smooth(tri_a, bary_a, parent_a, points, tris, smooth)
    leaf = spec["leaf"] * size
    radius = _pipe_radii(parent_a, leaf)
    radius *= min(1.0, spec["root"] * size / max(float(radius.max()), 1e-12))
    radius = np.maximum(radius, leaf)
    depth = np.zeros(len(parent_a), np.int32)
    for i in range(len(parent_a)):  # parents come first
        if parent_a[i] >= 0:
            fork = int((parent_a == parent_a[i]).sum() > 1)
            depth[i] = depth[parent_a[i]] + fork
    child = np.flatnonzero(parent_a >= 0)
    return SurfaceTree(
        kind=kind,
        tri=tri_a,
        bary=bary_a,
        radius=radius.astype(np.float32),
        depth=depth,
        segments=np.stack([parent_a[child], child], 1).reshape(-1, 2),
    )


def organ_trees(
    points: np.ndarray,
    triangles: np.ndarray,
    bodies: Sequence[Mapping[str, Any]],
    *,
    kinds: Sequence[str] = ORGAN_TREES,
) -> list[SurfaceTree]:
    """The ``surface_trees`` hook of the organ scenarios: an artery, a vein and a nerve tree
    on the triangles of each tissue body (all triangles when no body is marked tissue), bound
    to ``triangles``."""
    tris = np.asarray(triangles, dtype=np.int64)
    points = np.asarray(points, np.float64)
    groups = [
        (int(b["points"][0]), int(b["points"][1]))
        for b in bodies
        if b.get("material") == "tissue" and isinstance(b.get("points"), list | tuple)
    ] or [(0, len(points))]
    out: list[SurfaceTree] = []
    for lo, hi in groups:
        index = np.flatnonzero(((tris >= lo) & (tris < hi)).all(1))
        if len(index) < 8:
            continue
        sub = tris[index]
        used = points[np.unique(sub)]
        low, high = used.min(0), used.max(0)
        for kind in kinds:
            # vessels enter together on the far side; the nerve starts at one end
            anchor = (low + high) / 2
            if kind == "nerve":
                anchor[0] = low[0]
            else:
                anchor[1] = high[1]
            tree = grow_trees(points, sub, kind, root_at=anchor)
            tree.tri = index[tree.tri]  # back to the caller's triangle numbering
            out.append(tree)
    return out
