# SPDX-License-Identifier: Apache-2.0
import numpy as np
import pytest
import torch
from frontier.solvers import registry

from frontier_nedo_surgical import PROBLEMS
from frontier_nedo_surgical.trees import grow_trees, organ_trees

registry.register("frontier.problems", "surgical", PROBLEMS)


def _sheet(k: int = 12) -> tuple[np.ndarray, np.ndarray]:
    xs, ys = np.meshgrid(np.linspace(0, 1, k), np.linspace(0, 1, k))
    pts = np.stack([xs.ravel(), ys.ravel(), np.zeros(k * k)], 1)
    tris = []
    for j in range(k - 1):
        for i in range(k - 1):
            a = j * k + i
            tris += [(a, a + 1, a + k), (a + 1, a + k + 1, a + k)]
    return pts, np.asarray(tris)


def test_a_tree_lies_on_the_surface_and_repeats_for_a_seed() -> None:
    pts, tris = _sheet()
    tree = grow_trees(pts, tris, "vessel", seed=3)
    assert tree.n_points > 20
    assert tree.segments.max() < tree.n_points
    assert np.allclose(tree.bary.sum(1), 1.0)
    assert (tree.radius > 0).all()
    again = grow_trees(pts, tris, "vessel", seed=3)
    assert np.array_equal(again.tri, tree.tri)
    # one root; a parent is at least as thick as each child (pipe model)
    parent, child = tree.segments.T
    assert len(set(range(tree.n_points)) - set(child.tolist())) == 1
    assert np.all(tree.radius[parent] >= tree.radius[child] - 1e-7)


def test_organ_trees_keep_to_the_tissue_and_the_callers_numbering() -> None:
    pts, tris = _sheet()
    # a second sheet beside the first that is not tissue
    other = pts + np.array([2.0, 0.0, 0.0])
    points = np.concatenate([pts, other])
    triangles = np.concatenate([tris, tris + len(pts)])
    bodies = [
        {"name": "lobe", "points": [0, len(pts)], "material": "tissue"},
        {"name": "pad", "points": [len(pts), 2 * len(pts)], "material": "rubber"},
    ]
    trees = organ_trees(points, triangles, bodies)
    assert [t.kind for t in trees] == ["vessel", "vein", "nerve"]
    for t in trees:
        assert (triangles[t.tri] < len(pts)).all()


def test_organ_scenarios_offer_trees_to_the_views() -> None:
    pytest.importorskip("frontier_train.learned_solver.detail")
    from frontier_train.learned_solver.detail import follow, surface_triangles

    gen = torch.Generator().manual_seed(3)
    problem = registry.build_problem("surgical/organ_probe", {"steps": 1, "resolution": 5}, gen)
    geometry = problem.geometry()
    assert geometry is not None
    rest = problem.initial().x.detach().double().numpy()
    tris = surface_triangles(geometry.cells.numpy(), geometry.cell_types.numpy(), rest.shape[0])
    trees = problem.surface_trees(rest, tris, [])  # type: ignore[attr-defined]
    assert trees and all(t.n_points > 0 for t in trees)
    pos = follow(trees[0], rest[None], tris)
    assert pos.shape == (1, trees[0].n_points, 3) and np.isfinite(pos).all()
