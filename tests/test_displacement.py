# SPDX-License-Identifier: Apache-2.0
"""Surgical problems in the displacement form: the organ probe (frontier-nedo terms only)
and the guidewire (its own rod and lumen terms read positions through the problem). The
float64 steps are the same as in the absolute form."""

from __future__ import annotations

from typing import Any

import pytest
import torch
from frontier.solvers import State, build_problem, reference, registry
from frontier_nedo import Problem
from frontier_nedo.energy import reads_displacements
from frontier_nedo.precision import converged, floor, term_errors

from frontier_nedo_surgical import PROBLEMS
from frontier_nedo_surgical.guidewire import BarrierLumen, FramedRod

registry.register(registry.PROBLEMS, "surgical", PROBLEMS)


def build(scenario: str, params: dict[str, Any], displacement: bool) -> Problem:
    return build_problem(  # type: ignore[return-value]
        scenario, {**params, "displacement": displacement}, torch.Generator().manual_seed(0)
    )


def test_the_wire_terms_read_positions() -> None:
    assert not vars(BarrierLumen).get("displacement")
    assert not vars(FramedRod).get("displacement")


def test_organ_probe_terms_and_floor() -> None:
    params = {"steps": 1}
    absolute = build("surgical/organ_probe", params, False)
    shifted = build("surgical/organ_probe", params, True)
    ca, cd = converged(absolute), converged(shifted)
    # each form's solution solves the other form's step to the reference tolerance
    assert cd.r0 == pytest.approx(ca.r0, rel=1e-9)
    floor_a = float(absolute.gradient(ca.x, ca.step).norm())
    across = float(absolute.gradient(shifted.positions(cd.x), ca.step).norm())
    assert across <= 2.0 * max(floor_a, 1e-10 * ca.r0)
    size = float(absolute.scene.rest.double().abs().max())
    # a soft solid: positions agree to the tolerance over its softest mode (6e-10 m here)
    assert float((ca.x - shifted.positions(cd.x)).norm(dim=-1).max()) <= 1e-7 * size
    assert all(reads_displacements(t) for t in shifted.terms)
    for r in term_errors(shifted, cd):
        assert r["error"] <= 2.0 * r["storage"] + 1e-6 * r["r0"], r
    assert floor(shifted, cd) <= floor(absolute, ca)


@pytest.mark.parametrize("steps", [2])
def test_guidewire_steps_are_the_same_in_both_forms(steps: int) -> None:
    params = {"steps": steps}
    runs = []
    for displacement in (False, True):
        p = build("surgical/guidewire_insertion", params, displacement)
        state = p.initial()
        state = State(state.x.double(), None if state.v is None else state.v.double())
        for _ in range(steps):
            state, _ = reference(p, state)
        runs.append(p.positions(state.x))
        start = p.positions(p.initial().x.double())
    moved = float((runs[0] - start).norm(dim=-1).max())
    assert moved > 1e-5  # the wire advanced
    assert float((runs[0] - runs[1]).norm(dim=-1).max()) <= 1e-6  # 1 micron
