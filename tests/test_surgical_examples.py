# SPDX-License-Identifier: Apache-2.0
"""The interactive examples: each runs three frames at its coarse level and writes a valid
web rollout (.frr); the specs list, validate and name a shipped model with its card."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from frontier.examples import LEVEL_NAMES, ExampleSpec, read_header, read_web, spec_json, write_web
from frontier.examples.capture import frame_limit
from frontier.solvers import registry
from frontier_nedo.examples import card

from frontier_nedo_surgical.examples import examples
from frontier_nedo_surgical.scenarios import PROBLEMS

registry.register(registry.PROBLEMS, "surgical", PROBLEMS)  # also before installation

SLOW = set()


def _cases() -> list[object]:
    return [
        pytest.param(s, id=s.id, marks=[pytest.mark.slow] if s.id in SLOW else [])
        for s in examples()
    ]


@pytest.mark.parametrize("spec", _cases())
def test_spec_lists_and_validates(spec: ExampleSpec) -> None:
    doc = spec_json(spec)
    assert json.loads(json.dumps(doc)) == doc
    assert spec.model is not None and doc["model"]["sha256"] == spec.model.sha256()
    assert spec.validate({}) == spec.defaults()
    # units live in the unit field, not in names; the summary is one sentence
    units = ("_mm", "_n", "_kpa", "_mpa", "_deg", "_rad", "_pct", "_g", "_l", "_n_per_mm")
    assert not [n for n in (*spec.fields, *spec.signals) if n.endswith(units)]
    assert spec.summary.count(". ") == 0 and spec.summary.endswith(".")
    assert {lv.name for lv in spec.levels} <= set(LEVEL_NAMES)
    assert "coarse" in {lv.name for lv in spec.levels}
    for p in spec.params:
        if p.kind in ("float", "int"):
            assert p.min is not None and p.max is not None and p.min <= p.default <= p.max
    assert spec.fields[0] == "displacement"


@pytest.mark.parametrize("spec", _cases())
def test_shipped_model_has_a_card_beside_it(spec: ExampleSpec) -> None:
    assert spec.model is not None
    assert card(spec.model)["model_params"]["width"] > 0
    card_file = spec.model.path().parent / spec.model.name.replace(".pt", ".model_card.json")
    if card_file.is_file():
        assert json.loads(card_file.read_text())["model_params"]["width"] > 0


@pytest.mark.parametrize("spec", _cases())
def test_three_coarse_frames_write_a_valid_rollout(spec: ExampleSpec, tmp_path: Path) -> None:
    seen: list[float] = []
    with frame_limit(3):
        rollout = spec.run(None, "coarse", seen.append)
    path = write_web(rollout, tmp_path / f"{spec.id}.frr")
    header, _ = read_header(path)
    assert header["frames"] == 3 and header["example"] == spec.id and header["level"] == "coarse"
    assert [f["name"] for f in header["fields"]] == list(spec.fields)
    assert [s["name"] for s in header["signals"]] == list(spec.signals)
    assert spec.model is not None and header["model"]["sha256"] == spec.model.sha256()
    assert len(header["solver"]) >= 2 and seen and seen[-1] == 1.0
    back = read_web(path)
    for part in back.parts:
        assert np.isfinite(part.frame(2)).all()
    assert any(p.moving for p in back.parts if p.kind != "obstacle")
