# SPDX-License-Identifier: Apache-2.0
"""Trained learned solvers shipped with the extension.

``guidewire_solver()`` is the default NeDO model for ``surgical/guidewire_insertion``: a
pooled NeDO network (width 89) trained on the energy alone and fine-tuned on full 90-step
insertions with the deployed iteration budget, ``GUIDEWIRE_ITERATIONS``, and the solver
memory carried after it. ``shipped_card()`` gives its lineage and held-out results.

    from frontier.solvers import build_problem, solve
    from frontier_nedo_surgical.learned import GUIDEWIRE_ITERATIONS, guidewire_solver

    problem = build_problem("surgical/guidewire_insertion", {"roll_rate": 2.0, "steps": 90})
    state, report = solve(guidewire_solver(), problem, problem.initial(),
                          iterations=GUIDEWIRE_ITERATIONS)
"""

from __future__ import annotations

from importlib.resources import as_file, files
from typing import Any

import torch
from frontier_nedo import NeDO

GUIDEWIRE_MODEL = "models/guidewire.pt"
# the iteration budget the model was fine-tuned for, with the memory carried after it
GUIDEWIRE_ITERATIONS = 20

_NEDO_PARAMS = ("width", "depth", "history", "initial_scale", "pool", "cells")


def nedo_from_checkpoint(data: dict[str, Any]) -> NeDO:
    """NeDO from a checkpoint dict: ``model`` (state dict) and ``card.model_params``."""
    card = data.get("card") or {}
    params = dict(data.get("config") or card.get("model_params") or {})
    solver = NeDO(**{k: v for k, v in params.items() if k in _NEDO_PARAMS})
    solver.load_state_dict(data.get("state_dict") or data.get("model") or data)
    return solver.eval()


def shipped_card(name: str = GUIDEWIRE_MODEL) -> dict[str, Any]:
    """The card stored with a shipped model: architecture, scenario, budget, training."""
    with as_file(files(__package__) / name) as path:
        return dict(torch.load(path, map_location="cpu", weights_only=True)["card"])


def guidewire_solver() -> NeDO:
    """The shipped guidewire model, in evaluation mode on the CPU."""
    with as_file(files(__package__) / GUIDEWIRE_MODEL) as path:
        data = torch.load(path, map_location="cpu", weights_only=True)
    return nedo_from_checkpoint(data)
