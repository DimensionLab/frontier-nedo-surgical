# SPDX-License-Identifier: Apache-2.0
"""Measurements turned into reported quantities: stresses (Pa) and rod forces (N)."""

from __future__ import annotations

import torch
from frontier_nedo.energy import SolidHyperelastic


def max_von_mises(term: SolidHyperelastic, x: torch.Tensor) -> torch.Tensor:
    """Largest Cauchy von Mises stress over the term's tetrahedra (Pa)."""
    with torch.enable_grad():
        return term.von_mises(x).max().detach()


def rod_tension(
    x: torch.Tensor, segments: torch.Tensor, rest_length: torch.Tensor, ea: float
) -> torch.Tensor:
    """Axial force per segment, ``EA * strain`` (N, positive in tension)."""
    length = (x[segments[:, 1]] - x[segments[:, 0]]).norm(dim=-1)
    return ea * (length / rest_length.to(x.dtype) - 1.0)
