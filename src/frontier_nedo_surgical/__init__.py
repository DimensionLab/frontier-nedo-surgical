# SPDX-License-Identifier: Apache-2.0
"""Surgical and interventional simulators on the Neural Deformation Optimizer.

Problems (collection ``surgical``): ``organ_probe``, ``organ_grasp``, ``vessel_wire``,
``suture_close``. :mod:`.realtime` holds the fixed-mesh organ step with closed-form gradients
(workstation real time and the ONNX export for the browser demo).
"""

from .scenarios import PROBLEMS

__all__ = ["PROBLEMS"]
