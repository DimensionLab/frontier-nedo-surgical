# SPDX-License-Identifier: Apache-2.0
"""Export the organ-probe step for the browser demo or another runtime.

    python -m frontier_nedo_surgical.export --checkpoint last.pt --out web/model

writes ``organ.onnx`` (one time step, fixed mesh, float32) and ``organ.json`` (rest
positions, surface triangles, obstacles, the probe path and what the step expects). The
browser demo in ``web/`` loads both. Without ``--checkpoint`` the network is untrained.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, cast

import torch
from frontier_nedo import NeDO

from .learned import nedo_from_checkpoint
from .realtime import INPUTS, OUTPUTS, FusedStep, export_onnx
from .scenarios import PROBLEMS

DEMO_CASE: dict[str, Any] = {
    "size": 0.055,
    "aspect_y": 0.7,
    "aspect_z": 0.45,
    "resolution": 9,
    "young": 5000,
    "poisson": 0.47,
    "ligament_stiffness": 20,
    "contact_force": 0.5,
    "probe_force": 2.0,
    "probe_radius": 0.005,
    "probe_x": 0.1,
    "probe_y": 0.0,
    "probe_tilt": 0.2,
    "indent": 0.01,
    "sweep": 0.01,
    "friction": 0.2,
}


def load_solver(path: str | Path | None) -> NeDO:
    """NeDO from a Frontier learned-solver checkpoint (or untrained when ``path`` is None)."""
    if path is None:
        return NeDO()
    data = torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(data, dict):
        return nedo_from_checkpoint(data)
    solver = NeDO()
    solver.load_state_dict(data)
    return solver.eval()


def scene_json(problem: Any, fused: FusedStep, case: dict[str, Any]) -> dict[str, Any]:
    """What the demo needs besides the graph: mesh, obstacles and the probe path."""
    scene = problem.scene
    probe = next(o for o in problem.obstacles if o.name == "probe")
    q = probe.params
    times = [k * problem.dt for k in range(problem.steps + 1)]
    path = [fused.offsets_at(problem, t)[fused.obstacles.index(probe)].tolist() for t in times]
    return {
        "format": 1,
        "scenario": "surgical/organ_probe",
        "parameters": case,
        "units": {"length": "m", "time": "s"},
        "dt": problem.dt,
        "iterations": fused.iterations,
        "vertices": scene.vertex_count,
        "tetrahedra": int(scene.tets.shape[0]),
        "rest": [round(v, 7) for v in scene.rest.reshape(-1).tolist()],
        "pinned": [int(i) for i in torch.nonzero(scene.pinned).flatten().tolist()],
        "surface": [int(i) for i in scene.triangles.reshape(-1).tolist()],
        "initial_log_scale": math.log(fused.network.initial_scale),
        "obstacles": [
            {
                "name": o.name,
                "kind": o.kind,
                "row": cast(torch.Tensor, fused.obstacle_data)[i].tolist(),
            }
            for i, o in enumerate(fused.obstacles)
        ],
        "probe": {
            "index": fused.obstacles.index(probe),
            "a": torch.as_tensor(q["a"]).tolist(),
            "b": torch.as_tensor(q["b"]).tolist(),
            "radius": float(q["radius"]),
            "path": path,
        },
        "inputs": INPUTS,
        "outputs": OUTPUTS,
    }


def export_demo(
    out: str | Path,
    checkpoint: str | Path | None = None,
    *,
    iterations: int = 5,
    case: dict[str, Any] | None = None,
    scatter: str = "gather",
) -> tuple[Path, Path]:
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    params = dict(DEMO_CASE if case is None else case)
    problem = PROBLEMS["organ_probe"](params, torch.Generator().manual_seed(0), "cpu")
    fused = FusedStep.from_problem(problem, load_solver(checkpoint), iterations, scatter=scatter)
    model = export_onnx(fused, out / "organ.onnx")
    meta = out / "organ.json"
    meta.write_text(json.dumps(scene_json(problem, fused, params)))
    return model, meta


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    parser.add_argument("--checkpoint", help="Frontier learned-solver checkpoint (NeDO)")
    parser.add_argument("--out", default="web/model", help="output folder")
    parser.add_argument("--iterations", type=int, default=5, help="learned updates per step")
    parser.add_argument("--resolution", type=int, default=9, help="organ mesh resolution")
    parser.add_argument(
        "--scatter",
        choices=["gather", "index"],
        default="gather",
        help="gather: Gather and ReduceSum (every runtime); index: ScatterElements",
    )
    args = parser.parse_args(argv)
    case = dict(DEMO_CASE, resolution=args.resolution)
    model, meta = export_demo(
        args.out, args.checkpoint, iterations=args.iterations, case=case, scatter=args.scatter
    )
    print(f"wrote {model} ({model.stat().st_size // 1024} kB) and {meta}")


if __name__ == "__main__":
    main()
