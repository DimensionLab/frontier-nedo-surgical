# SPDX-License-Identifier: Apache-2.0
import importlib.util
import math

import pytest
import torch
from frontier.solvers import Fallback, registry, solve
from frontier.solvers.run import rollout
from frontier_nedo import NeDO, Problem

from frontier_nedo_surgical import PROBLEMS
from frontier_nedo_surgical.guidewire import BarrierLumen, FramedRod
from frontier_nedo_surgical.realtime import FusedStep, Scatter, export_onnx, step
from frontier_nedo_surgical.verification import (
    contact_distances,
    converged_step,
    learned_stepper,
    verify_case,
)

registry.register("frontier.problems", "surgical", PROBLEMS)

ORGAN = {
    "size": 0.055,
    "aspect_y": 0.7,
    "aspect_z": 0.45,
    "resolution": 5,
    "young": 5000,
    "poisson": 0.47,
    "ligament_stiffness": 20,
    "contact_force": 0.5,
    "probe_radius": 0.005,
    "probe_x": 0.1,
    "probe_y": 0.0,
    "probe_tilt": 0.2,
    "indent": 0.01,
    "sweep": 0.01,
    "friction": 0.2,
}
WIRE = {
    "device": "guidewire",
    "vessel_radius": 0.004,
    "branch_ratio": 0.75,
    "branch_angle": 0.6,
    "young": 7.5e10,
    "diameter": 4.6e-4,
    "density": 6500,
    "spacing": 0.004,
    "tip_start": 0.0,
    "tip_angle": 0.7,
    "tip_roll": 1.5708,
    "friction": 0.1,
    "contact_force": 0.5,
    "speed": 0.04,
    "mass_scale": 1000.0,
}


def solver(seed: int = 0) -> NeDO:
    torch.manual_seed(seed)
    s = NeDO()
    # a non-trivial (untrained) direction head, so the update is not zero
    head = s.net.direction_head[-1]
    assert isinstance(head, torch.nn.Linear)
    torch.nn.init.normal_(head.weight, std=0.1)
    return s.eval()


def build(name: str, params: dict, gen: torch.Generator | None = None) -> Problem:
    problem = registry.build_problem(name, params, gen)
    assert isinstance(problem, Problem)
    return problem


def organ(**over):
    return build("surgical/organ_probe", {**ORGAN, **over})


def advanced(problem, steps: int):
    s = solver()
    state = problem.initial()
    for _ in range(steps):
        state, _ = solve(s, problem, state, iterations=3, fallback=Fallback(0.05, 100))
    return state


@pytest.mark.parametrize("name", ["organ_probe", "organ_grasp", "vessel_wire", "suture_close"])
def test_every_scenario_builds_and_steps(name: str) -> None:
    gen = torch.Generator().manual_seed(3)
    params = {"steps": 2}
    if name.startswith("organ"):
        params["resolution"] = 5
    problem = build(f"surgical/{name}", params, gen)
    assert problem.meta["scenario"] == name
    traj = rollout(problem, lambda p, s: solve(solver(), p, s, iterations=2))
    assert not traj.diverged
    assert len(traj.positions) == 3
    assert all(math.isfinite(v) for v in traj.signals[-1].values())


def test_mass_scale_keeps_the_weight_physical() -> None:
    one = build("surgical/vessel_wire", {**WIRE, "mass_scale": 1.0})
    big = build("surgical/vessel_wire", WIRE)
    weight = lambda p: p.scene.mass.sum() * torch.tensor(p.gravity)  # noqa: E731
    assert torch.allclose(weight(one), weight(big), rtol=1e-5)
    assert big.quasi_static and not one.quasi_static


@pytest.mark.parametrize("mode", ["gather", "index"])
def test_scatter_modes_sum_like_index_add(mode: str) -> None:
    index = torch.tensor([0, 2, 2, 4, 0, 0])
    values = torch.randn(6, 3)
    expected = torch.zeros(5, 3).index_add(0, index, values)
    assert torch.allclose(Scatter(index, 5, mode)(values), expected, atol=1e-6)


def test_closed_form_gradient_matches_autograd() -> None:
    problem = organ()
    state = advanced(problem, 24)  # probe pressed in: contact and friction active
    sdk = problem.begin(state)
    problem.moved(sdk.start, sdk)
    fused = FusedStep.from_problem(problem, solver(), 1)
    x = sdk.start + 2e-4 * torch.randn_like(sdk.start)
    offsets = fused.offsets_at(problem, state.t + problem.dt)
    lagged = fused.lag(sdk.start.float(), offsets, fused.offsets_at(problem, state.t))
    g = fused.gradient(x.float(), state.x.float(), sdk.data["ctx"].y.float(), offsets, lagged)
    expected = problem.gradient(x, sdk)
    assert float((g - expected).norm() / expected.norm()) < 1e-4


def test_fused_step_matches_the_sdk_step() -> None:
    problem = organ()
    state = advanced(problem, 20)
    s = solver()
    a, ra = solve(s, problem, state, iterations=4)
    b, rb = step(FusedStep.from_problem(problem, s, 4), problem, state)
    assert float((a.x - b.x).norm(dim=-1).max()) < 1e-6
    assert rb.ratio == pytest.approx(ra.ratio, rel=1e-3)


def test_fused_step_hands_over_to_the_sdk_fallback() -> None:
    problem = organ()
    state = advanced(problem, 10)
    fused = FusedStep.from_problem(problem, solver(), 2)
    _, plain = step(fused, problem, state)
    nxt, report = step(fused, problem, state, fallback=Fallback(ratio=1e-3, iterations=200))
    assert report.fell_back and report.ratio < plain.ratio
    assert float(contact_distances(problem, nxt.x, nxt.t).min()) > 0


@pytest.mark.skipif(importlib.util.find_spec("onnxruntime") is None, reason="needs onnxruntime")
def test_onnx_step_matches_torch(tmp_path) -> None:
    from frontier_nedo_surgical.realtime import OnnxRunner

    problem = organ()
    state = advanced(problem, 12)
    fused = FusedStep.from_problem(problem, solver(), 3)
    path = export_onnx(fused, tmp_path / "organ.onnx")
    a, _ = step(fused, problem, state)
    b, _ = step(fused, problem, state, runner=OnnxRunner(path, threads=1))
    assert float((a.x - b.x).norm(dim=-1).max()) < 1e-6


def test_converged_step_beats_lbfgs_on_the_wire() -> None:
    problem = build("surgical/vessel_wire", {**WIRE, "steps": 3})
    state = problem.initial()
    ref, report, uncertainty = converged_step(problem, state, lbfgs_iterations=200)
    assert report.residual < report.residual0 * 1e-3
    assert math.isfinite(uncertainty) and uncertainty < 1e-3
    assert ref.x.dtype == torch.float64


def test_verify_case_reports_errors_and_clearance() -> None:
    problem = organ(steps=4)
    out = verify_case(
        problem,
        learned_stepper(solver(), 3, Fallback(0.05, 100)),
        iterations=3,
        reference_every=2,
        signal_names=("instrument_force_n",),
    )
    summary = out["summary"]
    assert summary["steps"] == 4
    assert summary["penetrations_total"] == 0 and summary["min_distance_m"] > 0
    assert summary["error_rms_m"]["max"] >= 0
    assert "baseline_error_rms_m" in summary
    assert "instrument_force_n" in out["steps"][0]


# -- guidewire ------------------------------------------------------------------------------

GUIDE = {"steps": 4, "roll_rate": 2.0, "tip_angle": 0.6, "friction": 0.1}


def test_barrier_is_smooth_and_positive_inside() -> None:
    from frontier_nedo_surgical.guidewire import barrier, barrier_slope

    dhat = 2.5e-4
    d = torch.linspace(-1e-5, 4e-4, 4001, dtype=torch.float64)
    b = barrier(d, dhat)
    assert bool((b >= 0).all()) and float(b[d >= dhat].abs().max()) == 0.0
    assert bool((torch.diff(b[d < dhat]) < 0).all())  # pushes out everywhere inside
    for join in (0.01 * dhat, dhat):  # value and slope continuous at both joins
        z = torch.tensor([join - 1e-12, join + 1e-12], dtype=torch.float64).requires_grad_(True)
        v = barrier(z, dhat)
        (g,) = torch.autograd.grad(v.sum(), z)
        v, g = v.detach(), g.detach()
        assert abs(float(v[0] - v[1])) <= 4e-12 * float(g.abs().max()) + 1e-30
        assert abs(float(g[0] - g[1])) <= 1e-5 * float(g.abs().max()) + 1e-15
    assert torch.allclose(barrier_slope(d[d > 0], dhat), barrier_slope(d[d > 0], dhat).clamp_min(0))


def test_framed_rod_gradient_matches_finite_differences() -> None:
    problem = build("surgical/guidewire_insertion", GUIDE, torch.Generator().manual_seed(1))
    state = problem.initial()
    step = problem.begin(state)
    x = step.start.double() + 1e-4 * torch.randn(step.start.shape, dtype=torch.float64)
    ctx = problem.context(step)
    rod = problem.terms[0]
    xr = x.clone().requires_grad_(True)
    (g,) = torch.autograd.grad(rod.energy(xr, ctx), xr)
    d = torch.randn_like(x) * 1e-7
    fd = float(rod.energy(x + d, ctx) - rod.energy(x - d, ctx)) / 2
    assert abs(fd - float((g * d).sum())) < 1e-4 * abs(fd) + 1e-14


def _sequential_limit(problem, x, update, step):
    """The wall-approach limit as it read before the halving checks were batched."""
    from frontier_nedo.energy import safe_norm

    ctx = problem.context(step)
    lumen = next(t for t in problem.terms if isinstance(t, BarrierLumen))
    verts = lumen.vertices
    p = problem.positions(x)[verts]
    gap, n = lumen.gap_normal(p, ctx)
    gap = gap.clamp_min(0)
    u0 = update[verts]
    approach = (-(u0 * n).sum(-1)).clamp_min(0)
    allow = 0.5 * gap
    keep = torch.where(approach > allow, allow / approach.clamp_min(1e-30), 1.0)
    u = u0 - ((keep - 1.0) * approach)[:, None] * n
    for _ in range(3):
        g_new, _ = lumen.gap_normal(p + u, ctx)
        u = torch.where((g_new < 0.25 * gap)[:, None], 0.5 * u, u)
    g_new, _ = lumen.gap_normal(p + u, ctx)
    length = safe_norm(u)
    scalar = torch.where(length > allow, allow / length.clamp_min(1e-30), 1.0)
    return torch.where((g_new < 0.25 * gap)[:, None], u * scalar[:, None], u)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_batched_wall_limit_matches_the_sequential_one(dtype) -> None:
    problem = build("surgical/guidewire_insertion", GUIDE, torch.Generator().manual_seed(1))
    step = problem.begin(problem.initial())
    x = step.start.to(dtype)
    problem.moved(x, step)
    verts = next(t for t in problem.terms if isinstance(t, BarrierLumen)).vertices
    from frontier_nedo.energy import safe_norm

    gen = torch.Generator().manual_seed(3)
    for scale in (1e-5, 1e-4, 1e-3, 4e-3):  # from free moves to moves into the wall
        update = scale * torch.randn(x.shape, generator=gen, dtype=torch.float64).to(dtype)
        out, _ = problem.limit_update(x, update, step)
        expected = _sequential_limit(problem, x, update, step)
        caps = out.new_full((x.shape[0],), float(problem.meta["max_move"]))
        caps[problem.meta["tags"]["ghosts"]] = float(problem.meta["max_ghost_move"])
        mid = update.clone()
        mid[verts] = expected
        length = safe_norm(mid)
        mid = mid * torch.where(length > caps, caps / length.clamp_min(1e-30), 1.0)[:, None]
        assert torch.equal(out[verts], mid[verts])


def _rod_energy_recomputing_frames(rod, x, ctx):
    """FramedRod.energy as it read before the frames were shared: every piece recomputes
    the edges and frames, and the constants are converted on each call."""
    from frontier_nedo.energy import safe_norm

    from frontier_nedo_surgical.guidewire import _angle

    dt = x.dtype
    l0, vor = rod.length0.to(dt), rod.voronoi.to(dt)
    e = rod._edges(x)
    total = 0.5 * rod.ea * (l0 * (e.norm(dim=-1) / l0 - 1.0).square()).sum()
    kb, d1, d2 = rod._bend_frames(x)
    k0 = rod.kappa0.to(dt)
    rest = k0[:, :1] * d1 + k0[:, 1:] * d2
    total = total + 0.5 * rod.ei * ((kb - rest).square().sum(-1) / vor).sum()
    tw = rod._twist(x) - rod.twist0.to(dt)
    tw = torch.atan2(torch.sin(tw), torch.cos(tw))
    total = total + 0.5 * rod.gj * (tw.square() / vor).sum()
    t, u, arm = rod._frames(x)
    along = (arm * t).sum(-1)
    total = total + 0.5 * rod.k_ghost * (along.square() + (safe_norm(arm) - rod.arm).square()).sum()
    roll = torch.as_tensor(ctx.controls.get("roll", 0.0), dtype=dt)
    axis, up = rod.hub_axis.to(x), rod.hub_up.to(x)
    side = torch.linalg.cross(axis, up)
    target = torch.cos(roll) * up + torch.sin(roll) * side
    hub = _angle(target[None], u[:1], t[:1])
    return total + 0.5 * rod.gj / l0[0] * hub.square().sum()


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_shared_rod_frames_match_recomputed_ones(dtype) -> None:
    problem = build(
        "surgical/guidewire_insertion", {**GUIDE, "tip_roll": 0.4}, torch.Generator().manual_seed(1)
    )
    step = problem.begin(problem.initial())
    ctx = problem.context(step)
    rod = next(t for t in problem.terms if isinstance(t, FramedRod))
    gen = torch.Generator().manual_seed(5)
    x0 = step.start.double()
    for _ in range(3):
        x = (x0 + 2e-4 * torch.randn(x0.shape, generator=gen, dtype=torch.float64)).to(dtype)
        xa, xb = x.clone().requires_grad_(True), x.clone().requires_grad_(True)
        ea, eb = rod.energy(xa, ctx), _rod_energy_recomputing_frames(rod, xb, ctx)
        (ga,) = torch.autograd.grad(ea, xa)
        (gb,) = torch.autograd.grad(eb, xb)
        assert torch.equal(ea.detach(), eb.detach())
        tol = 1e-12 if dtype == torch.float64 else 1e-5
        assert float((ga - gb).norm()) <= tol * float(gb.norm())


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_wall_limit_skips_far_vertices_without_changing_the_result(dtype) -> None:
    from frontier_nedo.energy import safe_norm

    problem = build("surgical/guidewire_insertion", GUIDE, torch.Generator().manual_seed(1))
    step = problem.begin(problem.initial())
    x = step.start.to(dtype)
    problem.moved(x, step)
    lumen = next(t for t in problem.terms if isinstance(t, BarrierLumen))
    gap, _ = lumen.gap_normal(problem.positions(x)[lumen.vertices], problem.context(step))
    full = type(problem)._halvings
    gen = torch.Generator().manual_seed(7)
    mixed = False
    for scale in (1e-5, 1e-4, 5e-4, 1e-3, 4e-3):
        update = scale * torch.randn(x.shape, generator=gen, dtype=torch.float64).to(dtype)
        moves = safe_norm(update[lumen.vertices])
        near = moves > problem.SKIP_MOVE_FRACTION * gap.clamp_min(0)
        mixed = mixed or bool(near.any() and not near.all())
        fast, f_fast = problem.limit_update(x, update, step)
        problem._halvings = lambda *a, **k: full(problem, *a, **{**k, "subset": False})
        try:
            slow, f_slow = problem.limit_update(x, update, step)
        finally:
            del problem._halvings
        assert torch.equal(fast, slow)
        assert torch.equal(f_fast, f_slow)
    assert mixed  # some updates exercised both the skipped and the queried vertices


def test_rolling_the_hub_turns_the_tip() -> None:
    from frontier.solvers.run import reference

    def tip_frame(roll_rate: float) -> torch.Tensor:
        p = build(
            "surgical/guidewire_insertion",
            {**GUIDE, "roll_rate": roll_rate, "steps": 30, "speed": 0.0},
            torch.Generator().manual_seed(2),
        )
        st = p.initial()
        for _ in range(30):
            st, _ = reference(p, st)
        rod = p.terms[0]
        assert isinstance(rod, FramedRod)
        return rod.tip_frame(st.x.double())

    still, rolled = tip_frame(0.0), tip_frame(6.0)
    angle = math.acos(max(-1.0, min(1.0, float((still * rolled).sum()))))
    assert angle > 0.5  # 6 rad/s for 0.2 s: the tip frame turns with the hub


def test_cubic_barrier_is_smooth_with_bounded_stiffness() -> None:
    from frontier_nedo_surgical.guidewire import cubic_barrier, cubic_slope

    dhat = 3.6e-4
    d = torch.linspace(-0.1 * dhat, 1.5 * dhat, 801, dtype=torch.float64, requires_grad=True)
    b = cubic_barrier(d, dhat)
    (g,) = torch.autograd.grad(b.sum(), d, create_graph=True)
    (h,) = torch.autograd.grad(g.sum(), d)
    assert torch.allclose(-g, cubic_slope(d, dhat), atol=1e-15)
    assert float(b[d >= dhat].abs().max()) == 0.0  # no force beyond the barrier width
    assert float(b[d < dhat].min()) > 0
    # stiffness at most 2 at d >= 0 (the update limit keeps gaps positive): finite, well scaled
    assert float(h[d >= 0].max()) <= 2.0 + 1e-9


def test_cubic_barrier_reference_stays_inside_the_lumen() -> None:
    from frontier.solvers.run import reference

    params = {**GUIDE, "steps": 20, "speed": 0.08, "contact": "cubic"}
    problem = build("surgical/guidewire_insertion", params)
    lumen = problem.terms[1]
    assert isinstance(lumen, BarrierLumen) and lumen.kind == "cubic"
    st = problem.initial()
    for _ in range(20):
        st, rep = reference(problem, st)
        ctx = problem._context_at(problem.begin(st))
        assert float(lumen.distances(st.x, ctx).min()) > 0
        assert rep.residual < 1e-6


def test_guidewire_reference_stays_inside_the_lumen() -> None:
    from frontier.solvers.run import reference

    problem = build("surgical/guidewire_insertion", {**GUIDE, "steps": 20, "speed": 0.08})
    st = problem.initial()
    lumen = problem.terms[1]
    assert isinstance(lumen, BarrierLumen)
    for _ in range(20):
        st, rep = reference(problem, st)
        ctx = problem._context_at(problem.begin(st))
        assert float(lumen.distances(st.x, ctx).min()) > 0
        assert rep.residual < 1e-6


def test_guidewire_step_exports_with_parity(tmp_path) -> None:
    # the deployed step is traced (make_fx) after prepare_export: the wall limit must take its
    # fixed-shape query there, not the data-dependent subset
    pytest.importorskip("onnxruntime")
    deploy = pytest.importorskip("frontier_deploy.learned_solver")
    import json

    deploy.export_solver(
        solver(), "surgical/guidewire_insertion", GUIDE, tmp_path, iterations=3,
        fallback_iterations=5, verify_steps=2, fields=False,
    )  # fmt: skip
    ver = json.loads((tmp_path / "manifest.json").read_text())["verification"]
    assert ver["step_parity"]["passed"], ver["step_parity"]


# the configuration's evaluation case (configs/surgical-guidewire.yaml)
GUIDE_EVAL = {"roll_rate": 2.0, "vessel_radius": 0.002, "bend_radius_1": 0.02,
              "bend_angle_1": 1.2, "bend_radius_2": 0.015, "bend_angle_2": 0.8,
              "tip_angle": 0.6, "tip_start": -0.01, "speed": 0.04, "friction": 0.1}  # fmt: skip


def test_shipped_guidewire_model_loads_without_pickle() -> None:
    from frontier_nedo_surgical.learned import GUIDEWIRE_ITERATIONS, guidewire_solver, shipped_card

    card = shipped_card()
    assert card["scenario"] == "surgical/guidewire_insertion"
    assert card["iterations"] == GUIDEWIRE_ITERATIONS
    solver = guidewire_solver()
    assert solver.config()["pool"] is True and solver.config()["width"] == 89


def test_shipped_guidewire_model_exports_and_converges(tmp_path) -> None:
    # the deployed bundle, no fallback: ONNX step parity with PyTorch, and the learned step
    # alone takes the residual below 1e-2 of its start at the shipped budget
    pytest.importorskip("onnxruntime")
    deploy = pytest.importorskip("frontier_deploy.learned_solver")
    import json

    from frontier_nedo_surgical.learned import GUIDEWIRE_ITERATIONS, guidewire_solver

    deploy.export_solver(
        guidewire_solver(), "surgical/guidewire_insertion", GUIDE_EVAL | {"steps": 30},
        tmp_path, iterations=GUIDEWIRE_ITERATIONS, fallback_iterations=5, verify_steps=12,
        fields=False,
    )  # fmt: skip
    ver = json.loads((tmp_path / "manifest.json").read_text())["verification"]
    assert ver["step_parity"]["passed"], ver["step_parity"]
    # the bundle run on the case's insertion and roll schedule (the verification's own ratio
    # holds the inputs at their start values, where the residual is round-off)
    from frontier_deploy.solver_runner import StepRunner

    runner = StepRunner(tmp_path)
    ratios = [runner.step()["residual_ratio"] for _ in range(12)]
    assert sorted(ratios)[len(ratios) // 2] <= 1e-2, ratios
    assert max(ratios) <= 5e-2, ratios
