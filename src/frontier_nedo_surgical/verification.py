# SPDX-License-Identifier: Apache-2.0
"""Verification of surgical cases: accuracy against a converged step, and contact safety.

:func:`verify_case` follows :func:`frontier.solvers.verify`: from every state of the learned
trajectory it solves the same step with the learned stepper, with a converged float64
reference and with L-BFGS at the same iteration budget. It adds what a surgical simulator
must show: the smallest signed distance of any contact point to its surface after every
step, the number of penetrating vertices, and the instrument-surface clearance.

The float64 L-BFGS reference of the SDK stalls on stiff rods (a guidewire's stretch is
1e5-1e8 times stiffer than its vertex mass): its tolerance is relative to the start residual,
so a stalled run looks converged. :func:`converged_step` adds damped Newton steps with a dense
Hessian (affordable below about 300 vertices) until the absolute residual stops falling.
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable
from typing import Any

import torch
from frontier.solvers import Fallback, State, Step, solve
from frontier.solvers.problem import precise
from frontier.solvers.run import Report, baseline, reference
from frontier.solvers.solver import Solver
from frontier.solvers.verify import quantiles
from frontier_nedo.contact import ObstacleContact
from frontier_nedo.problem import Problem

Stepper = Callable[[Problem, State], tuple[State, Report]]


def contact_distances(problem: Problem, x: torch.Tensor, t: float) -> torch.Tensor:
    """Signed distance of every contact vertex to its obstacles at time ``t`` (m)."""

    step = Step(State(x, torch.zeros_like(x), t), x, problem.dt, t)
    ctx = problem._context_at(step)
    out = [c.distances(x, ctx) for c in problem.terms if isinstance(c, ObstacleContact)]
    samples = [t_ for t_ in problem.terms if type(t_).__name__ == "SurfaceSampleContact"]
    out += [s.distances(x, ctx) for s in samples]  # type: ignore[attr-defined]
    return torch.cat(out) if out else x.new_zeros(0)


def converged_step(
    problem: Problem,
    state: State,
    *,
    newton_steps: int = 60,
    max_move: float = 1e-3,
    lbfgs_iterations: int = 2000,
    patience: int = 5,
) -> tuple[State, Report, float]:
    """The converged float64 step: SDK reference (L-BFGS), then damped dense Newton.

    Each Newton step solves ``(H + lambda I) dx = -g`` on the free unknowns, scales rows of
    ``dx`` to at most ``max_move`` (m) and halves it until the potential falls. The iterate
    with the smallest residual is kept; the polish stops after ``patience`` steps without a
    smaller residual. Lagged friction and polyline signed distances are not twice
    differentiable everywhere, so the residual does not reach round-off on every step.

    Returns the state, the report and the reference's own uncertainty in metres: the largest
    vertex move of one undamped Newton step from the returned point (the distance to the
    minimiser of the local quadratic model). Errors below it are not resolved.
    """
    t0 = time.perf_counter()
    ref, report = reference(problem, state, max_iter=lbfgs_iterations)
    st = State(
        precise(state.x), None if state.v is None else precise(state.v), state.t, state.index
    )
    step = problem.begin(st)
    problem.moved(step.start, step)
    x = ref.x.clone()
    problem.moved(x, step)
    free = problem.free
    g = problem.gradient(x, step)
    best_x, best_r = x, float(g.norm())
    trace = list(report.residuals)
    damping, stale = 0.0, 0
    for _ in range(newton_steps):
        if best_r == 0.0 or stale >= patience:
            break
        base = x.detach().clone()

        hess = _hessian(_restricted(problem, step, free, base), base[free].reshape(-1))
        scale = float(hess.diagonal().abs().max())
        lam = max(damping, 1e-12 * scale)
        try:
            dz = torch.linalg.solve(
                hess + lam * torch.eye(hess.shape[0], dtype=hess.dtype), -g[free].reshape(-1)
            )
        except RuntimeError:
            break
        dz = dz.reshape(-1, 3)
        dz = dz * (max_move / dz.norm(dim=-1).clamp_min(1e-30)).clamp_max(1.0)[:, None]
        e0 = float(problem.energy(x, step))
        trial = x
        for _ in range(30):
            trial = x.clone()
            trial[free] = base[free] + dz
            if float(problem.energy(trial, step)) <= e0:
                break
            dz = 0.5 * dz
        else:
            damping = max(10.0 * damping, 1e-6 * scale)
            stale += 1
            continue
        problem.moved(trial, step)
        x, g = trial, problem.gradient(trial, step)
        r = float(g.norm())
        trace.append(r)
        if r < 0.99 * best_r:
            best_x, best_r, stale = x, r, 0
        else:
            stale += 1
    uncertainty = _newton_distance(problem, step, best_x)
    out = problem.end(step, best_x)
    out.memory = None
    potential = float(problem.energy(best_x, step))
    return (
        out,
        Report(
            report.iterations,
            report.residual0,
            best_r,
            potential,
            time.perf_counter() - t0,
            0.0,
            0,
            trace,
        ),
        uncertainty,
    )


def _restricted(
    problem: Problem, step: Step, free: torch.Tensor, base: torch.Tensor
) -> Callable[[torch.Tensor], torch.Tensor]:
    """Energy as a function of the free coordinates only."""

    def energy(z: torch.Tensor) -> torch.Tensor:
        full = base.clone()
        full[free] = z.reshape(-1, 3)
        return problem.energy(full, step)

    return energy


def _hessian(fn: Callable[[torch.Tensor], torch.Tensor], z: torch.Tensor) -> torch.Tensor:
    with torch.enable_grad():
        return torch.func.hessian(fn)(z)


def _newton_distance(problem: Problem, step: Any, x: torch.Tensor) -> float:
    """Largest vertex move of one undamped Newton step from ``x`` (m)."""
    free = problem.free
    base = x.detach().clone()

    def energy_free(z: torch.Tensor) -> torch.Tensor:
        full = base.clone()
        full[free] = z.reshape(-1, 3)
        return problem.energy(full, step)

    hess = _hessian(energy_free, base[free].reshape(-1))
    g = problem.gradient(base, step)[free].reshape(-1)
    try:
        dz = torch.linalg.solve(hess, -g)
    except RuntimeError:
        return math.inf
    return float(dz.reshape(-1, 3).norm(dim=-1).max())


def learned_stepper(solver: Solver, iterations: int, fallback: Fallback | None = None) -> Stepper:
    return lambda p, s: solve(solver, p, s, iterations=iterations, fallback=fallback)


def _rms(a: torch.Tensor, b: torch.Tensor, free: torch.Tensor) -> float:
    d = (a.double() - b.double())[free]
    return float(d.square().sum(-1).mean().sqrt())


def _max(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a.double() - b.double()).norm(dim=-1).max())


def verify_case(
    problem: Problem,
    stepper: Stepper,
    *,
    iterations: int,
    steps: int | None = None,
    reference_every: int = 1,
    newton: bool = False,
    compare_baseline: bool = True,
    tolerance: float | None = None,
    signal_names: tuple[str, ...] = (),
) -> dict[str, Any]:
    """Step the learned trajectory and compare against the converged step.

    Every step records the residual ratio, wall time, whether the fallback ran, the smallest
    contact distance and the number of penetrating contact points. Every ``reference_every``
    steps it also records the RMS and largest position error against the converged step
    (:func:`converged_step` when ``newton``, else the SDK float64 reference) and against
    L-BFGS at ``iterations`` evaluations.
    """
    state = problem.initial()
    rows: list[dict[str, float]] = []
    free = problem.free
    for k in range(problem.steps if steps is None else steps):
        learned, report = stepper(problem, state)
        dist = contact_distances(problem, learned.x, learned.t)
        row: dict[str, float] = {
            "step": float(k + 1),
            "residual_ratio": report.ratio,
            "seconds": report.seconds,
            "fell_back": float(report.fell_back),
            "min_distance": float(dist.min()) if dist.numel() else math.inf,
            "penetrations": float((dist < 0).sum()) if dist.numel() else 0.0,
        }
        if signal_names:
            from frontier.solvers import Step

            sig = problem.signals(learned.x, Step(learned, learned.x, problem.dt, learned.t))
            row.update({n: sig[n] for n in signal_names if n in sig})
        if (k + 1) % reference_every == 0:
            uncertainty = math.nan
            if newton:
                ref, ref_report, uncertainty = converged_step(problem, state)
            else:
                ref, ref_report = reference(problem, state)
            row["reference_uncertainty"] = uncertainty
            row["error_rms"] = _rms(learned.x, ref.x, free)
            row["error_max"] = _max(learned.x, ref.x)
            row["reference_residual"] = ref_report.residual
            row["reference_ratio"] = ref_report.ratio
            if compare_baseline:
                base, base_report = baseline(problem, state, iterations=iterations)
                row["baseline_error_rms"] = _rms(base.x, ref.x, free)
                row["baseline_error_max"] = _max(base.x, ref.x)
                row["baseline_residual_ratio"] = base_report.ratio
                row["baseline_min_distance"] = float(
                    contact_distances(problem, base.x, base.t).min()
                )
        rows.append(row)
        if problem.diverged(learned.x):
            break
        state = learned

    def col(name: str) -> list[float]:
        return [r[name] for r in rows if name in r and not math.isnan(r[name])]

    summary: dict[str, Any] = {
        "steps": len(rows),
        "iterations": iterations,
        "residual_ratio": quantiles(col("residual_ratio")),
        "ms_per_step": 1000.0 * sum(col("seconds")) / max(len(rows), 1),
        "ms_per_step_median": 1000.0 * quantiles(col("seconds")).get("p50", math.nan),
        "fallback_fraction": sum(col("fell_back")) / max(len(rows), 1),
        "min_distance_m": min(col("min_distance"), default=math.inf),
        "penetrations_total": sum(col("penetrations")),
        "steps_with_penetration": sum(1 for r in rows if r["penetrations"] > 0),
    }
    if col("error_rms"):
        summary["error_rms_m"] = quantiles(col("error_rms"))
        summary["error_max_m"] = quantiles(col("error_max"))
        summary["reference_residual"] = quantiles(col("reference_residual"))
        summary["reference_ratio"] = quantiles(col("reference_ratio"))
        if col("reference_uncertainty"):
            summary["reference_uncertainty_m"] = quantiles(col("reference_uncertainty"))
    if col("baseline_error_rms"):
        summary["baseline_error_rms_m"] = quantiles(col("baseline_error_rms"))
        summary["baseline_residual_ratio"] = quantiles(col("baseline_residual_ratio"))
        summary["baseline_min_distance_m"] = min(col("baseline_min_distance"))
    if tolerance is not None and col("error_max"):
        summary["tolerance_m"] = tolerance
        summary["holds_fraction"] = sum(e <= tolerance for e in col("error_max")) / len(
            col("error_max")
        )
    return {"summary": summary, "steps": rows}


__all__ = [
    "Stepper",
    "contact_distances",
    "converged_step",
    "learned_stepper",
    "verify_case",
]
