# SPDX-License-Identifier: Apache-2.0
"""A guidewire with bending and twist, inserted through a curved vessel without penetration.

The wire is a framed discrete rod. Its centreline vertices carry stretch and bending, and one
*ghost* vertex per segment marks the material frame (Kugelstadt and Schoemer 2016, "Position
and orientation based Cosserat rods"). The frame of segment ``i`` is its unit tangent ``t``
and the part of ``ghost - midpoint`` normal to ``t``. All unknowns stay vertex positions, so
the learned solver, the SDK and the Newton reference treat the wire like any other body.

- Bending uses the curvature binormal against a rest curvature stored *in the material
  frame*. A pre-bent (J) tip therefore turns with the wire when the hub is rolled, which is
  how a clinician steers it.
- Twist is the angle between the frame of one segment, parallel-transported onto the next,
  and the next frame (Bergou et al. 2008). Its stiffness is ``G J``.
- The hub roll angle is the scalar input ``roll`` (rad). Insertion moves the two pinned hub
  vertices along the sheath axis: the deployed input ``pinned_offset_x`` (m).
- Contact with the lumen wall is the IPC log barrier (Li et al. 2020) on the gap between
  the wire surface and the wall. Every update, learned or classical, goes through
  :meth:`GuidewireProblem.limit_update`: the approach to the wall is limited to half the gap
  and the vertex may slide along the wall (a bound that is the same in every direction
  freezes a vertex that touches the wall). :func:`bounded_newton` is the float64 reference
  and the fallback of :func:`step_with_fallback`. Below 1 % of the barrier width the barrier
  continues as its second-order Taylor expansion, so the energy stays finite for line
  searches that do not limit their steps (the SDK's L-BFGS ``minimise``); those can end
  past the wall.
"""

from __future__ import annotations

import math
import time
from typing import Any

import torch
from frontier_nedo import Problem
from frontier_nedo.contact import Obstacle, ObstacleContact, frictional, smooth_norm
from frontier_nedo.energy import StepContext, safe_norm
from frontier_nedo.mesh import Body, Scene
from frontier_nedo.scenarios import device_of, pick
from frontier_nedo.shapes import resample_curve

from .scenarios import register

# -- vessel ---------------------------------------------------------------------------------


def arc(
    start: torch.Tensor, tangent: torch.Tensor, normal: torch.Tensor, radius: float, angle: float
) -> torch.Tensor:
    """Points of a circular arc that leaves ``start`` along ``tangent`` and turns toward
    ``normal`` (unit, normal to ``tangent``), 1 degree apart."""
    n = max(2, math.ceil(math.degrees(angle)))
    a = torch.linspace(0.0, angle, n + 1, dtype=torch.float64)[1:, None]
    return start + radius * (torch.sin(a) * tangent + (1 - torch.cos(a)) * normal)


def curved_vessel(
    sheath: float, radius_1: float, angle_1: float, radius_2: float, angle_2: float, tail: float
) -> torch.Tensor:
    """Centreline (m) of a straight sheath along +x ending at the origin, an arc in the x-y
    plane, a second arc out of that plane and a straight tail."""
    x, y, z = torch.eye(3, dtype=torch.float64)
    p = [torch.stack((-sheath * x, torch.zeros(3, dtype=torch.float64)))]
    a1 = arc(torch.zeros(3, dtype=torch.float64), x, y, radius_1, angle_1)
    p.append(a1)
    t1 = math.cos(angle_1) * x + math.sin(angle_1) * y
    a2 = arc(a1[-1], t1, z, radius_2, angle_2)
    p.append(a2)
    t2 = math.cos(angle_2) * t1 + math.sin(angle_2) * z
    p.append((a2[-1] + tail * t2)[None])
    return torch.cat(p).float()


# -- barrier contact ------------------------------------------------------------------------


def barrier(d: torch.Tensor, dhat: float) -> torch.Tensor:
    """IPC barrier ``-(d - dhat)^2 ln(d / dhat)`` for ``0 < d < dhat``, 0 beyond ``dhat``, and
    its second-order Taylor expansion at ``d0 = 0.01 dhat`` below ``d0`` (m^2)."""
    d0 = 0.01 * dhat
    dc = d.clamp(d0, dhat)
    inside = -(dc - dhat).square() * torch.log(dc / dhat)
    b0 = -((d0 - dhat) ** 2) * math.log(0.01)
    b1 = -2 * (d0 - dhat) * math.log(0.01) - (d0 - dhat) ** 2 / d0
    b2 = -2 * math.log(0.01) - 4 * (d0 - dhat) / d0 + (d0 - dhat) ** 2 / d0**2
    s = d - d0
    below = b0 + b1 * s + 0.5 * b2 * s.square()
    return torch.where(d < d0, below, torch.where(d < dhat, inside, torch.zeros_like(d)))


def cubic_barrier(d: torch.Tensor, dhat: float) -> torch.Tensor:
    """Cubic barrier ``(dhat - d)^3 / (3 dhat)`` for ``d < dhat``, 0 beyond (m^2; Ando 2024).
    Its stiffness ``2 (dhat - d) / dhat`` is at most 2 at ``d = 0``: finite, so the update
    limit, not the energy, keeps the gap positive."""
    return (dhat - d).clamp_min(0).pow(3) / (3 * dhat)


def cubic_slope(d: torch.Tensor, dhat: float) -> torch.Tensor:
    """``-d(cubic_barrier)/dd`` (m): ``(dhat - d)^2 / dhat``."""
    return (dhat - d).clamp_min(0).square() / dhat


def barrier_slope(d: torch.Tensor, dhat: float) -> torch.Tensor:
    """``-db/dd`` (m), the barrier's push per unit stiffness; 0 beyond ``dhat``."""
    d0 = 0.01 * dhat
    dc = d.clamp(d0, dhat)
    slope = 2 * (dc - dhat) * torch.log(dc / dhat) + (dc - dhat).square() / dc
    return torch.where(d < dhat, slope, torch.zeros_like(d))


class BarrierLumen(ObstacleContact):
    """IPC barrier between the surface of a rod of radius ``rod_radius`` and the inside of
    tube obstacles, with lagged smoothed Coulomb friction.

    ``distances`` are surface gaps (m): the tube's signed distance minus the rod radius. The
    solver's step bound uses them, so a bounded update never closes a gap.
    ``stiffness`` (N/m) multiplies the barrier; :func:`barrier_stiffness` sets it from a
    design force.
    """

    def __init__(
        self,
        obstacles: list[Obstacle],
        vertices: torch.Tensor,
        *,
        rod_radius: float,
        dhat: float,
        stiffness: float,
        friction: float = 0.0,
        friction_velocity: float = 1e-3,
        label: str = "lumen",
        kind: str = "log",
    ) -> None:
        super().__init__(
            obstacles,
            vertices,
            radius=dhat,
            stiffness=stiffness,
            friction=friction,
            friction_velocity=friction_velocity,
            label=label,
        )
        self.rod_radius, self.dhat = rod_radius, dhat
        if kind not in ("log", "cubic"):
            raise ValueError(f"barrier kind must be 'log' or 'cubic', not {kind!r}")
        self.kind = kind

    def _profile(self, d: torch.Tensor) -> torch.Tensor:
        return cubic_barrier(d, self.dhat) if self.kind == "cubic" else barrier(d, self.dhat)

    def _slope(self, d: torch.Tensor) -> torch.Tensor:
        return cubic_slope(d, self.dhat) if self.kind == "cubic" else barrier_slope(d, self.dhat)

    def distances(self, x: torch.Tensor, ctx: StepContext, previous: bool = False) -> torch.Tensor:
        return super().distances(x, ctx, previous) - self.rod_radius

    def _segments(
        self, i: int, dtype: torch.dtype, device: torch.device
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Start points, vectors and clamped squared lengths of obstacle ``i``'s centreline
        segments, built once per dtype and device."""
        cache = self.__dict__.setdefault("_segment_cache", {})
        key = (i, dtype, device)
        if key not in cache:
            line = torch.as_tensor(
                self.obstacles[i].params["centerline"], dtype=dtype, device=device
            )
            ab = line[1:] - line[:-1]
            cache[key] = (line[:-1], ab, (ab * ab).sum(-1).clamp_min(1e-30))
        return cache[key]

    def gap_normal(self, p: torch.Tensor, ctx: StepContext) -> tuple[torch.Tensor, torch.Tensor]:
        """Surface gap (m) of points ``p`` and the unit direction in which it grows (toward
        the tube axis), from the nearest point of the nearest tube centreline. Tensor
        operations only."""
        gaps, normals = [], []
        for i, o in enumerate(self.obstacles):
            q = p - o.offset(ctx)
            a, ab, ab2 = self._segments(i, p.dtype, p.device)
            ap = q[:, None, :] - a[None]
            s = ((ap * ab[None]).sum(-1) / ab2[None]).clamp(0, 1)
            off = ap - s[..., None] * ab[None]
            dist = safe_norm(off)
            k = dist.argmin(-1)
            r = off.gather(1, k[:, None, None].expand(-1, 1, 3)).squeeze(1)
            dmin = dist.gather(1, k[:, None]).squeeze(1)
            gaps.append(float(o.params["radius"]) - dmin - self.rod_radius)
            normals.append(-r / dmin.clamp_min(1e-12)[:, None])
        g = torch.stack(gaps)
        best = g.argmin(0)
        gap = g.gather(0, best[None]).squeeze(0)
        n = torch.stack(normals).gather(0, best[None, :, None].expand(1, -1, 3)).squeeze(0)
        return gap, n

    def normal_force(self, d: torch.Tensor) -> torch.Tensor:
        """Wall push per contact vertex (N) at gaps ``d``."""
        return self.k * self._slope(d)

    def lag(self, x: torch.Tensor, ctx: StepContext) -> None:
        if not frictional(self.mu) or not self.obstacles:
            return
        p = x[self.vertices].detach().requires_grad_(True)
        with torch.enable_grad():
            d = torch.stack([o.sdf(p, ctx) for o in self.obstacles]).min(0).values
            (n,) = torch.autograd.grad(d.sum(), p)
        gap = d.detach() - self.rod_radius
        ctx.lagged[f"{self.name}/load"] = self.normal_force(gap)
        ctx.lagged[f"{self.name}/normal"] = torch.nn.functional.normalize(n, dim=-1)
        ctx.lagged[f"{self.name}/motion"] = p.detach().new_zeros(p.shape)

    def energy(self, x: torch.Tensor, ctx: StepContext) -> torch.Tensor:
        d = self.distances(x, ctx)
        k = self.k * float(ctx.controls.get("contact_scale", 1.0))  # type: ignore[arg-type]
        e = k * self._profile(d).sum()
        load = ctx.lagged.get(f"{self.name}/load")
        if frictional(self.mu) and load is not None:
            n = ctx.lagged[f"{self.name}/normal"].to(x.dtype)
            u = x[self.vertices] - ctx.x_prev[self.vertices]
            ut = u - (u * n).sum(-1, keepdim=True) * n
            e = (
                e
                + (
                    self.mu * load.to(x.dtype) * smooth_norm(safe_norm(ut), self.v_eps * ctx.h)
                ).sum()
            )
        return e

    def forces(self, x: torch.Tensor, ctx: StepContext) -> torch.Tensor:
        """Normal wall force on each contact vertex (P, 3), N."""
        p = x[self.vertices].detach()
        with torch.enable_grad():
            q = p.clone().requires_grad_(True)
            d = torch.stack([o.sdf(q, ctx) for o in self.obstacles]).min(0).values
            (n,) = torch.autograd.grad(d.sum(), q)
        gap = d.detach() - self.rod_radius
        return self.normal_force(gap)[:, None] * torch.nn.functional.normalize(n, dim=-1)

    def fields(self, x: torch.Tensor, ctx: StepContext) -> dict[str, torch.Tensor]:
        out = x.new_zeros(x.shape[0])
        out[self.vertices] = self.normal_force(self.distances(x, ctx))
        return {"obstacle_contact_force": out}


def barrier_stiffness(force: float, dhat: float) -> float:
    """Stiffness (N/m) at which the barrier pushes with ``force`` (N) at a gap of
    ``0.1 dhat``."""
    return force / float(barrier_slope(torch.tensor(0.1 * dhat, dtype=torch.float64), dhat))


# -- framed rod -----------------------------------------------------------------------------


def _transport(u: torch.Tensor, t0: torch.Tensor, t1: torch.Tensor) -> torch.Tensor:
    """Parallel transport of ``u`` (normal to unit ``t0``) onto unit ``t1``: the rotation
    about ``t0 x t1`` that takes ``t0`` to ``t1`` (Rodrigues without normalising the axis)."""
    b = torch.linalg.cross(t0, t1)
    c = (t0 * t1).sum(-1, keepdim=True)
    return (
        c * u
        + torch.linalg.cross(b, u)
        + (b * u).sum(-1, keepdim=True) * b / (1 + c).clamp_min(1e-9)
    )


def _angle(a: torch.Tensor, b: torch.Tensor, axis: torch.Tensor) -> torch.Tensor:
    """Signed angle from ``a`` to ``b`` about ``axis`` (all (n, 3))."""
    s = (torch.linalg.cross(a, b) * axis).sum(-1)
    c = (a * b).sum(-1)
    return torch.atan2(s, c)


class FramedRod:
    """Stretch, material-frame bending and twist of a rod with ghost frame vertices.

    ``chain`` are the centreline vertices in order; ``ghosts[i]`` marks the frame of segment
    ``chain[i] - chain[i + 1]`` at distance ``arm`` from its midpoint. ``ea`` (N), ``ei``
    (N m^2) and ``gj`` (N m^2) are the axial, bending and torsional stiffnesses. Rest
    curvature and rest twist come from the rest positions, in the material frame.
    ``hub_roll`` reads control ``roll`` (rad): the frame of the first segment is held at that
    angle about the sheath axis ``hub_axis`` from ``hub_up`` by a torsional spring of
    stiffness ``gj / l``.
    """

    name = "framed_rod"

    def __init__(
        self,
        scene: Scene,
        chain: torch.Tensor,
        ghosts: torch.Tensor,
        *,
        ea: float,
        ei: float,
        gj: float,
        arm: float,
        hub_axis: tuple[float, float, float] = (1.0, 0.0, 0.0),
        hub_up: tuple[float, float, float] = (0.0, 0.0, 1.0),
    ) -> None:
        self.chain, self.ghosts = chain, ghosts
        self.ea, self.ei, self.gj, self.arm = ea, ei, gj, arm
        rest = scene.rest.double()
        self.length0 = self._edges(rest).norm(dim=-1)
        self.voronoi = 0.5 * (self.length0[:-1] + self.length0[1:])
        self.kappa0 = self._material_curvature(rest)
        self.twist0 = self._twist(rest)
        self.hub_axis = torch.tensor(hub_axis, dtype=torch.float64)
        self.hub_up = torch.tensor(hub_up, dtype=torch.float64)
        # a ghost holds its frame direction by springs as stiff as the twist it carries
        self.k_ghost = 4.0 * gj / (float(self.length0.mean()) * arm * arm)

    # geometry ------------------------------------------------------------------------------

    def _edges(self, x: torch.Tensor) -> torch.Tensor:
        return x[self.chain[1:]] - x[self.chain[:-1]]

    def _frames(
        self, x: torch.Tensor, e: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Unit tangents, frame directions and the ghost arm vectors per segment (``e``: the
        edges, when already computed)."""
        e = self._edges(x) if e is None else e
        t = e / safe_norm(e)[:, None]
        mid = 0.5 * (x[self.chain[1:]] + x[self.chain[:-1]])
        arm = x[self.ghosts] - mid
        u = arm - (arm * t).sum(-1, keepdim=True) * t
        return t, u / safe_norm(u)[:, None], arm

    def _bend_frames(
        self, x: torch.Tensor, geometry: tuple[torch.Tensor, ...] | None = None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Curvature binormal per interior vertex and the material axes it is read in (the
        mean of the two neighbouring frames, normal to the mean tangent). ``geometry``: the
        edges and ``_frames`` of ``x``, when already computed."""
        e, t, u, _ = self._geometry(x) if geometry is None else geometry
        e0, e1 = e[:-1], e[1:]
        denom = e0.norm(dim=-1) * e1.norm(dim=-1) + (e0 * e1).sum(-1)
        kb = 2.0 * torch.linalg.cross(e0, e1) / denom.clamp_min(1e-12)[:, None]
        tb = t[:-1] + t[1:]
        tb = tb / safe_norm(tb)[:, None]
        ub = _transport(u[:-1], t[:-1], tb) + _transport(u[1:], t[1:], tb)
        d1 = ub - (ub * tb).sum(-1, keepdim=True) * tb
        d1 = d1 / safe_norm(d1)[:, None]
        d2 = torch.linalg.cross(tb, d1)
        return kb, d1, d2

    def _material_curvature(self, x: torch.Tensor) -> torch.Tensor:
        kb, d1, d2 = self._bend_frames(x)
        return torch.stack(((kb * d1).sum(-1), (kb * d2).sum(-1)), -1)

    def _geometry(self, x: torch.Tensor) -> tuple[torch.Tensor, ...]:
        """Edges, then the tangents, frame directions and arms of ``_frames``."""
        e = self._edges(x)
        return (e, *self._frames(x, e))

    def _twist(
        self, x: torch.Tensor, geometry: tuple[torch.Tensor, ...] | None = None
    ) -> torch.Tensor:
        _, t, u, _ = self._geometry(x) if geometry is None else geometry
        moved = _transport(u[:-1], t[:-1], t[1:])
        return _angle(moved, u[1:], t[1:])

    # energy --------------------------------------------------------------------------------

    def _constants(self, x: torch.Tensor) -> tuple[torch.Tensor, ...]:
        """Rest lengths, Voronoi lengths, rest curvature, rest twist and the hub axes in
        ``x``'s dtype and device, converted once."""
        cache = self.__dict__.setdefault("_constant_cache", {})
        key = (x.dtype, x.device)
        if key not in cache:
            cache[key] = tuple(
                c.to(dtype=x.dtype, device=x.device)
                for c in (self.length0, self.voronoi, self.kappa0, self.twist0,
                          self.hub_axis, self.hub_up)
            )  # fmt: skip
        return cache[key]

    def energy(self, x: torch.Tensor, ctx: StepContext) -> torch.Tensor:
        dt = x.dtype
        l0, vor, k0, twist0, axis, up = self._constants(x)
        geometry = self._geometry(x)
        e, t, u, arm = geometry
        strain = e.norm(dim=-1) / l0 - 1.0
        total = 0.5 * self.ea * (l0 * strain.square()).sum()
        kb, d1, d2 = self._bend_frames(x, geometry)
        rest = k0[:, :1] * d1 + k0[:, 1:] * d2
        total = total + 0.5 * self.ei * ((kb - rest).square().sum(-1) / vor).sum()
        tw = self._twist(x, geometry) - twist0
        tw = torch.atan2(torch.sin(tw), torch.cos(tw))
        total = total + 0.5 * self.gj * (tw.square() / vor).sum()
        along = (arm * t).sum(-1)
        total = (
            total
            + 0.5 * self.k_ghost * (along.square() + (safe_norm(arm) - self.arm).square()).sum()
        )
        roll = torch.as_tensor(ctx.controls.get("roll", 0.0), dtype=dt, device=x.device)
        side = torch.linalg.cross(axis, up)
        target = torch.cos(roll) * up + torch.sin(roll) * side
        hub = _angle(target[None], u[:1], t[:1])
        total = total + 0.5 * self.gj / l0[0] * hub.square().sum()
        return total

    # measures ------------------------------------------------------------------------------

    def twist_angle(self, x: torch.Tensor) -> torch.Tensor:
        """Twist of each interior vertex from rest (rad)."""
        tw = self._twist(x) - self.twist0.to(x.dtype)
        return torch.atan2(torch.sin(tw), torch.cos(tw))

    def tip_frame(self, x: torch.Tensor) -> torch.Tensor:
        """Frame direction of the last segment (unit)."""
        return self._frames(x)[1][-1]

    def fields(self, x: torch.Tensor, ctx: StepContext) -> dict[str, torch.Tensor]:
        kb, _, _ = self._bend_frames(x)
        curv = x.new_zeros(x.shape[0])
        curv[self.chain[1:-1]] = safe_norm(kb) / self.voronoi.to(x.dtype)
        twist = x.new_zeros(x.shape[0])
        twist[self.chain[1:-1]] = self.twist_angle(x)
        return {"curvature": curv, "twist": twist}


# -- reference ------------------------------------------------------------------------------


def bounded_newton(
    problem: Problem, x: torch.Tensor, step: Any, *, tolerance: float, max_iter: int = 60
) -> tuple[torch.Tensor, int, list[float]]:
    """Newton's method with a dense Hessian, regularised until Cholesky succeeds, and an
    Armijo line search. Every step stays inside the lumen. Directions are tried in order,
    and the first that passes the line search is taken:

    1. the Newton direction through ``problem.limit_update`` (the approach to the wall is
       limited, sliding along it is free);
    2. the Newton direction scaled so that no vertex moves more than ``problem.bound``;
    3. the negative gradient, of the Newton step's length, through ``limit_update``.

    Limiting changes the direction, so (1) can stop descending; (2) and (3) always descend.
    Stops at ``|grad| <= tolerance`` or when no direction makes progress."""
    free = problem.free
    base = x.detach().clone()

    def assemble(v: torch.Tensor) -> torch.Tensor:
        y = base.clone()
        y[free] = v.view(-1, 3)
        return y

    def potential(v: torch.Tensor) -> torch.Tensor:
        return problem.energy(assemble(v), step)

    def grad(v: torch.Tensor) -> torch.Tensor:
        with torch.enable_grad():
            vr = v.detach().requires_grad_(True)
            (g,) = torch.autograd.grad(potential(vr), vr)
        return g

    v = base[free].reshape(-1).clone()
    g = grad(v)
    trace, used = [float(g.norm())], 0
    eye = torch.eye(v.numel(), dtype=v.dtype, device=v.device)
    while used < max_iter and trace[-1] > tolerance:
        used += 1
        with torch.enable_grad():
            h = torch.autograd.functional.hessian(potential, v, vectorize=True)
        assert isinstance(h, torch.Tensor)
        scale, lam, d = max(float(h.diagonal().abs().max()), 1e-30), 0.0, None
        while d is None:
            chol, info = torch.linalg.cholesky_ex(h + lam * eye)
            if int(info) == 0:
                d = torch.cholesky_solve(-g[:, None], chol)[:, 0]
            else:
                lam = max(1e-8 * scale, 10.0 * lam)
        x_now, e0 = assemble(v), float(potential(v))
        newton = torch.zeros_like(base)
        newton[free] = d.view(-1, 3)
        bound = problem.bound(x_now, step)
        scaled = newton
        if bound is not None:
            move = newton.norm(dim=-1).clamp_min(1e-30)
            scaled = newton * min(1.0, float((bound / move).min()))
        steepest = torch.zeros_like(base)
        steepest[free] = (-g * (d.norm() / g.norm().clamp_min(1e-30))).view(-1, 3)
        candidates = (
            problem.limit_update(x_now, newton, step)[0],
            scaled,
            problem.limit_update(x_now, steepest, step)[0],
        )
        taken = None
        for full in candidates:
            dc = full[free].reshape(-1)
            slope = float(g @ dc)
            if not slope < 0:
                continue
            a = 1.0
            while float(potential(v + a * dc)) > e0 + 1e-4 * a * slope and a > 1e-12:
                a *= 0.5
            if a > 1e-12:
                taken = a * dc
                break
        if taken is None:
            break
        v = v + taken
        problem.moved(assemble(v), step)
        g = grad(v)
        trace.append(float(g.norm()))
    return assemble(v), used, trace


def step_with_fallback(
    solver: Any,
    problem: Problem,
    state: Any,
    *,
    iterations: int,
    ratio: float = 0.05,
    newton_iterations: int = 8,
) -> tuple[Any, Any]:
    """One learned step (SDK ``solve``); when its residual ratio is above ``ratio``, at most
    ``newton_iterations`` of :func:`bounded_newton` from the learned iterate to that ratio.
    Both stay inside the lumen. Returns the SDK ``(State, Report)``; the report counts the
    Newton iterations as fallback iterations."""
    from frontier.solvers import solve
    from frontier.solvers.run import Report

    nxt, rep = solve(solver, problem, state, iterations=iterations)
    if rep.residual0 <= 0 or rep.residual <= ratio * rep.residual0:
        return nxt, rep
    t0 = time.perf_counter()
    step = problem.begin(state)
    problem.moved(nxt.x, step)
    x, used, trace = bounded_newton(
        problem, nxt.x, step, tolerance=ratio * rep.residual0, max_iter=newton_iterations
    )
    out = problem.end(step, x)
    out.memory = nxt.memory
    residual = float(problem.gradient(x, step).norm())
    return out, Report(
        rep.iterations,
        rep.residual0,
        residual,
        float(problem.energy(x, step)),
        rep.seconds + time.perf_counter() - t0,
        rep.truncated,
        used,
        rep.residuals + trace,
    )


class GuidewireProblem(Problem):
    """The guidewire problem. Its float64 reference is :func:`bounded_newton`. Besides the
    contact gap bound, one update moves a centreline vertex at most ``meta["max_move"]`` and
    a ghost vertex at most ``meta["max_ghost_move"]`` (m): a trust region that keeps the frame
    markers, which no contact bounds, from being thrown by an iterate.

    In the displacement form (``displacement: true``) the wire's own terms
    (:class:`FramedRod`, :class:`BarrierLumen`) read positions through the problem: this
    case's float32 floor is already below 1e-3 in positions (p90 3e-4 on the scoreboard)."""

    def _bound(self, x: torch.Tensor, ctx: StepContext) -> torch.Tensor:
        bound = super()._bound(x, ctx)
        caps = self.__dict__.get("_caps")
        if caps is None or caps.device != x.device:
            caps = x.new_full((x.shape[0],), float(self.meta["max_move"]))
            caps[self.meta["tags"]["ghosts"]] = float(self.meta["max_ghost_move"])
            self.__dict__["_caps"] = caps
        return torch.minimum(bound, caps.to(x.dtype))

    def bound(self, x: torch.Tensor, step: Any) -> torch.Tensor | None:
        return self._bound(x, self.context(step))

    # a vertex whose move is at most this fraction of its gap cannot end below a quarter of it
    # (the gap is 1-Lipschitz in position), so its halving checks are skipped; above
    # SKIP_GAP_MIN (m) only, where rounding cannot matter
    SKIP_MOVE_FRACTION = 0.5
    SKIP_GAP_MIN = 1e-6

    def _halvings(
        self,
        lumen: BarrierLumen,
        p: torch.Tensor,
        u: torch.Tensor,
        gap: torch.Tensor,
        ctx: StepContext,
        subset: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Per vertex, the scale (1, 1/2, 1/4 or 1/8) that halves the move while it ends below
        a quarter of the old gap, at most three times, and the gap at that scale.

        Halving by 2 is exact, so the gaps at all four scales come from one batched query and
        the result is the same as checking them one after another. With ``subset`` (not while
        exporting, whose graph needs fixed shapes) only vertices whose move could reach
        a quarter of the gap are queried; the others keep scale 1 and report their old gap,
        which is not short, exactly as the full query would decide."""
        scales = (1.0, 0.5, 0.25, 0.125)
        # an exported step (prepare_export) is traced by make_fx, which neither check below
        # sees; its graph needs the fixed-shape query
        exporting = self._export or torch.jit.is_tracing() or torch.onnx.is_in_onnx_export()
        if subset and not exporting:
            near = (safe_norm(u) > self.SKIP_MOVE_FRACTION * gap) | (gap <= self.SKIP_GAP_MIN)
            scale = u.new_ones(gap.shape)
            g_new = gap.clone()
            if bool(near.any()):
                idx = near.nonzero().squeeze(1)
                s_near, g_near = self._halvings(lumen, p[idx], u[idx], gap[idx], ctx, False)
                scale[idx], g_new[idx] = s_near, g_near
            return scale, g_new
        g_all, _ = lumen.gap_normal(torch.cat([p + c * u for c in scales]), ctx)
        g_all = g_all.view(len(scales), -1)
        short = g_all < 0.25 * gap[None]
        g_new = g_all[3]
        scale = u.new_full(gap.shape, scales[3])
        for i in (2, 1, 0):  # the largest scale that does not end short wins
            scale = torch.where(short[i], scale, scales[i])
            g_new = torch.where(short[i], g_new, g_all[i])
        return scale, g_new

    def limit_update(
        self, x: torch.Tensor, update: torch.Tensor, step: Any
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Bound only the approach to the wall, so a vertex at a small gap can still slide
        along it (the scalar clearance bound would freeze it).

        For each wall-contact vertex the component of the move toward the wall is limited
        to half the gap; the tangential part is free. A tangential move inside a curved tube
        still closes the gap (by about ``s^2 / 2r``), so the new gap is checked and the
        vertex's whole move halved, up to three times, while it ends below a quarter of the
        old gap; a vertex still short then gets the scalar bound (half its gap). Finally
        every vertex obeys the trust-region caps (``meta["max_move"]``,
        ``meta["max_ghost_move"]``)."""
        ctx = self.context(step)
        lumen = self.__dict__.get("_lumen")
        if lumen is None:
            lumen = next(t for t in self.terms if isinstance(t, BarrierLumen))
            self.__dict__["_lumen"] = lumen
        verts = lumen.vertices
        p = self.positions(x)[verts]  # the lumen reads positions (either form of x)
        gap, n = lumen.gap_normal(p, ctx)
        gap = gap.clamp_min(0)
        u0 = update[verts]
        un = (u0 * n).sum(-1)
        approach = (-un).clamp_min(0)
        allow = 0.5 * gap
        keep = torch.where(approach > allow, allow / approach.clamp_min(1e-30), 1.0)
        u = u0 - ((keep - 1.0) * approach)[:, None] * n
        scale, g_new = self._halvings(lumen, p, u, gap, ctx)
        u = u * scale[:, None]
        length = safe_norm(u)
        scalar = torch.where(length > allow, allow / length.clamp_min(1e-30), 1.0)
        u = torch.where((g_new < 0.25 * gap)[:, None], u * scalar[:, None], u)
        out = update.clone()
        out[verts] = u
        caps = x.new_full((x.shape[0],), float(self.meta["max_move"]))
        caps[self.meta["tags"]["ghosts"]] = float(self.meta["max_ghost_move"])
        length = safe_norm(out)
        cut = torch.where(
            length > caps.to(x.dtype), caps.to(x.dtype) / length.clamp_min(1e-30), 1.0
        )
        out = out * cut[:, None]
        factor = (safe_norm(out) / safe_norm(update).clamp_min(1e-30)).clamp_max(1.0)
        return out, torch.where(safe_norm(update) > 0, factor, torch.ones_like(factor))

    def end(self, step: Any, x: torch.Tensor) -> Any:
        """Quasi-static steps with a kinematic predictor: the velocity carried to the next
        step is the insertion speed of the hub along the vessel centreline at each vertex
        (the wire is pushed down the lumen), not ``(x - x_prev) / h``. A step's error
        therefore never turns into momentum, and the scaled mass does not drag the wire. The
        wire's own tangent would drive a J tip into the wall."""
        out = super().end(step, x)
        if out.v is None:
            return out
        chain, ghosts = self.meta["tags"]["centreline"], self.meta["tags"]["ghosts"]
        axis = torch.tensor(self.meta["hub_axis"], dtype=x.dtype, device=x.device)
        hub = int(self.meta["hub_index"])  # an int, so an exported step can trace the index
        speed = ((x[hub] - step.state.x[hub].to(x.dtype)) * axis).sum() / step.h
        line = torch.as_tensor(
            self.obstacles[0].params["centerline"], dtype=x.dtype, device=x.device
        )
        a, b = line[:-1], line[1:]
        ab = b - a
        p = self.positions(x)[chain]
        ap = p[:, None, :] - a[None]
        s = ((ap * ab[None]).sum(-1) / (ab * ab).sum(-1).clamp_min(1e-30)[None]).clamp(0, 1)
        nearest = safe_norm(ap - s[..., None] * ab[None]).argmin(-1)
        tv = ab[nearest] / safe_norm(ab[nearest])[:, None]
        v = torch.zeros_like(x)
        v[chain] = speed * tv
        v[ghosts] = 0.5 * speed * (tv[:-1] + tv[1:])
        out.v = v
        return out

    def converge(
        self, x: torch.Tensor, step: Any, *, max_iter: int, tolerance: float
    ) -> tuple[torch.Tensor, int, list[float]] | None:
        tol = min(tolerance, self.newton_tolerance)
        return bounded_newton(self, x, step, tolerance=tol, max_iter=min(max_iter, 60))


# -- scenario -------------------------------------------------------------------------------


def framed_wire(
    points: torch.Tensor, arm: float, up: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Centreline ``points`` plus one ghost per segment, ``arm`` from the segment midpoint
    along ``up`` parallel-transported down the chain. Returns all positions, chain indices,
    ghost indices and the message-passing segments (rod segments and ghost links)."""
    n = points.shape[0]
    e = points[1:] - points[:-1]
    t = e / e.norm(dim=-1, keepdim=True)
    u = up - (up @ t[0]) * t[0]
    us = [u / u.norm()]
    for i in range(1, n - 1):
        v = _transport(us[-1][None].double(), t[i - 1][None].double(), t[i][None].double())[0]
        us.append((v / v.norm()).float())
    mid = 0.5 * (points[1:] + points[:-1])
    ghosts = mid + arm * torch.stack(us)
    x = torch.cat((points, ghosts))
    chain = torch.arange(n)
    gidx = torch.arange(n, 2 * n - 1)
    rod = torch.stack((chain[:-1], chain[1:]), 1)
    links = torch.cat((torch.stack((gidx, chain[:-1]), 1), torch.stack((gidx, chain[1:]), 1)))
    return x, chain, gidx, torch.cat((rod, links))


@register(
    "guidewire_insertion",
    "A guidewire with bending and twist pushed and rolled through a curved vessel",
)
def guidewire_insertion(params: dict[str, Any], gen: torch.Generator) -> Problem:
    """A nitinol guidewire is pushed through a sheath into a vessel that bends twice (in and
    out of a plane) while its hub is rolled. The J-shaped tip turns with the roll.

    Defaults and ranges (SI): coronary vessel radius 1.5-2.5 mm (Dodge et al. 1992), first
    bend radius 15-30 mm over 50-90 degrees, second 10-25 mm over 30-70 degrees out of the
    plane. Wire diameter 0.36 mm (0.014 in, the common coronary size), nitinol
    E = 75 GPa, Poisson 0.33 (twist stiffness G J = E I / (1 + nu)), density 6450 kg/m^3.
    J tip: the last 6 mm bent by 0.3-0.8 rad.

    Insertion: 30-50 mm/s with a 0.2 s ramp, by translating the two hub vertices
    (deployed input ``pinned_offset_x``, m). Roll: ``roll_rate`` (rad/s, default 0-3)
    after 0.3 s (deployed input ``roll``, rad).

    Conditioning, stated: the solve uses ``EA = axial_ratio EI / l^2`` (default 20, 310 N,
    4 % of the physical 7.6 kN); the axial strain stays below 0.2 % at forces under 0.5 N.
    The vertex mass is scaled so that ``m / dt^2`` is ``mass_ratio`` (default 0.02) times the
    bending stiffness per vertex ``EI / l^3``: a wire pushed at centimetres per second has
    micro-newton inertial forces, and the scaled mass only regularises each implicit step.
    Gravity is divided by the same factor. Steps are quasi-static with a kinematic predictor
    (:meth:`GuidewireProblem.end`). The float64 reference is a Newton method whose
    line search never takes a vertex past 90 % of its gap (:func:`bounded_newton`).

    Contact: IPC barrier of width ``dhat`` (default 0.25 mm) on the gap between the wire
    surface and the wall, stiffness from ``contact_force`` (N at 0.1 dhat, default 0.05),
    friction 0.05-0.15. ``contact: cubic`` uses Ando's cubic barrier instead: width
    ``gap_ratio`` (default 2) times the wire radius, stiffness the vertex inertia plus the
    rod's own stiffness across it (``contact_stiffness_scale`` times it). Its stiffness is
    finite at zero gap, which conditions the step better; the update limit keeps the gap
    positive. Signals: tip position (mm), tip and total wall force (N), smallest
    gap (mm), hub roll and tip twist (rad), largest curvature (1/m), insertion (mm).
    """
    dev = device_of(params)
    r_vessel = pick(params, "vessel_radius", gen, 0.0015, 0.0025)
    bend_1 = pick(params, "bend_radius_1", gen, 0.015, 0.03)
    angle_1 = pick(params, "bend_angle_1", gen, 0.9, 1.6)
    bend_2 = pick(params, "bend_radius_2", gen, 0.01, 0.025)
    angle_2 = pick(params, "bend_angle_2", gen, 0.5, 1.2)
    line = curved_vessel(0.1, bend_1, angle_1, bend_2, angle_2, 0.03).to(dev)
    lumen_obstacle = Obstacle("vessel", "tube", {"centerline": line, "radius": r_vessel})

    diameter = pick(params, "diameter", gen, 3.6e-4, 3.6e-4)
    young = pick(params, "young", gen, 7.5e10, 7.5e10)
    poisson = 0.33
    density = pick(params, "density", gen, 6450.0, 6450.0)
    area, inertia = math.pi * diameter**2 / 4, math.pi * diameter**4 / 64
    ei = young * inertia
    gj = ei / (1 + poisson)
    spacing = pick(params, "spacing", gen, 0.002, 0.002)
    ea = float(params.get("axial_ratio", 20.0)) * ei / spacing**2

    length = pick(params, "length", gen, 0.08, 0.08)
    tip_len = 0.006
    tip_angle = pick(params, "tip_angle", gen, 0.3, 0.8)
    start = pick(params, "tip_start", gen, -0.012, -0.006)
    straight = resample_curve(
        torch.tensor([[start - length, 0.0, 0.0], [start - tip_len, 0.0, 0.0]]), spacing
    )
    k = max(2, round(tip_len / spacing))
    s = torch.arange(1, k + 1, dtype=torch.float32) * (tip_len / k)
    kappa = tip_angle / tip_len
    room = r_vessel - diameter / 2
    kappa = min(kappa, 2 * room / tip_len**2)  # the J tip fits the sheath
    bend = (
        torch.tensor([start - tip_len, 0.0, 0.0])
        + (torch.sin(kappa * s) / kappa)[:, None] * torch.tensor([1.0, 0.0, 0.0])
        + ((1 - torch.cos(kappa * s)) / kappa)[:, None] * torch.tensor([0.0, 0.0, 1.0])
    )
    centre = torch.cat((straight, bend))
    arm = spacing / 2
    x0, chain, ghosts, links = framed_wire(centre, arm, torch.tensor([0.0, 0.0, 1.0]))
    x0, chain, ghosts, links = x0.to(dev), chain.to(dev), ghosts.to(dev), links.to(dev)
    pinned = torch.zeros(x0.shape[0], dtype=torch.bool, device=dev)
    pinned[chain[:2]] = True
    body = Body("wire", x0, segments=links, pinned=pinned, density=density * area)
    scene = Scene([body])
    # scaled mass: m / dt^2 is ``mass_ratio`` times the bending stiffness per vertex EI / l^3
    dt = float(params.get("dt", 1.0 / 60.0))
    m_phys = density * area * spacing
    m_solve = float(params.get("mass_ratio", 0.02)) * ei / spacing**3 * dt * dt
    mass_scale = float(params.get("mass_scale", max(1.0, m_solve / m_phys)))
    mass = torch.full((x0.shape[0],), m_phys * mass_scale, device=dev)
    mass[ghosts] *= 0.25
    scene.mass = mass

    rod = FramedRod(scene, chain, ghosts, ea=ea, ei=ei, gj=gj, arm=arm)
    kind = str(params.get("contact", "log"))
    if kind == "cubic":
        # Ando 2024: the barrier is as stiff as what it pushes against, the inertia of the
        # vertex plus the rod's own stiffness across it (about 19 EI / l^3 per interior
        # vertex, measured from the Hessian), and as wide as a multiple of the wire radius
        dhat = float(params.get("gap_ratio", 2.0)) * diameter / 2
        stiffness = float(params.get("contact_stiffness_scale", 1.0)) * (
            float(mass[chain[2]]) / dt**2 + 19.0 * ei / spacing**3
        )
    else:
        dhat = float(params.get("dhat", 2.5e-4))
        stiffness = barrier_stiffness(float(params.get("contact_force", 0.2)), dhat)
    lumen = BarrierLumen(
        [lumen_obstacle],
        chain,
        rod_radius=diameter / 2,
        dhat=dhat,
        stiffness=stiffness,
        friction=pick(params, "friction", gen, 0.05, 0.15),
        kind=kind,
    )

    speed = pick(params, "speed", gen, 0.03, 0.05)
    roll_rate = pick(params, "roll_rate", gen, 0.0, 3.0)
    ramp = 0.2
    base = x0[pinned].clone()
    axis = torch.tensor([1.0, 0.0, 0.0], device=dev)

    def advance(t: float) -> float:
        return speed * (t * t / (2 * ramp) if t < ramp else t - ramp / 2)

    def roll(t: float) -> float:
        return roll_rate * max(0.0, t - 0.3)

    def targets(t: float) -> torch.Tensor:
        return base + advance(t) * axis

    def controls(t: float) -> dict[str, Any]:
        return {"roll": roll(t)}

    tip = int(chain[-1])
    tip_end = torch.arange(lumen.vertices.shape[0] - 3, lumen.vertices.shape[0], device=dev)

    hub = int(chain[0])
    hub_x0 = float(x0[hub, 0])

    # signals are tensor expressions only, so an exported step computes them too
    def tip_coord(i: int) -> Any:
        return lambda x, ctx: 1000.0 * x[tip, i]

    def tip_force(x: torch.Tensor, ctx: StepContext) -> torch.Tensor:
        return lumen.forces(x, ctx)[tip_end].norm(dim=-1).sum()

    def wall_force(x: torch.Tensor, ctx: StepContext) -> torch.Tensor:
        return lumen.forces(x, ctx).norm(dim=-1).sum()

    def gap(x: torch.Tensor, ctx: StepContext) -> torch.Tensor:
        return 1000.0 * lumen.distances(x, ctx).min()

    def tip_twist(x: torch.Tensor, ctx: StepContext) -> torch.Tensor:
        return rod.twist_angle(x).sum()

    def hub_roll(x: torch.Tensor, ctx: StepContext) -> torch.Tensor:
        return torch.as_tensor(ctx.controls.get("roll", 0.0), dtype=x.dtype, device=x.device)

    def curvature(x: torch.Tensor, ctx: StepContext) -> torch.Tensor:
        kb, _, _ = rod._bend_frames(x)
        return (safe_norm(kb) / rod.voronoi.to(x.dtype)).max()

    steps = int(params.get("steps", 90))
    # tensors, not floats, so an exported step can trace them (NeDO converts either)
    signals: dict[str, Any] = {
        "tip_x_mm": tip_coord(0),
        "tip_y_mm": tip_coord(1),
        "tip_z_mm": tip_coord(2),
        "tip_force_n": tip_force,
        "wall_force_n": wall_force,
        "min_gap_mm": gap,
        "tip_twist_rad": tip_twist,
        "hub_roll_rad": hub_roll,
        "max_curvature_1pm": curvature,
        "insertion_mm": lambda x, ctx: 1000.0 * (x[hub, 0] - hub_x0),
    }
    return GuidewireProblem(
        "guidewire_insertion",
        scene,
        [rod, lumen],
        dt=dt,
        steps=steps,
        gravity=(0.0, 0.0, -9.81 / mass_scale),
        pinned_targets=targets,
        controls=controls,
        obstacles=[lumen_obstacle],
        quasi_static=True,
        signal_fns=signals,
        meta={
            "domain": "surgical",
            "units": "SI",
            "rod_radius": diameter / 2,
            "max_move": float(params.get("max_move", 0.5e-3)),
            "max_ghost_move": 0.2 * arm,
            "hub_axis": (1.0, 0.0, 0.0),
            "hub_index": hub,
            "tags": {"centreline": chain, "ghosts": ghosts},
        },
    )
