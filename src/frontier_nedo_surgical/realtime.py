# SPDX-License-Identifier: Apache-2.0
"""Real-time soft-tissue step: the NeDO time step of one fixed mesh as one fused graph.

The SDK's :func:`frontier.solvers.solve` runs each iteration from Python and gets the energy
gradient by autograd: hundreds of small operations per iteration. Here one
:class:`FusedStep` module does a whole time step for one mesh: the inertial target, the safe
first iterate, ``iterations`` learned updates with the step bound, and the residuals. The
gradient of every term is written out in closed form, so there is no autograd and nothing
that ONNX cannot express. The same module

- runs in PyTorch on a workstation CPU or GPU,
- exports to ONNX (:func:`export_onnx`) and runs in onnxruntime on CPU, or in the browser with
  onnxruntime-web on WebGPU. Sums over mesh cells are gathers from padded tables, which every
  execution provider runs fast (see :class:`Scatter`).

:func:`step` wraps it as an SDK stepper: it returns the next :class:`~frontier.solvers.State`
and a :class:`~frontier.solvers.run.Report`, and hands the step to the classical solver
with the SDK :class:`~frontier.solvers.Fallback` rule when the learned step did not reduce
the residual enough or left a contact vertex past a surface.

Supported terms (the ``surgical/organ_probe`` problem): inertia, stable Neo-Hookean
tetrahedra, anchor springs, vertex contact with planes and capsules (cubic penalty, lagged
friction) and surface-sample contact with capsules. :meth:`FusedStep.from_problem` refuses
any other term.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import torch
from frontier.solvers import Fallback, State
from frontier.solvers.run import Report, minimise
from frontier_nedo import NeDO
from frontier_nedo.constraints import SurfaceSampleContact
from frontier_nedo.contact import Obstacle, ObstacleContact
from frontier_nedo.energy import SolidHyperelastic, Springs
from frontier_nedo.network import MAX_LOG_SCALE, MIN_LOG_SCALE, History, LearnedOptimizer
from frontier_nedo.problem import GAMMA, Problem
from torch import nn

FAR = 1e9  # bound of a vertex without contact (m)
INPUTS = ["x", "v", "history_gradient", "history_update", "log_scale", "offsets", "offsets_prev"]
OUTPUTS = [
    "x_next",
    "v_next",
    "history_gradient_next",
    "history_update_next",
    "log_scale_next",
    "residual0",
    "residual",
    "min_distance",
]


def _soft_clip(value: torch.Tensor, limit: float = 10.0) -> torch.Tensor:
    return limit * torch.tanh(value / limit)


def _rows(x: torch.Tensor) -> torch.Tensor:
    return torch.sqrt((x * x).sum(-1) + 1e-30)


class Scatter(nn.Module):
    """Sum of ``values (M, C)`` into ``count`` rows by ``index (M,)``.

    ``gather`` (default): every row reads its entries from a padded table and sums them
    (Gather and ReduceSum in ONNX: fast on every execution provider, WebGPU included).
    ``index``: ``scatter_add`` (ScatterElements with ``add`` in ONNX)."""

    def __init__(self, index: torch.Tensor, count: int, mode: str = "gather") -> None:
        super().__init__()
        if mode not in ("gather", "index"):
            raise ValueError(f"scatter mode must be gather or index, not {mode!r}")
        index = index.long().cpu().clone()
        self.count, self.mode, self.size = count, mode, int(index.numel())
        self.register_buffer("index", index, persistent=False)
        order = torch.argsort(index, stable=True)
        degree = torch.bincount(index, minlength=count)
        width = max(int(degree.max()) if degree.numel() else 0, 1)
        start = torch.cat((degree.new_zeros(1), degree.cumsum(0)[:-1]))
        slot = torch.arange(index.numel()) - start[index[order]]
        table = torch.full((count, width), index.numel(), dtype=torch.long)  # pad: a zero row
        table[index[order], slot] = order
        self.register_buffer("table", table, persistent=False)

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        if self.mode == "index":
            out = values.new_zeros((self.count, values.shape[1]))
            index = cast(torch.Tensor, self.index)[:, None].expand(-1, values.shape[1])
            return out.scatter_add(0, index, values)
        padded = torch.cat((values, values.new_zeros((1, values.shape[1]))))
        return padded[cast(torch.Tensor, self.table)].sum(1)


@dataclass
class _Contact:
    """One vertex contact term: obstacle indices, vertex set, penalty and friction."""

    obstacles: list[int]
    vertices: torch.Tensor
    radius: float
    stiffness: float
    friction: float
    friction_velocity: float


class FusedStep(nn.Module):
    """One implicit-Euler step of a fixed tetrahedral mesh with ``iterations`` NeDO updates.

    Inputs (float32): ``x``, ``v`` (V, 3); ``history_gradient``, ``history_update`` (V, 3) and
    ``log_scale`` (1,), the solver memory; ``offsets``, ``offsets_prev`` (O, 3), the
    translation of every obstacle at the end and at the start of the step. Outputs: the next
    state and memory, the residual ``|grad G|`` at the first and the last iterate, and the
    smallest signed distance of any contact vertex or surface sample to its obstacles.
    """

    def __init__(
        self,
        problem: Problem,
        network: LearnedOptimizer,
        iterations: int,
        *,
        scatter: str = "gather",
    ) -> None:
        super().__init__()
        if network.history != 1 or network.depth != 1:
            raise ValueError("the fused step supports NeDO with history 1 and depth 1")
        if len(problem.scene.bodies) != 1:
            raise ValueError("the fused step supports one body")
        self.iterations, self.h = iterations, float(problem.dt)
        scene = problem.scene
        n = scene.vertex_count
        self.n = n
        self.network = network
        f32 = torch.float32
        self.register_buffer("mass", scene.mass.to(f32)[:, None])
        free = (~scene.pinned).to(f32)[:, None]
        self.register_buffer("free", free)
        self.free_count = float(free.sum()) * 3.0
        g = torch.tensor(problem.gravity, dtype=f32)
        self.register_buffer("gravity", g)
        if problem.pinned_targets is not None:
            raise ValueError("the fused step supports fixed pinned vertices only")
        self.obstacles: list[Obstacle] = list(problem.obstacles)
        names = [o.name for o in self.obstacles]
        self.register_buffer("obstacle_data", self._pack_obstacles(self.obstacles))
        self.solid: SolidHyperelastic | None = None
        self.springs: list[Springs] = []
        self.contacts: list[_Contact] = []
        self.samples: SurfaceSampleContact | None = None
        for term in problem.terms:
            if isinstance(term, SolidHyperelastic) and self.solid is None:
                if term.model != "neo_hookean":
                    raise ValueError("the fused step supports the stable Neo-Hookean model")
                self.solid = term
            elif isinstance(term, Springs) and term.anchors is not None and term.pairs is None:
                if term.l0 != 0.0:
                    raise ValueError("the fused step supports zero-length anchor springs")
                self.springs.append(term)
            elif type(term) is ObstacleContact:
                contact = cast(ObstacleContact, term)
                self.contacts.append(
                    _Contact(
                        [names.index(o.name) for o in contact.obstacles],
                        contact.vertices,
                        contact.r,
                        contact.k,
                        contact.mu,
                        contact.v_eps,
                    )
                )
            elif isinstance(term, SurfaceSampleContact) and self.samples is None:
                self.samples = term
            else:
                raise ValueError(f"the fused step does not support term {term.name!r}")
        if self.solid is None:
            raise ValueError("the fused step needs a tetrahedral solid")
        s = self.solid
        self.mu, self.lam = float(s.mu), float(s.lam)
        self.register_buffer("tets", s.tets.long())
        self.register_buffer("tet_volume", (s.volume * s.scale).to(f32))
        self.register_buffer("dm_inv_t", s.dm_inv.transpose(1, 2).to(f32))
        self.tet_scatter = Scatter(s.tets.long().T.reshape(-1), n, scatter)
        if self.springs:
            self.register_buffer(
                "spring_vertices",
                torch.cat([sp.anchor_vertices for sp in self.springs]),  # type: ignore[misc]
            )
            self.register_buffer(
                "spring_anchors",
                torch.cat([sp.anchors for sp in self.springs]).to(f32),  # type: ignore[misc]
            )
            k = torch.cat(
                [torch.full((len(sp.anchors),), float(sp.k)) for sp in self.springs]  # type: ignore[arg-type]
            )
            self.register_buffer("spring_k", k[:, None])
            self.spring_scatter = Scatter(self.spring_vertices, n, scatter)  # type: ignore[arg-type]
        self.contact_scatter = nn.ModuleList(Scatter(c.vertices, n, scatter) for c in self.contacts)
        for i, c in enumerate(self.contacts):
            self.register_buffer(f"contact_vertices_{i}", c.vertices.long())
            slot = torch.full((n,), c.vertices.numel(), dtype=torch.long)
            slot[c.vertices] = torch.arange(c.vertices.numel())
            self.register_buffer(f"contact_slot_{i}", slot)
        if self.samples is not None:
            smp = self.samples
            tri, w = smp.triangles.long(), smp.weights.to(f32)
            if any(o.kind != "capsule" for o in smp.obstacles):
                raise ValueError("surface samples are supported against capsules only")
            self.sample_obstacles = [names.index(o.name) for o in smp.obstacles]
            self.register_buffer("sample_triangles", tri)
            self.register_buffer("sample_weights", w)
            self.sample_radius, self.sample_k = float(smp.r), float(smp.k)
            # every sample spreads its gradient to its triangle's corners
            corner = tri[:, None, :].expand(-1, w.shape[0], -1).reshape(-1)
            self.sample_scatter = Scatter(corner, n, scatter)
        edges = problem.structure().edges
        self.register_buffer("edge_src", edges[0].long())
        degree = torch.bincount(edges[1], minlength=n).clamp_min(1).to(f32)
        self.register_buffer("inv_degree", (1.0 / degree)[:, None])
        self.edge_scatter = Scatter(edges[1], n, scatter)
        # own copies of everything: the problem's tensors may be shared between terms
        for module in self.modules():
            for name, buf in list(module.named_buffers(recurse=False)):
                setattr(module, name, buf.detach().clone())

    # -- geometry ---------------------------------------------------------------------------

    @staticmethod
    def _pack_obstacles(obstacles: list[Obstacle]) -> torch.Tensor:
        """Rows of 7 numbers: plane (point, normal, 0), capsule (a, b, radius)."""
        rows = []
        for o in obstacles:
            q = o.params
            if o.kind == "plane":
                nrm = torch.nn.functional.normalize(torch.as_tensor(q["normal"]).float(), dim=0)
                rows.append(
                    torch.cat(
                        (torch.as_tensor(q["point"]).float().cpu(), nrm.cpu(), torch.zeros(1))
                    )
                )
            elif o.kind == "capsule":
                a, b = torch.as_tensor(q["a"]).float().cpu(), torch.as_tensor(q["b"]).float().cpu()
                rows.append(torch.cat((a, b, torch.tensor([float(q["radius"])]))))
            else:
                raise ValueError(f"the fused step supports planes and capsules, not {o.kind!r}")
        return torch.stack(rows)

    def _sdf(
        self, p: torch.Tensor, index: int, offset: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Signed distance (M,) and its unit gradient (M, 3) to obstacle ``index``."""
        row = cast(torch.Tensor, self.obstacle_data)[index]
        q = p - offset[index]
        if self.obstacles[index].kind == "plane":
            nrm = row[3:6]
            d = ((q - row[0:3]) * nrm).sum(-1)
            return d, nrm.expand_as(q)
        a, b, radius = row[0:3], row[3:6], row[6]
        ab = b - a
        s = (((q - a) * ab).sum(-1) / (ab * ab).sum()).clamp(0.0, 1.0)
        diff = q - (a + s[:, None] * ab)
        dist = _rows(diff)
        return dist - radius, diff / dist[:, None]

    def _contact_distance(
        self, x: torch.Tensor, i: int, offsets: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Smallest obstacle distance of contact ``i``'s vertices and its gradient."""
        c = self.contacts[i]
        p = x[cast(torch.Tensor, getattr(self, f"contact_vertices_{i}"))]
        best_d, best_n = self._sdf(p, c.obstacles[0], offsets)
        for o in c.obstacles[1:]:
            d, nrm = self._sdf(p, o, offsets)
            closer = d < best_d
            best_n = torch.where(closer[:, None], nrm, best_n)
            best_d = torch.where(closer, d, best_d)
        return best_d, best_n

    def _samples(self, x: torch.Tensor) -> torch.Tensor:
        corners = x[cast(torch.Tensor, self.sample_triangles)]  # (F, 3, 3)
        w = cast(torch.Tensor, self.sample_weights)  # (S, 3)
        return (w[None, :, :, None] * corners[:, None, :, :]).sum(2).reshape(-1, 3)

    # -- closed-form gradient ---------------------------------------------------------------

    def gradient(
        self,
        x: torch.Tensor,
        x_prev: torch.Tensor,
        y: torch.Tensor,
        offsets: torch.Tensor,
        lagged: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    ) -> torch.Tensor:
        """Gradient of the step potential at ``x``; pinned rows are zero."""
        h = self.h
        grad = cast(torch.Tensor, self.mass) * (x - y) / (h * h)
        # stable Neo-Hookean: P = mu F + lam (J - alpha) cof(F)
        c = x[cast(torch.Tensor, self.tets)]  # (T, 4, 3)
        ds = (c[:, 1:] - c[:, :1]).transpose(1, 2)  # columns x_k - x_0
        f = ds @ cast(torch.Tensor, self.dm_inv_t).transpose(1, 2)
        f0, f1, f2 = f[:, :, 0], f[:, :, 1], f[:, :, 2]
        cof = torch.stack(
            (torch.linalg.cross(f1, f2), torch.linalg.cross(f2, f0), torch.linalg.cross(f0, f1)),
            dim=2,
        )
        j = (f0 * cof[:, :, 0]).sum(-1)
        alpha = 1.0 + self.mu / self.lam
        piola = self.mu * f + (self.lam * (j - alpha))[:, None, None] * cof
        hk = cast(torch.Tensor, self.tet_volume)[:, None, None] * (
            piola @ cast(torch.Tensor, self.dm_inv_t)
        )  # (T, 3, 3): column k is dE/dx_{k+1}
        per_corner = torch.cat((-hk.sum(2, keepdim=True), hk), dim=2)  # (T, 3, 4)
        grad = grad + self.tet_scatter(per_corner.permute(2, 0, 1).reshape(-1, 3))
        if self.springs:
            sv = cast(torch.Tensor, self.spring_vertices)
            d = x[sv] - cast(torch.Tensor, self.spring_anchors)
            grad = grad + self.spring_scatter(cast(torch.Tensor, self.spring_k) * d)
        for i, c_ in enumerate(self.contacts):
            d, nrm = self._contact_distance(x, i, offsets)
            gap = (c_.radius - d).clamp_min(0.0)
            g = (-3.0 * c_.stiffness) * (gap * gap)[:, None] * nrm
            if c_.friction > 0:
                load, normal, motion = lagged[i]
                verts = cast(torch.Tensor, getattr(self, f"contact_vertices_{i}"))
                u = x[verts] - x_prev[verts] - motion
                ut = u - (u * normal).sum(-1, keepdim=True) * normal
                s = _rows(ut)
                eps = c_.friction_velocity * h
                slope = torch.where(
                    s < eps, 2.0 * s / eps - (s * s) / (eps * eps), torch.ones_like(s)
                )
                g = g + (c_.friction * load * slope / s)[:, None] * ut
            grad = grad + self.contact_scatter[i](g)
        if self.samples is not None:
            p = self._samples(x)
            best_d, best_n = self._sdf(p, self.sample_obstacles[0], offsets)
            for o in self.sample_obstacles[1:]:
                d, nrm = self._sdf(p, o, offsets)
                closer = d < best_d
                best_n = torch.where(closer[:, None], nrm, best_n)
                best_d = torch.where(closer, d, best_d)
            gap = (self.sample_radius - best_d).clamp_min(0.0)
            gp = (-3.0 * self.sample_k) * (gap * gap)[:, None] * best_n  # (F*S, 3)
            w = cast(torch.Tensor, self.sample_weights)
            per_corner = gp.reshape(-1, w.shape[0], 1, 3) * w[None, :, :, None]
            grad = grad + self.sample_scatter(per_corner.reshape(-1, 3))
        return grad * cast(torch.Tensor, self.free)

    def bound(self, x: torch.Tensor, offsets: torch.Tensor) -> torch.Tensor:
        """Largest safe move per vertex: ``GAMMA`` times the clearance to any obstacle."""
        out = torch.full((self.n,), FAR, dtype=x.dtype, device=x.device)
        for i in range(len(self.contacts)):
            d, _ = self._contact_distance(x, i, offsets)
            padded = torch.cat((GAMMA * d.clamp_min(0.0), out.new_full((1,), FAR)))
            out = torch.minimum(out, padded[cast(torch.Tensor, getattr(self, f"contact_slot_{i}"))])
        return out

    def lag(
        self, x: torch.Tensor, offsets: torch.Tensor, offsets_prev: torch.Tensor
    ) -> list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        """Friction normal loads, normals and obstacle motion at ``x`` (once per step)."""
        out = []
        for i, c_ in enumerate(self.contacts):
            d, nrm = self._contact_distance(x, i, offsets)
            gap = (c_.radius - d).clamp_min(0.0)
            load = 3.0 * c_.stiffness * gap * gap
            # obstacle motion of the nearest obstacle of each vertex
            p = x[cast(torch.Tensor, getattr(self, f"contact_vertices_{i}"))]
            best_d, _ = self._sdf(p, c_.obstacles[0], offsets)
            motion = (offsets[c_.obstacles[0]] - offsets_prev[c_.obstacles[0]]).expand_as(p)
            for o in c_.obstacles[1:]:
                do, _ = self._sdf(p, o, offsets)
                closer = do < best_d
                motion = torch.where(
                    closer[:, None], (offsets[o] - offsets_prev[o]).expand_as(p), motion
                )
                best_d = torch.where(closer, do, best_d)
            out.append((load, nrm, motion))
        return out

    def min_distance(self, x: torch.Tensor, offsets: torch.Tensor) -> torch.Tensor:
        dmin = x.new_full((), FAR)
        for i in range(len(self.contacts)):
            dmin = torch.minimum(dmin, self._contact_distance(x, i, offsets)[0].min())
        if self.samples is not None:
            p = self._samples(x)
            for o in self.sample_obstacles:
                dmin = torch.minimum(dmin, self._sdf(p, o, offsets)[0].min())
        return dmin

    # -- learned update ---------------------------------------------------------------------

    def _mean(self, h: torch.Tensor) -> torch.Tensor:
        return self.edge_scatter(h[cast(torch.Tensor, self.edge_src)]) * cast(
            torch.Tensor, self.inv_degree
        )

    def propose(
        self,
        grad: torch.Tensor,
        hist_g: torch.Tensor,
        hist_u: torch.Tensor,
        log_scale: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        net = self.network
        free = cast(torch.Tensor, self.free)
        g = grad * free
        rms = torch.sqrt((g * g).sum() / self.free_count).clamp_min(1e-30)
        scale = torch.exp(log_scale).clamp_min(1e-30)
        feats = torch.cat(
            (
                _soft_clip(g / rms),
                _soft_clip(hist_g * free / rms),
                _soft_clip(hist_u * free / scale),
            ),
            dim=-1,
        )
        hid = net.encoder(feats)
        block = cast(Any, net.blocks[0])
        hid = hid + block.projection(self._mean(block.norm1(hid)))
        hid = hid + block.mlp(block.norm2(hid))
        hid = net.output_norm(hid)
        direction = torch.tanh(net.direction_head(hid))
        pooled = hid.mean(0, keepdim=True)
        control = 2.0 * torch.tanh(net.scale_head(pooled).squeeze(-1) / 2.0) - 1.0
        new_log = (log_scale + control).clamp(MIN_LOG_SCALE, MAX_LOG_SCALE)
        return torch.exp(new_log) * direction * free, new_log

    # -- one step ---------------------------------------------------------------------------

    def forward(
        self,
        x: torch.Tensor,
        v: torch.Tensor,
        hist_g: torch.Tensor,
        hist_u: torch.Tensor,
        log_scale: torch.Tensor,
        offsets: torch.Tensor,
        offsets_prev: torch.Tensor,
    ) -> tuple[torch.Tensor, ...]:
        h = self.h
        free = cast(torch.Tensor, self.free)
        y = x + h * v + (h * h) * cast(torch.Tensor, self.gravity)
        y = free * y + (1.0 - free) * x
        # first iterate: toward y, no farther than the contact bound allows
        delta = y - x
        bound = self.bound(x, offsets)
        delta = delta * (bound / _rows(delta).clamp_min(1e-30)).clamp_max(1.0)[:, None]
        xi = free * (x + delta) + (1.0 - free) * y
        lagged = self.lag(xi, offsets, offsets_prev)
        grad = self.gradient(xi, x, y, offsets, lagged)
        residual0 = _rows(grad.reshape(1, -1))[0]
        for _ in range(self.iterations):
            proposed, aux = self.propose(grad, hist_g, hist_u, log_scale)
            bound = self.bound(xi, offsets)
            applied = proposed * (bound / _rows(proposed).clamp_min(1e-30)).clamp_max(1.0)[:, None]
            ratio = _rows(applied.reshape(1, -1)) / _rows(proposed.reshape(1, -1)).clamp_min(1e-30)
            log_scale = aux + torch.log(ratio.clamp(1e-6, 1.0))
            hist_g, hist_u = grad, applied
            xi = xi + applied
            grad = self.gradient(xi, x, y, offsets, lagged)
        residual = _rows(grad.reshape(1, -1))[0]
        v_next = (xi - x) / h
        return (
            xi,
            v_next,
            hist_g,
            hist_u,
            log_scale,
            residual0,
            residual,
            self.min_distance(xi, offsets),
        )

    # -- helpers ----------------------------------------------------------------------------

    @classmethod
    def from_problem(
        cls, problem: Problem, solver: NeDO, iterations: int, *, scatter: str = "gather"
    ) -> FusedStep:
        net = solver.net
        return cls(problem, net, iterations, scatter=scatter).float().eval()

    def offsets_at(self, problem: Problem, t: float) -> torch.Tensor:
        """Obstacle translations at time ``t`` from the problem's controls, ``(O, 3)``."""
        controls = problem.controls(t) if problem.controls else {}
        rows = []
        for o in self.obstacles:
            v = controls.get(f"obstacle_offset/{o.name}", 0.0)
            rows.append(torch.as_tensor(v, dtype=torch.float32).detach().cpu().expand(3))
        return torch.stack(rows)


def initial_memory(fused: FusedStep) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    z = torch.zeros(fused.n, 3)
    return z, z.clone(), torch.full((1,), math.log(fused.network.initial_scale))


def step(
    fused: FusedStep,
    problem: Problem,
    state: State,
    *,
    fallback: Fallback | None = None,
    runner: Any = None,
) -> tuple[State, Report]:
    """One step with the fused learned solver, then the SDK fallback rule.

    ``runner(inputs) -> outputs`` runs the step elsewhere (an onnxruntime session); default
    is the module itself. The memory travels in ``state.memory`` as a NeDO
    :class:`~frontier_nedo.network.History`, so SDK and fused steps can alternate. When the
    residual ratio is above ``fallback.ratio`` or a contact vertex ended past a surface, the
    classical solver of the SDK continues from the learned iterate, as in
    :func:`frontier.solvers.solve`.
    """
    t0 = time.perf_counter()
    memory = state.memory
    if isinstance(memory, History):
        hg, hu, ls = (
            memory.gradients[0].float(),
            memory.updates[0].float(),
            memory.log_scale.float(),
        )
    else:
        hg, hu, ls = initial_memory(fused)
    v = state.v if state.v is not None else torch.zeros_like(state.x)
    t1 = state.t + problem.dt
    inputs = [
        state.x.float(),
        v.float(),
        hg,
        hu,
        ls,
        fused.offsets_at(problem, t1),
        fused.offsets_at(problem, state.t),
    ]
    with torch.no_grad():
        out = runner(inputs) if runner is not None else fused(*inputs)
    x, _, hg, hu, ls, r0, r, dmin = (torch.as_tensor(o) for o in out)
    r0f, rf = float(r0), float(r)
    used = 0
    residuals = [r0f]
    sdk_step = None
    if fallback is not None and r0f > 0 and (rf / r0f > fallback.ratio or float(dmin) < 0.0):
        sdk_step = problem.begin(State(state.x, v, state.t, state.index))
        problem.moved(sdk_step.start, sdk_step)
        x, used, trace = minimise(
            problem,
            x.to(state.x.dtype),
            sdk_step,
            max_iter=fallback.iterations,
            tolerance=fallback.ratio * r0f,
        )
        residuals += trace
        rf = float(problem.gradient(x, sdk_step).norm())
    residuals.append(rf)
    x = x.to(state.x.dtype)
    nxt = State(
        x,
        torch.zeros_like(x) if problem.quasi_static else (x - state.x) / problem.dt,
        t1,
        state.index + 1,
        History(hg[None].to(x.dtype), hu[None].to(x.dtype), ls.to(x.dtype)),
    )
    report = Report(
        fused.iterations, r0f, rf, math.nan, time.perf_counter() - t0, 0.0, used, residuals
    )
    return nxt, report


def export_onnx(fused: FusedStep, path: str | Path, *, opset: int = 17) -> Path:
    """Write the fused step as one ONNX graph (fixed mesh, float32)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    n, o = fused.n, len(fused.obstacles)
    z = torch.zeros(n, 3)
    args = (
        torch.zeros(n, 3),
        z,
        z,
        z,
        torch.full((1,), math.log(fused.network.initial_scale)),
        torch.zeros(o, 3),
        torch.zeros(o, 3),
    )
    torch.onnx.export(
        fused,
        args,
        str(path),
        input_names=INPUTS,
        output_names=OUTPUTS,
        opset_version=opset,
        dynamo=False,
    )
    return path


class TracedRunner:
    """The step as a frozen TorchScript graph: no Python between operators.

    About a third faster than the eager module on one CPU thread at these sizes."""

    def __init__(self, fused: FusedStep, problem: Problem) -> None:
        hg, hu, ls = initial_memory(fused)
        x = problem.scene.rest.float()
        example = (
            x,
            torch.zeros_like(x),
            hg,
            hu,
            ls,
            fused.offsets_at(problem, problem.dt),
            fused.offsets_at(problem, 0.0),
        )
        with torch.no_grad():
            self.graph = torch.jit.freeze(cast(Any, torch.jit.trace(fused, example)).eval())

    def __call__(self, inputs: list[torch.Tensor]) -> tuple[torch.Tensor, ...]:
        with torch.no_grad():
            return self.graph(*inputs)


class OnnxRunner:
    """Runs an exported step with onnxruntime: ``runner(inputs) -> outputs``."""

    def __init__(self, path: str | Path, threads: int | None = None) -> None:
        import onnxruntime as ort

        opts = ort.SessionOptions()
        if threads:
            opts.intra_op_num_threads = threads
        self.session = ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])

    def __call__(self, inputs: list[torch.Tensor]) -> list[Any]:
        feeds = {k: v.detach().cpu().float().numpy() for k, v in zip(INPUTS, inputs, strict=True)}
        return list(self.session.run(OUTPUTS, feeds))
