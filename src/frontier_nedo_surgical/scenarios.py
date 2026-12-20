# SPDX-License-Identifier: Apache-2.0
"""Surgical and interventional scenarios: organ and instruments, guidewire, suture.

All values are SI (m, kg, s, Pa, N). The anatomy is generic: an ellipsoidal organ lobe, a
straight access vessel with one bifurcation, two tissue pads with a wound gap. Nothing is
patient-specific, and no material was fitted to measured tissue data.

Material ranges and their sources:

- Liver-like soft tissue: Young's modulus 2-20 kPa. Healthy liver measures about 4-6 kPa by
  transient elastography (Sandrin et al. 2003, Ultrasound Med Biol 29:1705) and 1-20 kPa
  across ex-vivo and in-vivo indentation (Carter et al. 2001, Med Image Anal 5:231).
  Poisson's ratio 0.45-0.49 (water-rich tissue is nearly incompressible). Density
  1050 kg/m^3 (ICRU Report 44 soft tissue, 1040-1060 kg/m^3).
- Skin and subcutaneous pads for suturing: 10-60 kPa, a mid-range of indentation moduli of
  skin layers at millimetre scale (Pailler-Mattei et al. 2008, Med Eng Phys 30:599).
- Guidewire core: nitinol about 50-80 GPa (austenite), stainless steel 193-200 GPa; common
  diameters 0.014 in (0.36 mm) to 0.035 in (0.89 mm); density 6450-8000 kg/m^3.
- Catheter shaft: polymer (Pebax, polyurethane, nylon blends) 10-100 MPa effective modulus,
  outer diameter 1.5-2.5 mm (4.5-7.5 Fr), wall 20 % of the outer diameter, 1100-1300 kg/m^3.
- Wire-to-wall friction 0.05-0.2: coated wires on vessel-like polymer walls (Takashima et al.
  2007, Tribol Int 40:319 report 0.02-0.3 by coating and lubricant).
- Vessels: 3-5 mm lumen radius (iliac and femoral arteries), branches 65-85 % of the parent
  radius.
- Suture thread: polypropylene, 1-5 GPa, 0.2-0.5 mm (USP 4-0 to 1), 905 kg/m^3.

Contact stiffness is set from a design force: ``k = f / (3 r^2)`` is the penalty that gives
``f`` newton per vertex when a vertex reaches the surface (activation distance ``r``).
"""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

import torch
from frontier_nedo import Problem
from frontier_nedo.constraints import (
    GraspSprings,
    LumenContact,
    SlidingStitch,
    SurfaceSampleContact,
    penalty_forces,
)
from frontier_nedo.contact import Obstacle, ObstacleContact, PairContact, closest_on_triangle
from frontier_nedo.energy import RodElastic, SolidHyperelastic, Springs, StepContext
from frontier_nedo.mesh import Body, Scene
from frontier_nedo.scenarios import Collection, device_of, pick
from frontier_nedo.shapes import box_tets, ellipsoid_tets, polyline, resample_curve

from .measure import max_von_mises, rod_tension
from .trees import organ_trees

PROBLEMS = Collection()
register = PROBLEMS.register

DT = 1.0 / 120.0
TISSUE_DENSITY = 1050.0
GRAVITY = (0.0, 0.0, -9.81)

# a signal returns a float or a 0-d tensor; tensors keep the step exportable
Signal = Callable[[torch.Tensor, StepContext], float | torch.Tensor]


def smoothstep(t: float, t0: float, t1: float) -> float:
    s = min(max((t - t0) / max(t1 - t0, 1e-12), 0.0), 1.0)
    return s * s * (3.0 - 2.0 * s)


def lame(young: float, poisson: float) -> tuple[float, float]:
    return young / (2 * (1 + poisson)), young * poisson / ((1 + poisson) * (1 - 2 * poisson))


def contact_stiffness(force: float, radius: float) -> float:
    return force / (3.0 * radius * radius)


def named(contact: ObstacleContact, name: str) -> ObstacleContact:
    """Give a contact term its own name: lagged friction is stored under it, so two obstacle
    contacts in one problem must not share the class default."""
    contact.name = name
    return contact


def _vec(values: tuple[float, float, float], dev: torch.device) -> torch.Tensor:
    return torch.tensor(values, dtype=torch.float32, device=dev)


def capsule_surface_penetration(
    capsule: Obstacle, triangles: torch.Tensor, samples: int = 16
) -> Signal:
    """Signal: deepest penetration (mm) of a capsule into a triangle surface.

    Vertex contact cannot see a triangle face passing through an instrument; this measures it
    from the closest points of the surface to points along the capsule axis."""

    def signal(x: torch.Tensor, ctx: StepContext) -> torch.Tensor:
        return 1000.0 * (-capsule_clearance(capsule, triangles, x, ctx, samples)).clamp_min(0.0)

    return signal


def capsule_clearance(
    capsule: Obstacle,
    triangles: torch.Tensor,
    x: torch.Tensor,
    ctx: StepContext,
    samples: int = 16,
) -> torch.Tensor:
    """Smallest distance (m) between a capsule's surface and a triangle surface; negative when
    the capsule is inside the surface."""
    q = capsule.params
    off = torch.as_tensor(capsule.offset(ctx), dtype=x.dtype, device=x.device)
    a = torch.as_tensor(q["a"], dtype=x.dtype, device=x.device) + off
    b = torch.as_tensor(q["b"], dtype=x.dtype, device=x.device) + off
    s = torch.linspace(0, 1, samples, dtype=x.dtype, device=x.device)[:, None]
    axis = (a + s * (b - a))[:, None]  # (S, 1, 3)
    c = x[triangles][None]  # (1, F, 3, 3)
    closest = closest_on_triangle(axis, c[..., 0, :], c[..., 1, :], c[..., 2, :])
    dist = (axis - closest).norm(dim=-1).min()
    return dist - float(q["radius"])


# ---------------------------------------------------------------------------------------
# organ lobe with instruments


def _organ(params: dict[str, Any], gen: torch.Generator, dev: torch.device) -> dict[str, Any]:
    a = pick(params, "size", gen, 0.045, 0.065)
    b = a * pick(params, "aspect_y", gen, 0.6, 0.8)
    c = a * pick(params, "aspect_z", gen, 0.4, 0.55)
    n = int(pick(params, "resolution", gen, 9, 12))
    pts, tets = ellipsoid_tets((a, b, c), n, center=(0.0, 0.0, c))
    pts = pts - torch.tensor([0.0, 0.0, float(pts[:, 2].min())])
    pts, tets = pts.to(dev), tets.to(dev)
    height = float(pts[:, 2].max())
    pinned = pts[:, 2] < 0.15 * height  # posterior attachment to the abdominal wall
    body = Body("organ", pts, tets=tets, pinned=pinned, density=TISSUE_DENSITY)
    scene = Scene([body])
    young = pick(params, "young", gen, 2e3, 2e4, log=True)
    poisson = pick(params, "poisson", gen, 0.45, 0.49)
    mu, lam = lame(young, poisson)
    solid = SolidHyperelastic(scene, scene.tets, mu=mu, lam=lam)
    surface = scene.triangles.unique()
    # ligaments: the upper vertices of the +x end hang from fixed anchors
    top = surface[(pts[surface, 2] > 0.6 * height)]
    end = top[torch.argsort(pts[top, 0], descending=True)[:4]]
    ligament = Springs(
        anchors=pts[end].clone(),
        anchor_vertices=end,
        stiffness=pick(params, "ligament_stiffness", gen, 5.0, 50.0, log=True),
    )
    ligament.name = "ligament"
    radius = 1e-3
    force = pick(params, "contact_force", gen, 0.2, 1.0)
    floor = Obstacle(
        "wall",
        "plane",
        {"point": _vec((0.0, 0.0, -radius), dev), "normal": _vec((0.0, 0.0, 1.0), dev)},
    )
    floor_contact = named(
        ObstacleContact(
            [floor],
            surface,
            radius=radius,
            stiffness=contact_stiffness(force, radius),
            friction=0.3,
        ),
        "wall_contact",
    )
    spacing = 2 * a / (n - 1)
    return {
        "scene": scene,
        "solid": solid,
        "ligament": ligament,
        "floor_contact": floor_contact,
        "surface": surface,
        "terms": [solid, ligament, floor_contact],
        "obstacles": [floor],
        "axes": (a, b, c),
        "height": height,
        "radius": radius,
        "force": force,
        "spacing": spacing,
        "material": {"young_pa": young, "poisson": poisson},
    }


def _top_vertex(organ: dict[str, Any], px: float, py: float) -> int:
    """Surface vertex highest above ``(px, py)`` within one mesh spacing."""
    pts = organ["scene"].rest
    surface = organ["surface"]
    lateral = (pts[surface, :2] - torch.tensor([px, py], device=pts.device)).norm(dim=-1)
    near = surface[lateral < organ["spacing"]]
    if near.numel() == 0:
        near = surface[lateral.argsort()[:4]]
    return int(near[pts[near, 2].argmax()])


def _organ_signals(
    organ: dict[str, Any],
    tool: ObstacleContact | None,
    grasp: GraspSprings | None,
    samples: SurfaceSampleContact | None = None,
) -> dict[str, Signal]:
    solid: SolidHyperelastic = organ["solid"]

    def von_mises_kpa(x: torch.Tensor, ctx: StepContext) -> torch.Tensor:
        return max_von_mises(solid, x) / 1000.0

    signals: dict[str, Signal] = {"max_von_mises_kpa": von_mises_kpa}
    if tool is not None:

        def tool_force(x: torch.Tensor, ctx: StepContext) -> torch.Tensor:
            f = penalty_forces(tool, x, ctx).sum(0)
            if samples is not None:
                f = f + samples.force(x, ctx)
            return f.norm()

        def tool_contacts(x: torch.Tensor, ctx: StepContext) -> torch.Tensor:
            return (tool.distances(x, ctx) < tool.r).sum().to(x.dtype)

        def tool_clearance(x: torch.Tensor, ctx: StepContext) -> torch.Tensor:
            return 1000.0 * tool.distances(x, ctx).min()

        signals["instrument_force_n"] = tool_force
        signals["instrument_contact_vertices"] = tool_contacts
        signals["instrument_min_distance_mm"] = tool_clearance
    if grasp is not None:

        def grasp_force(x: torch.Tensor, ctx: StepContext) -> torch.Tensor:
            return grasp.force(x, ctx).norm()

        signals["grasp_force_n"] = grasp_force
    return signals


def _with_trees(problem: Problem) -> Problem:
    """``problem`` with vessel, nerve and lymph trees on the organ for the views
    (:mod:`.trees`); they take no part in the solve."""
    problem.surface_trees = organ_trees  # type: ignore[attr-defined]
    return problem


@register("organ_probe", "A soft organ lobe indented and swept by a laparoscopic probe")
def organ_probe(params: dict[str, Any], gen: torch.Generator) -> Problem:
    """A blunt probe (capsule) presses into the top of the organ, then sweeps sideways.

    The probe tip radius is 4-6 mm (a 10 mm instrument), thinner than the surface mesh
    spacing (8-15 mm), so contact is tested at the vertices (with friction) and at points
    inside the surface triangles (:class:`SurfaceSampleContact`, frictionless).
    Indentation 5-15 mm in 0.3 s, then a 0-15 mm sweep in 0.3 s. ``surface_samples: 0``
    turns the triangle samples off (vertex contact only); ``surface_samples: n`` places
    samples on an n-division grid of every triangle. ``probe_force`` (N, default
    ``contact_force``) is the probe's design force: the penalty force on one contact point that
    touches the probe surface. It must exceed the load on any one point, or the equilibrium
    itself penetrates.
    """
    dev = device_of(params)
    organ = _organ(params, gen, dev)
    a, b, _ = organ["axes"]
    rp = pick(params, "probe_radius", gen, 0.004, 0.006)
    px = a * pick(params, "probe_x", gen, -0.4, 0.4)
    py = b * pick(params, "probe_y", gen, -0.3, 0.3)
    top = organ["scene"].rest[_top_vertex(organ, px, py)]
    clearance = organ["radius"] + 2e-3
    tip = torch.tensor([px, py, float(top[2]) + rp + clearance], device=dev)
    tilt = pick(params, "probe_tilt", gen, 0.0, 0.5)
    shaft = torch.tensor([math.sin(tilt), 0.0, math.cos(tilt)], device=dev)
    probe = Obstacle("probe", "capsule", {"a": tip, "b": tip + 0.1 * shaft, "radius": rp})
    indent = pick(params, "indent", gen, 0.005, 0.015)
    sweep = pick(params, "sweep", gen, 0.0, 0.015)
    probe_k = contact_stiffness(float(params.get("probe_force", organ["force"])), organ["radius"])
    tool = named(
        ObstacleContact(
            [probe],
            organ["surface"],
            radius=organ["radius"],
            stiffness=probe_k,
            friction=pick(params, "friction", gen, 0.05, 0.3),
        ),
        "probe_contact",
    )
    terms: list[Any] = [*organ["terms"], tool]
    samples = None
    if int(params.get("surface_samples", 3)) > 0:
        samples = SurfaceSampleContact(
            [probe],
            organ["scene"].triangles,
            radius=organ["radius"],
            stiffness=probe_k,
            density=int(params.get("surface_samples", 3)),
        )
        terms.append(samples)

    def controls(t: float) -> dict[str, Any]:
        down = (clearance + indent) * smoothstep(t, 0.0, 0.3)
        side = sweep * smoothstep(t, 0.3, 0.6)
        return {"obstacle_offset/probe": torch.tensor([0.0, side, -down], device=dev)}

    return _with_trees(
        Problem(
            "organ_probe",
            organ["scene"],
            terms,
            dt=float(params.get("dt", DT)),
            steps=int(params.get("steps", 90)),
            controls=controls,
            obstacles=[*organ["obstacles"], probe],
            signal_fns={
                **_organ_signals(organ, tool, None, samples),
                "instrument_surface_penetration_mm": capsule_surface_penetration(
                    probe, organ["scene"].triangles
                ),
            },
            meta={"domain": "surgical", "units": "SI", **organ["material"]},
        )
    )


@register("organ_grasp", "A grasper closes on an organ lobe and retracts it")
def organ_grasp(params: dict[str, Any], gen: torch.Generator) -> Problem:
    """The jaw closes on the top surface (grip springs on the vertices under it) at
    0.05-0.1 s, then lifts 10-25 mm and pulls -10..10 mm sideways by 0.6 s (retraction)."""
    dev = device_of(params)
    organ = _organ(params, gen, dev)
    a, b, _ = organ["axes"]
    pts, surface = organ["scene"].rest, organ["surface"]
    gx = a * pick(params, "grasp_x", gen, -0.4, 0.4)
    gy = b * pick(params, "grasp_y", gen, -0.3, 0.3)
    centre = pts[_top_vertex(organ, gx, gy)]
    reach = pick(params, "grasp_radius", gen, 0.006, 0.01)
    upper = surface[pts[surface, 2] > 0.5 * organ["height"]]
    gripped = upper[(pts[upper] - centre).norm(dim=-1) <= reach]
    if gripped.numel() < 3:
        gripped = upper[(pts[upper] - centre).norm(dim=-1).argsort()[:3]]
    jaw_r = 3e-3
    jaw_c = centre + torch.tensor([0.0, 0.0, jaw_r + 1.5e-3], device=dev)
    half = torch.tensor([0.0, 6e-3, 0.0], device=dev)
    jaw = Obstacle("jaw", "capsule", {"a": jaw_c - half, "b": jaw_c + half, "radius": jaw_r})
    others = surface[~torch.isin(surface, gripped)]
    jaw_contact = named(
        ObstacleContact(
            [jaw],
            others,
            radius=organ["radius"],
            stiffness=contact_stiffness(organ["force"], organ["radius"]),
            friction=0.2,
        ),
        "jaw_contact",
    )
    grip = GraspSprings("jaw", gripped, pick(params, "grip_stiffness", gen, 20.0, 200.0, log=True))
    lift = pick(params, "lift", gen, 0.01, 0.025)
    pull = pick(params, "pull", gen, -0.01, 0.01)

    def controls(t: float) -> dict[str, Any]:
        s = smoothstep(t, 0.1, 0.6)
        return {
            "grasp/jaw": smoothstep(t, 0.05, 0.1),
            "obstacle_offset/jaw": torch.tensor([pull * s, 0.0, lift * s], device=dev),
        }

    return _with_trees(
        Problem(
            "organ_grasp",
            organ["scene"],
            [*organ["terms"], jaw_contact, grip],
            dt=float(params.get("dt", DT)),
            steps=int(params.get("steps", 90)),
            controls=controls,
            obstacles=[*organ["obstacles"], jaw],
            signal_fns=_organ_signals(organ, jaw_contact, grip),
            meta={"domain": "surgical", "units": "SI", **organ["material"]},
        )
    )


# ---------------------------------------------------------------------------------------
# guidewire or catheter in a vessel tree


def tube(name: str, centerline: torch.Tensor, radius: float) -> Obstacle:
    return Obstacle(name, "tube", {"centerline": centerline, "radius": radius})


def vessel_tree(
    r0: float, ratio: float, angle: float, dev: torch.device
) -> tuple[list[Obstacle], torch.Tensor]:
    """A straight access trunk along +x, bifurcating at x = 0.1 m into two curved branches.

    Returns the tubes and the junction point. Branch 1 leaves at +angle, branch 2 at -angle
    (in the xy-plane, branch 2 also dips 10 mm in z, so the tree is not planar).
    """
    junction = torch.tensor([0.10, 0.0, 0.0])
    trunk = torch.tensor([[-0.20, 0.0, 0.0], [0.105, 0.0, 0.0]])
    tubes = [tube("trunk", resample_curve(trunk, 0.01).to(dev), r0)]
    for i, sign in ((1, 1.0), (2, -1.0)):
        d1 = torch.tensor([math.cos(angle), sign * math.sin(angle), 0.0])
        d2 = torch.tensor([math.cos(angle / 2), sign * math.sin(angle / 2), -0.1 * (i - 1)])
        ctrl = torch.stack(
            (junction - 0.004 * d1, junction + 0.035 * d1, junction + 0.035 * d1 + 0.05 * d2)
        )
        tubes.append(tube(f"branch{i}", resample_curve(ctrl, 0.004).to(dev), r0 * ratio))
    return tubes, junction.to(dev)


@register("vessel_wire", "A guidewire or catheter advanced through a bifurcating vessel")
def vessel_wire(params: dict[str, Any], gen: torch.Generator) -> Problem:
    """The proximal 3 vertices are pushed along the trunk at 20-60 mm/s; the pre-bent tip
    (0.3-0.8 rad over its last 8 mm, rolled by ``tip_roll``) chooses a branch.

    ``device``: ``guidewire`` (metal core) or ``catheter`` (polymer tube); random in training.
    The rod has no twist: turning the proximal end does not steer the tip (a limit of the
    rod model, not of the solver).

    ``mass_scale`` (default 1) multiplies the vertex masses and makes the steps quasi-static
    (velocities are dropped after each step; gravity is divided by the same factor so the
    weight stays physical). A wire pushed at centimetres per second is quasi-static: its
    inertial forces are micro-newtons against wall forces of 0.01-1 N. The larger mass only
    regularises each step: it keeps a 75 GPa wire's step from being a stiffness ratio of 1e8
    (stretch against vertex mass), which no 10-iteration first-order solver resolves.
    ``wall_samples`` (default 0) adds contact points between the vertices, so the segments
    cannot cut the lumen wall between two vertices.
    """
    dev = device_of(params)
    kind = params.get("device")
    if kind is None:
        kind = "guidewire" if float(torch.rand((), generator=gen)) < 0.5 else "catheter"
    r0 = pick(params, "vessel_radius", gen, 0.003, 0.005)
    ratio = pick(params, "branch_ratio", gen, 0.65, 0.85)
    tubes, _ = vessel_tree(r0, ratio, pick(params, "branch_angle", gen, 0.4, 0.8), dev)
    if kind == "guidewire":
        young = pick(params, "young", gen, 5e10, 2e11, log=True)
        diameter = pick(params, "diameter", gen, 3.6e-4, 8.9e-4)
        area, inertia = math.pi * diameter**2 / 4, math.pi * diameter**4 / 64
        density = pick(params, "density", gen, 6450.0, 8000.0)
    elif kind == "catheter":
        young = pick(params, "young", gen, 1e7, 1e8, log=True)
        diameter = min(pick(params, "diameter", gen, 1.5e-3, 2.5e-3), 1.2 * r0 * ratio)
        inner = 0.6 * diameter
        area = math.pi * (diameter**2 - inner**2) / 4
        inertia = math.pi * (diameter**4 - inner**4) / 64
        density = pick(params, "density", gen, 1100.0, 1300.0)
    else:
        raise ValueError(f"device must be guidewire or catheter, not {kind!r}")
    mass_scale = float(params.get("mass_scale", 1.0))
    rod_r = diameter / 2
    spacing = pick(params, "spacing", gen, 0.002, 0.003)
    tip_x = pick(params, "tip_start", gen, 0.0, 0.05)
    tip_len = 0.008
    room = 0.5 * (r0 - rod_r)
    theta = pick(params, "tip_angle", gen, 0.3, 0.8)
    theta = min(theta, 2 * math.asin(min(1.0, math.sqrt(room * theta / (2 * tip_len)))) + 1e-6)
    roll = pick(params, "tip_roll", gen, -math.pi, math.pi)
    straight = resample_curve(
        torch.tensor([[-0.15, 0.0, 0.0], [tip_x - tip_len, 0.0, 0.0]]), spacing
    )
    k = max(2, round(tip_len / spacing))
    s = torch.arange(1, k + 1, dtype=torch.float32) * (tip_len / k)
    kappa = theta / tip_len
    side = torch.tensor([0.0, math.cos(roll), math.sin(roll)])
    arc = (
        torch.tensor([tip_x - tip_len, 0.0, 0.0])
        + (torch.sin(kappa * s) / kappa)[:, None] * torch.tensor([1.0, 0.0, 0.0])
        + ((1 - torch.cos(kappa * s)) / kappa)[:, None] * side
    )
    pts = torch.cat((straight, arc)).to(dev)
    segs = polyline(pts).to(dev)
    pinned = torch.zeros(pts.shape[0], dtype=torch.bool, device=dev)
    pinned[:3] = True
    body = Body("wire", pts, segments=segs, pinned=pinned, density=mass_scale * density * area)
    scene = Scene([body])
    rod = RodElastic(scene, scene.segments, young * area, young * inertia)
    friction = pick(params, "friction", gen, 0.05, 0.2)
    force = pick(params, "contact_force", gen, 0.2, 1.0)
    lumen = LumenContact(
        tubes,
        torch.arange(scene.vertex_count, device=dev),
        radius=rod_r,
        stiffness=contact_stiffness(force, rod_r),
        friction=friction,
    )
    terms: list[Any] = [rod, lumen]
    wall_samples = int(params.get("wall_samples", 0))
    if wall_samples > 0:
        terms.append(SegmentLumenContact(tubes, segs, wall_samples, rod_r, lumen.k))
    speed = pick(params, "speed", gen, 0.02, 0.06)
    ramp = 0.1
    axis = torch.tensor([1.0, 0.0, 0.0], device=dev)
    base = pts[pinned].clone()

    def advance(t: float) -> float:
        return speed * (t * t / (2 * ramp) if t < ramp else t - ramp / 2)

    def targets(t: float) -> torch.Tensor:
        return base + advance(t) * axis

    tip = scene.vertex_count - 1
    tip_end = torch.arange(scene.vertex_count - 3, scene.vertex_count, device=dev)

    def tip_coord(i: int) -> Signal:
        return lambda x, ctx: 1000.0 * float(x[tip, i])

    def tip_force(x: torch.Tensor, ctx: StepContext) -> float:
        return float(penalty_forces(lumen, x, ctx)[tip_end].sum(0).norm())

    def wall_force(x: torch.Tensor, ctx: StepContext) -> float:
        return float(penalty_forces(lumen, x, ctx).norm(dim=-1).sum())

    def bend(x: torch.Tensor, ctx: StepContext) -> float:
        d = rod.curvature(x).norm(dim=-1) - rod.kappa0.to(x.dtype)
        return float((d.abs() / rod.voronoi.to(x.dtype)).max())

    def clearance(x: torch.Tensor, ctx: StepContext) -> float:
        return 1000.0 * float((lumen.distances(x, ctx) - rod_r).min())

    def centre_clearance(x: torch.Tensor, ctx: StepContext) -> float:
        return 1000.0 * float(lumen.distances(x, ctx).min())

    def branch(x: torch.Tensor, ctx: StepContext) -> float:
        return float(lumen.nearest_tube(x, ctx)[tip])

    gravity = tuple(g / mass_scale for g in GRAVITY)
    return Problem(
        "vessel_wire",
        scene,
        terms,
        dt=float(params.get("dt", DT)),
        steps=int(params.get("steps", 120)),
        gravity=(gravity[0], gravity[1], gravity[2]),
        pinned_targets=targets,
        obstacles=tubes,
        quasi_static=mass_scale != 1.0,
        signal_fns={
            "tip_x_mm": tip_coord(0),
            "tip_y_mm": tip_coord(1),
            "tip_z_mm": tip_coord(2),
            "tip_force_n": tip_force,
            "wall_force_n": wall_force,
            "max_bend_curvature_1pm": bend,
            "min_wall_clearance_mm": clearance,
            "min_centre_clearance_mm": centre_clearance,
            "tip_branch": branch,
            "advance_mm": lambda x, ctx: 1000.0 * advance(ctx.t),
        },
        meta={
            "domain": "surgical",
            "units": "SI",
            "rod_radius": rod_r,
            "device": kind,
            "young_pa": young,
            "diameter_m": diameter,
            "mass_scale": mass_scale,
        },
    )


class SegmentLumenContact:
    """Frictionless lumen contact of points between rod vertices (``samples`` per segment).

    Vertex contact keeps the vertices inside; on a bend of the vessel tighter than the vertex
    spacing the segment between them can still leave the lumen. Clearance is measured from the
    rod's centreline, so a point is in contact when it is within ``radius`` of the wall.
    """

    name = "segment_lumen"

    def __init__(
        self,
        tubes: list[Obstacle],
        segments: torch.Tensor,
        samples: int,
        radius: float,
        stiffness: float,
    ) -> None:
        self.tubes, self.segments, self.r, self.k = tubes, segments, radius, stiffness
        self.weights = torch.arange(1, samples + 1, dtype=torch.float32) / (samples + 1)

    def points(self, x: torch.Tensor) -> torch.Tensor:
        a, b = x[self.segments[:, 0]], x[self.segments[:, 1]]
        w = self.weights.to(x.device, x.dtype)[None, :, None]
        return (a[:, None] + w * (b - a)[:, None]).reshape(-1, 3)

    def distances(self, x: torch.Tensor, ctx: StepContext) -> torch.Tensor:
        p = self.points(x)
        return torch.stack([o.sdf(p, ctx) for o in self.tubes]).max(0).values

    def energy(self, x: torch.Tensor, ctx: StepContext) -> torch.Tensor:
        k = self.k * float(ctx.controls.get("contact_scale", 1.0))  # type: ignore[arg-type]
        return k * (self.r - self.distances(x, ctx)).clamp_min(0).pow(3).sum()


# ---------------------------------------------------------------------------------------
# running suture closing a wound gap


@register("suture_close", "A running suture pulled tight closes a wound gap between two pads")
def suture_close(params: dict[str, Any], gen: torch.Generator) -> Problem:
    """Two tissue pads (outer faces fixed, resting on a support plane) with a 3-6 mm gap.

    The thread zigzags across the gap through 3-5 bites per side at the top surface, 4 mm
    from the wound edges. Its first end is knotted to the first bite; its last two vertices
    are pulled 10-25 mm away along +x in 0.6 s, so the thread slides through the bites and
    the gap closes. The pads touch each other through pair contact. The thread does not
    contact the tissue except at the bites (it can pass through the pad surface).
    """
    dev = device_of(params)
    gap = pick(params, "gap", gen, 0.003, 0.006)
    bites = int(pick(params, "bites", gen, 3, 5.999))
    nx, nz, dy = 6, 3, 0.0035
    ny = 2 * bites + 3
    size = (0.02, (ny - 1) * dy, 0.008)
    young = pick(params, "young", gen, 1e4, 6e4, log=True)
    poisson = pick(params, "poisson", gen, 0.45, 0.49)
    pads = []
    for name, x0 in (("pad_left", -gap / 2 - size[0]), ("pad_right", gap / 2)):
        pts, tets = box_tets(nx, ny, nz, size, origin=(x0, -size[1] / 2, 0.0))
        outer = (pts[:, 0] - (x0 if name == "pad_left" else x0 + size[0])).abs() < 1e-7
        pads.append(
            Body(name, pts.to(dev), tets=tets.to(dev), pinned=outer.to(dev), density=TISSUE_DENSITY)
        )
    left, right = pads
    hx = size[0] / (nx - 1)

    def vertex(body: Body, x: float, y: float) -> int:
        target = torch.tensor([x, y, size[2]], device=dev)
        return int((body.rest - target).norm(dim=-1).argmin())

    y0 = -size[1] / 2 + dy
    lv = [vertex(left, -gap / 2 - hx, y0 + 2 * k * dy) for k in range(bites)]
    rv = [vertex(right, gap / 2 + hx, y0 + (2 * k + 1) * dy) for k in range(bites)]
    corners = []
    for k in range(bites):
        corners += [left.rest[lv[k]], right.rest[rv[k]]]
    lift = torch.tensor([0.0, 0.0, 0.004], device=dev)
    exit1 = right.rest[rv[-1]] + torch.tensor([0.006, 0.0, 0.0], device=dev) + lift
    corners += [exit1, exit1 + torch.tensor([0.02, 0.0, 0.0], device=dev)]
    spacing = pick(params, "spacing", gen, 0.001, 0.0015)
    legs = [
        resample_curve(torch.stack((p, q)).cpu(), spacing)
        for p, q in zip(corners[:-1], corners[1:], strict=True)
    ]
    thread_pts = torch.cat([legs[0]] + [leg[1:] for leg in legs[1:]]).to(dev)
    n_t = thread_pts.shape[0]
    thread_pinned = torch.zeros(n_t, dtype=torch.bool, device=dev)
    thread_pinned[-2:] = True
    d = pick(params, "thread_diameter", gen, 2e-4, 5e-4)
    area, inertia = math.pi * d * d / 4, math.pi * d**4 / 64
    thread = Body(
        "thread",
        thread_pts,
        segments=polyline(thread_pts).to(dev),
        pinned=thread_pinned,
        density=905.0 * area,
    )
    scene = Scene([left, right, thread])
    tissue = Scene([left, right])  # same vertex numbering for the first two bodies
    off_r, off_t = scene.offsets[1], scene.offsets[2]
    mu, lam = lame(young, poisson)
    solid = SolidHyperelastic(scene, scene.tets, mu=mu, lam=lam)
    thread_e = pick(params, "thread_young", gen, 1e9, 5e9, log=True)
    rod = RodElastic(scene, scene.segments, thread_e * area, thread_e * inertia)
    bite_pts = torch.tensor(lv[1:] + [v + off_r for v in rv], device=dev)
    stitch = SlidingStitch(
        bite_pts, scene.segments, pick(params, "bite_stiffness", gen, 500.0, 5e3, log=True)
    )
    knot = Springs(pairs=torch.tensor([[lv[0], off_t]], device=dev), stiffness=stitch.k)
    knot.name = "knot"
    radius = 5e-4
    force = pick(params, "contact_force", gen, 0.05, 0.3)
    pair = PairContact(
        tissue, radius=radius, query_radius=3 * radius, stiffness=contact_stiffness(force, radius)
    )
    support = Obstacle(
        "support",
        "plane",
        {"point": _vec((0.0, 0.0, -radius), dev), "normal": _vec((0.0, 0.0, 1.0), dev)},
    )
    tissue_v = torch.arange(off_t, device=dev)
    floor = named(
        ObstacleContact(
            [support],
            tissue_v,
            radius=radius,
            stiffness=contact_stiffness(force, radius),
            friction=0.3,
        ),
        "support_contact",
    )
    pull = pick(params, "pull", gen, 0.01, 0.025)
    ends = thread_pts[thread_pinned].clone()
    direction = torch.tensor([1.0, 0.0, 0.0], device=dev)

    def targets(t: float) -> torch.Tensor:
        return torch.cat(
            (
                left.rest[left.pinned],
                right.rest[right.pinned],
                ends + pull * smoothstep(t, 0.0, 0.6) * direction,
            )
        )

    edge_l = torch.nonzero(
        ((left.rest[:, 0] - (-gap / 2)).abs() < 1e-7) & (left.rest[:, 2] > size[2] - 1e-7)
    ).flatten()
    edge_r = (
        torch.nonzero(
            ((right.rest[:, 0] - gap / 2).abs() < 1e-7) & (right.rest[:, 2] > size[2] - 1e-7)
        ).flatten()
        + off_r
    )
    tail = scene.segments[-3:-1]

    def gap_mm(x: torch.Tensor, ctx: StepContext) -> float:
        return 1000.0 * float(x[edge_r, 0].mean() - x[edge_l, 0].mean())

    def tension(x: torch.Tensor, ctx: StepContext) -> float:
        return float(rod_tension(x, tail, rod.length0[-3:-1], rod.k_stretch).mean())

    def von_mises(x: torch.Tensor, ctx: StepContext) -> float:
        return float(max_von_mises(solid, x)) / 1000.0

    def bite_slip(x: torch.Tensor, ctx: StepContext) -> float:
        return 1000.0 * float(stitch.squared_distances(x).sqrt().max())

    return Problem(
        "suture_close",
        scene,
        [solid, rod, stitch, knot, pair, floor],
        dt=float(params.get("dt", DT)),
        steps=int(params.get("steps", 90)),
        pinned_targets=targets,
        obstacles=[support],
        signal_fns={
            "wound_gap_mm": gap_mm,
            "thread_tension_n": tension,
            "max_von_mises_kpa": von_mises,
            "bite_offset_mm": bite_slip,
        },
        meta={
            "domain": "surgical",
            "units": "SI",
            "rod_radius": d / 2,
            "young_pa": young,
            "thread_young_pa": thread_e,
        },
    )


# registers guidewire_insertion in PROBLEMS
from . import guidewire as _guidewire  # noqa: E402, F401
