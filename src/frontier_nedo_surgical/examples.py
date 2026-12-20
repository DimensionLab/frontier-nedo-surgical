# SPDX-License-Identifier: Apache-2.0
"""Interactive examples of the surgical extension: a probe on a liver lobe, and a guidewire
pushed and rolled through a bending vessel (``frontier.examples`` entry point).

Inputs are in the units an engineer reads (mm, kPa, mm/s) and converted to the scenario's SI
parameters here. Estimated run times (``est_seconds_gpu``) are CPU measurements scaled by 0.5
for a GPU worker: the wall time of the default level baked on an Apple M1 Max (4 threads, on a
machine heavily shared with other jobs), the other levels scaled by their unknowns (by their
step count where only the time step changes). Estimates, not GPU measurements.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from frontier.examples import ExampleSpec, Level, ModelRef, Param, Rollout
from frontier.examples.capture import Out
from frontier_nedo.examples import learned_step, looks, run_problem
from frontier_nedo.web import WebSetup, term

ORGAN_MODEL = ModelRef("frontier_nedo_surgical", "models/organ.pt")
GUIDEWIRE_MODEL = ModelRef("frontier_nedo_surgical", "models/guidewire.pt")

# -- organ probe ---------------------------------------------------------------------------


def _organ(
    spec: ExampleSpec, params: dict[str, Any], level: Level, progress: Callable[[float], None]
) -> Rollout:
    return run_problem(
        spec,
        params,
        level,
        progress,
        problem="surgical/organ_probe",
        problem_params={
            # the liver lobe of the showcase render and the model's evaluation case
            "size": 0.06,
            "aspect_y": 0.7,
            "aspect_z": 0.45,
            "poisson": 0.47,
            "ligament_stiffness": 20.0,
            "contact_force": 0.5,
            "probe_radius": 0.005,
            "probe_tilt": 0.25,
            "friction": 0.2,
            "surface_samples": 3,
            "young": params["young"] * 1e3,
            "probe_force": params["probe_force"],
            "probe_x": params["probe_x"],
            "probe_y": params["probe_y"],
            "indent": params["indent"] * 1e-3,
            "sweep": params["sweep"] * 1e-3,
            "steps": 72,  # 0.6 s: 0.3 s indentation, 0.3 s sweep
        },
        # learned only with 20 iterations: the model reaches ratio 1e-2 in 17 (scoreboard,
        # medical2); 10 stop at 0.05-0.9 on this mesh and fall back on a third of the steps
        stepper=lambda model: learned_step(model, 20),
        fields=[
            Out("displacement", "mm", scale=1e3),
            Out("von_mises", "kPa", scale=1e-3),
            Out("hydrostatic_pressure", "kPa", scale=1e-3, diverging=True),
            Out("strain_energy_density", "J/m³"),
            Out("volume_ratio", "", diverging=True, centre=1.0),
            Out("obstacle_contact_force", "N"),
        ],
        signals=[
            Out("probe/force", "N", source="instrument_force_n"),
            Out("probe/min_distance", "mm", source="instrument_min_distance_mm"),
            Out("organ/max_von_mises", "kPa", source="max_von_mises_kpa"),
            Out("organ/max_displacement", "mm", source="displacement_max", scale=1e3),
        ],
    )


def _organ_young(problem: Any, kpa: Any) -> None:
    from .scenarios import lame

    solid = term(problem, "solid")
    solid.mu, solid.lam = lame(kpa * 1e3, problem.meta["poisson"])


def _organ_probe_force(problem: Any, newtons: Any) -> None:
    from .scenarios import contact_stiffness

    tool = term(problem, "probe_contact")
    k = contact_stiffness(newtons, tool.r)
    tool.k = k
    term(problem, "surface_samples").k = k


#: in the browser: tissue stiffness and the probe's force are graph inputs, the indentation
#: and the sweep move the probe (its schedule is affine in both); where the probe presses
#: changes the start geometry and stays at its default
ORGAN_WEB = WebSetup(
    levels=("coarse", "medium"),
    runtime={"young": _organ_young, "probe_force": _organ_probe_force},
    schedule={"indent": 2, "sweep": 2},
)


ORGAN_PROBE = ExampleSpec(
    id="organ-probe",
    title="Liver lobe under a laparoscopic probe",
    summary="A laparoscopic probe indents a liver lobe and sweeps sideways.",
    description=(
        "A blunt 10 mm probe indents a liver lobe held by its ligaments, then sweeps "
        "sideways. Change where it presses, how deep and how stiff the tissue is."
    ),
    params=(
        Param(
            "probe_force",
            "Probe design force",
            "N",
            "float",
            2.0,
            min=0.5,
            max=5.0,
            step=0.1,
            help="Contact force one point of the probe carries before it slips "
            "in; higher is a harder tip.",
        ),
        Param(
            "probe_x",
            "Probe position along the lobe",
            "",
            "float",
            0.15,
            min=-0.4,
            max=0.4,
            step=0.01,
            help="Fraction of the lobe's half-length from its centre.",
        ),
        Param(
            "probe_y",
            "Probe position across the lobe",
            "",
            "float",
            -0.25,
            min=-0.3,
            max=0.3,
            step=0.01,
            help="Fraction of the lobe's half-width from its centre.",
        ),
        Param("indent", "Indentation", "mm", "float", 12.0, min=5.0, max=15.0, step=0.5),
        Param("sweep", "Sweep", "mm", "float", 14.0, min=0.0, max=15.0, step=0.5),
        Param(
            "young",
            "Tissue stiffness (Young's modulus)",
            "kPa",
            "float",
            5.0,
            min=2.0,
            max=20.0,
            step=0.5,
            help="Liver parenchyma is about 2-10 kPa.",
        ),
    ),
    levels=(
        Level("coarse", "Coarse: 7 cells across", {"resolution": 7}, 18.0),
        Level("medium", "Medium: 9 cells across (trained)", {"resolution": 9}, 37.0),
        Level("fine", "Fine: 12 cells across", {"resolution": 12}, 85.0),
        Level("ultra", "Ultra: 15 cells across", {"resolution": 15}, 164.0),
    ),
    default_level="medium",
    fields=(
        "displacement",
        "von_mises",
        "hydrostatic_pressure",
        "strain_energy_density",
        "volume_ratio",
        "obstacle_contact_force",
    ),
    signals=(
        "probe/force",
        "probe/min_distance",
        "organ/max_von_mises",
        "organ/max_displacement",
    ),
    look=looks(organ="tissue", probe="steel", wall="tissue_bed"),
    model=ORGAN_MODEL,
    runner=_organ,
    extension="frontier-nedo-surgical",
    web=ORGAN_WEB.export(),
)

# -- guidewire -----------------------------------------------------------------------------


#: learned iterations per step: the budget the shipped model was fine-tuned with on full
#: insertions (``GUIDEWIRE_ITERATIONS``), which holds ratio 1e-2 on its held-out insertions
#: without the Newton fallback.
GUIDEWIRE_EXAMPLE_ITERATIONS = 20


def _guidewire_step(model: Any) -> Any:
    from .guidewire import step_with_fallback

    def step(problem: Any, state: Any) -> Any:
        return step_with_fallback(model, problem, state, iterations=GUIDEWIRE_EXAMPLE_ITERATIONS)

    return step


def _guidewire_young(problem: Any, gpa: Any) -> None:
    # the rod's stiffnesses scale with the modulus; relative to those it was built with (at
    # the default 75 GPa), so applying it again does not compound
    rod = term(problem, "framed_rod")
    base = rod.__dict__.setdefault("_built", (rod.ea, rod.ei, rod.gj))
    rod.ea, rod.ei, rod.gj = (b * (gpa / 75.0) for b in base)


#: in the browser: wire stiffness and wall friction are graph inputs, the push speed and the
#: hub roll move the hub (one schedule per grid value); the vessel and the J tip change the
#: mesh. The learned step with the refine fallback in place of bounded Newton: the shipped
#: model needs neither on its held-out insertions. It stops at ratio 1e-3, not 1e-2: the
#: example's own steps take all 20 iterations, and stopping at 1e-2 leaves the wire 1.8 mm
#: from them at medium (0.35 mm at 1e-3).
GUIDEWIRE_WEB = WebSetup(
    levels=("coarse", "medium"),
    runtime={
        "young": _guidewire_young,
        "friction": lambda p, mu: setattr(term(p, "obstacle_contact/lumen"), "mu", mu),
    },
    schedule={"speed": 2, "roll_rate": 5},
    iterations=GUIDEWIRE_EXAMPLE_ITERATIONS,
    fallback=0.05,
    target_ratio=1e-3,
)


def _guidewire(
    spec: ExampleSpec, params: dict[str, Any], level: Level, progress: Callable[[float], None]
) -> Rollout:
    dt = float(level.params["dt"])
    return run_problem(
        spec,
        params,
        level,
        progress,
        problem="surgical/guidewire_insertion",
        problem_params={
            # the held-out two-bend case of the shipped model
            "bend_radius_1": 0.02,
            "bend_angle_1": 1.2,
            "bend_radius_2": 0.015,
            "bend_angle_2": 0.8,
            "tip_start": -0.01,
            "speed": params["speed"] * 1e-3,
            "roll_rate": params["roll_rate"],
            "young": params["young"] * 1e9,
            "vessel_radius": params["vessel_radius"] * 1e-3,
            "tip_angle": params["tip_angle"],
            "friction": params["friction"],
            "steps": round(1.5 / dt),  # 1.5 s
        },
        stepper=_guidewire_step,
        fields=[
            Out("displacement", "mm", scale=1e3),
            Out("curvature", "1/m"),
            Out("twist", "rad", diverging=True),
            Out("obstacle_contact_force", "N"),
        ],
        signals=[
            Out("wire/insertion", "mm", source="insertion_mm"),
            Out("wire/hub_roll", "rad", source="hub_roll_rad"),
            Out("wire/tip_twist", "rad", source="tip_twist_rad"),
            Out("wire/tip_force", "N", source="tip_force_n"),
            Out("wire/wall_force", "N", source="wall_force_n"),
            Out("wire/min_gap", "mm", source="min_gap_mm"),
        ],
        only=lambda problem: {"wire": problem.meta["tags"]["centreline"].tolist()},  # type: ignore[attr-defined]
    )


GUIDEWIRE = ExampleSpec(
    id="guidewire",
    title="Guidewire pushed and rolled through two bends",
    summary="A J-tip guidewire is pushed and rolled through a vessel that bends twice.",
    description=(
        "A 0.36 mm nitinol guidewire with a J tip is pushed into a coronary-sized vessel "
        "that bends twice, and its hub is rolled to steer the tip. The shipped learned "
        "solver, with a bounded Newton fallback, solves every step."
    ),
    params=(
        Param("speed", "Push speed", "mm/s", "float", 40.0, min=30.0, max=50.0, step=1.0),
        Param(
            "roll_rate",
            "Hub roll rate",
            "rad/s",
            "float",
            2.0,
            min=0.0,
            max=3.0,
            step=0.1,
            help="The hub starts rolling 0.3 s after the push begins.",
        ),
        Param(
            "young",
            "Wire stiffness (Young's modulus)",
            "GPa",
            "float",
            75.0,
            min=40.0,
            max=90.0,
            step=1.0,
            help="Nitinol is 40-80 GPa; the model is trained at 75.",
        ),
        Param("vessel_radius", "Vessel radius", "mm", "float", 2.0, min=1.5, max=2.5, step=0.05),
        Param("tip_angle", "J-tip bend", "rad", "float", 0.6, min=0.3, max=0.8, step=0.05),
        Param("friction", "Wall friction", "", "float", 0.1, min=0.05, max=0.15, step=0.01),
    ),
    levels=(
        Level("coarse", "Coarse: 30 steps per second", {"dt": 1 / 30}, 61.0),
        Level("medium", "Medium: 60 steps per second (trained)", {"dt": 1 / 60}, 123.0),
        Level("fine", "Fine: 120 steps per second", {"dt": 1 / 120}, 246.0),
    ),
    default_level="medium",
    fields=("displacement", "curvature", "twist", "obstacle_contact_force"),
    signals=(
        "wire/insertion",
        "wire/hub_roll",
        "wire/tip_twist",
        "wire/tip_force",
        "wire/wall_force",
        "wire/min_gap",
    ),
    look=looks(wire="steel", vessel="vessel_wall"),
    model=GUIDEWIRE_MODEL,
    runner=_guidewire,
    extension="frontier-nedo-surgical",
    web=GUIDEWIRE_WEB.export(),
)


def examples() -> list[ExampleSpec]:
    """The examples of ``frontier-nedo-surgical`` (the ``frontier.examples`` entry point)."""
    return [ORGAN_PROBE, GUIDEWIRE]
