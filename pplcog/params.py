"""Parameters of the study with a provenance record for every value.

All quantities are SI (m, kg, s, N, Pa, rad) unless a field name says otherwise.
The source tags are: photo (Fig. 1a of the manuscript, labelled 0/96/192/288 mm rail),
sibling (published rovers HFI24 / SFI25 of the same laboratory), literature,
assumed, manuscript (a design choice stated in the paper), study (design of this evaluation),
measured (Qingze He's parameter sheet of the built rover, 2026-11-29, wheel correction 2026-12-04),
datasheet (component datasheets quoted on that sheet).

Two rover presets exist (PRESETS): "updated", the built rover with the corrected wheels and the default of every entry point
since 2026-12-09, and "submitted", the estimated 12 kg rover behind the submitted results (full_run9).
"""

from __future__ import annotations

from dataclasses import dataclass, field, fields, replace
from math import radians
from typing import Literal, Mapping

import numpy as np

Source = Literal["photo", "sibling", "literature", "assumed", "manuscript", "study", "measured", "datasheet"]


@dataclass(frozen=True)
class Prov:
    """Provenance of one parameter."""

    symbol: str
    unit: str
    source: Source
    note: str = ""


@dataclass(frozen=True)
class Rover:
    M: float = 12.0            # total mass
    f: float = 0.3             # movable mass fraction m_m / M (swept)
    f_pair: float = 0.12       # mass of one wheel pair / M
    L_max: float = 0.52        # extended wheelbase
    stroke: float = 0.12       # wheelbase change per phase; L_min = L_max - stroke
    r: float = 0.135           # wheel radius
    b: float = 0.10            # wheel width
    rail_on: Literal["rear", "front"] = "rear"   # pair to which chassis and rail are fixed
    rail_start: float = 0.116  # xi of rail position 0 mm from the rail_on contact; default centres the rail at L_max
    rail_len: float = 0.288    # rail travel
    xi_body: float = 0.26      # body CoG in the rail-fixed frame
    h_body: float = 0.26       # body CoG height above the contact line
    h_rail: float = 0.38       # rail height above the contact line
    N_min_frac: float = 0.10   # N_min = N_min_frac * M g
    g: float = 9.81

    @property
    def m_m(self) -> float:
        return self.f * self.M

    @property
    def m_pair(self) -> float:
        return self.f_pair * self.M

    @property
    def m_body(self) -> float:
        return self.M - self.m_m - 2 * self.m_pair

    @property
    def m_b(self) -> float:
        """Chassis mass without the movable mass (Eq. 1 of the manuscript)."""
        return self.M - self.m_m

    @property
    def L_min(self) -> float:
        return self.L_max - self.stroke

    @property
    def N_min(self) -> float:
        return self.N_min_frac * self.M * self.g

    @property
    def rail_lo(self) -> float:
        return self.rail_start

    @property
    def rail_hi(self) -> float:
        return self.rail_start + self.rail_len

    def with_f(self, f: float) -> "Rover":
        return replace(self, f=f)


def rover_from_base_cog(base: Rover, m_m: float, xi_base: float, h_base: float, h_mass: float, **kw) -> Rover:
    """Rover whose chassis CoG is given for the base (chassis plus both wheel pairs, without the movable mass).

    The 3D page (docs/viz) parametrises the rover this way: base CoG height h_base, the movable mass at
    h_mass on the rail. ``xi_base`` is the body CoG (chassis without the pairs) from the rear contact, as on the
    page. Rover keeps the body-only height h_body, with the pairs at wheel-centre height r, so
    m_body h_body + 2 m_pair r = m_b h_base."""
    rv = replace(base, **kw)
    rv = replace(rv, f=m_m / rv.M, h_rail=h_mass, xi_body=xi_base)
    h_body = (rv.m_b * h_base - 2 * rv.m_pair * rv.r) / rv.m_body
    return replace(rv, h_body=h_body)


# Updated rover: parameter sheet of the built rover (2026-11-29) with the wheel correction of 2026-12-04;
# the "Updated" preset of docs/viz.
# 21.9 kg, 5 kg movable mass fixed by hand (no rail actuator in the build), r 85 mm, b 60 mm, base CoG 203 mm.
ROVER_UPDATED = rover_from_base_cog(
    Rover(), m_m=5.0, xi_base=0.174, h_base=0.203, h_mass=0.31,
    M=21.9, f_pair=0.12, r=0.085, b=0.060, L_max=0.375, stroke=0.180,
    rail_on="rear", rail_start=-0.111, rail_len=0.507)


@dataclass(frozen=True)
class Soil:
    k_c: float = 0.99e3        # Bekker cohesive modulus, N/m^(n+1)
    k_phi: float = 1528.43e3   # Bekker frictional modulus, N/m^(n+2)
    n: float = 1.10            # sinkage exponent
    c: float = 761.8           # cohesion, Pa
    phi_s: float = radians(22.3)  # internal friction angle
    K: float = 0.01            # shear deformation modulus, m
    slip_ref: float = 0.5      # reference slip at which H_max is evaluated (PPL drives at high slip)
    ranges: Mapping[str, tuple[float, float]] = field(default_factory=lambda: {
        "k_c": (0.5e3, 2.0e3),
        "k_phi": (0.75e6, 3.0e6),
        "n": (0.9, 1.3),
        "c": (380.0, 1140.0),
        "phi_s": (radians(20.0), radians(30.0)),
        "K": (0.001, 0.025),
    })
    log_uniform: frozenset = frozenset({"k_c", "k_phi", "K"})


@dataclass(frozen=True)
class Actuator:
    tau: float = 0.3           # first-order tracking time constant
    v_max: float = 0.30        # rail speed limit
    a_max: float = 2.0         # rail acceleration limit
    T_phase: float = 2.0       # duration of one PPL phase
    dt: float = 2e-3           # integration step
    Kp: float = 0.10           # PI gain on the load fraction error, m per unit
    Ki: float = 0.20           # PI integral gain, m per unit per s
    mismatch: float = 0.03     # actual body CoG offset relative to nominal, fraction of L (plant mismatch for PI)


ACTUATOR_UPDATED = Actuator(T_phase=2.5)   # "Updated" preset of docs/viz; rail actuator values are a proposed design


@dataclass(frozen=True)
class Study:
    f_list: tuple[float, ...] = (0.2, 0.3, 0.4, 0.5)
    f_ref: float = 0.3
    theta_deg: np.ndarray = field(default_factory=lambda: np.arange(0.0, 35.01, 0.5))
    theta_ref_deg: float = 20.0
    rho_star: float = 1.0
    h_rail_over_L: tuple[float, ...] = (0.5, 0.7, 0.9)
    seed: int = 20261001
    n_mc: int = 200
    n_cycles: int = 3
    theta_mc_deg: np.ndarray = field(default_factory=lambda: np.arange(0.0, 30.01, 2.5))
    rail_start_sweep: tuple[float, ...] = (0.05, 0.116, 0.182)   # rail zero at rear axle / centred / rail end at front axle
    # geometric uncertainty of the nominal rover that the learned residual must cover
    geom_ranges: Mapping[str, tuple[float, float]] = field(default_factory=lambda: {
        "h_rail": (0.8 * 0.38, 1.2 * 0.38),
        "xi_body": (0.26 - 0.03 * 0.52, 0.26 + 0.03 * 0.52),
        "f_pair": (0.08, 0.16),
    })


F_MEASURED = round(5.0 / 21.9, 3)   # movable mass fraction of the updated rover, 5 kg of 21.9 kg

# Study of the updated rover: the mass fraction is centred on the measured value, the rail placement is
# swept +-50 mm around the 3D page's assumption, and the geometric uncertainty is centred on the updated values.
STUDY_UPDATED = Study(
    f_list=(0.15, F_MEASURED, 0.3, 0.4), f_ref=F_MEASURED,
    rail_start_sweep=(ROVER_UPDATED.rail_start - 0.05, ROVER_UPDATED.rail_start, ROVER_UPDATED.rail_start + 0.05),
    geom_ranges={"h_rail": (0.8 * ROVER_UPDATED.h_rail, 1.2 * ROVER_UPDATED.h_rail),
                 "xi_body": (ROVER_UPDATED.xi_body - 0.03 * ROVER_UPDATED.L_max,
                             ROVER_UPDATED.xi_body + 0.03 * ROVER_UPDATED.L_max),
                 "f_pair": (0.08, 0.16)})


# ---------------------------------------------------------------------------
# Provenance registry: one entry per dataclass field.

PROVENANCE: dict[str, Prov] = {
    # Rover
    "Rover.M": Prov("M", "kg", "sibling", "SFI25 rover 120.5 N (12.3 kg); illustrative only"),
    "Rover.f": Prov(r"f = m_m/M", "-", "manuscript", "'substantial fraction'; swept 0.2 to 0.5"),
    "Rover.f_pair": Prov(r"m_{pair}/M", "-", "assumed", "each wheel pair with motors"),
    "Rover.L_max": Prov(r"L_{max}", "m", "photo", "wheel-centre spacing from the Fig. 1a scale, +-20 %"),
    "Rover.stroke": Prov(r"L_{max}-L_{min}", "m", "sibling", "HFI24 120 mm; SFI25 80 mm"),
    "Rover.r": Prov("r", "m", "photo", "wheel diameter 250 to 300 mm from the Fig. 1a scale"),
    "Rover.b": Prov("b", "m", "assumed", "wheel width, not visible in the side view"),
    "Rover.rail_on": Prov("rail frame", "-", "assumed", "chassis and rail fixed to this pair; both evaluated"),
    "Rover.rail_start": Prov(r"\xi_{rail,0}", "m", "assumed", "rail centred on the chassis at L_max; photo shows the rail zero near one axle, swept 0.05 to 0.182"),
    "Rover.rail_len": Prov("R", "m", "photo", "labelled 0, 96, 192, 288 mm"),
    "Rover.xi_body": Prov(r"\xi_b", "m", "assumed", "body CoG at mid-chassis at L_max"),
    "Rover.h_body": Prov("h_b", "m", "assumed", "about wheel top height"),
    "Rover.h_rail": Prov("h_{rail}", "m", "photo", "+-20 %; sensitivity sweep 0.5 to 0.9 L"),
    "Rover.N_min_frac": Prov(r"N_{min}/(Mg)", "-", "manuscript", "design choice for the stability margin"),
    "Rover.g": Prov("g", "m/s^2", "literature", ""),
    # Soil
    "Soil.k_c": Prov("k_c", "N/m^(n+1)", "literature", "Wong 2008 dry sand; fallback, not measured for silica sand No. 5"),
    "Soil.k_phi": Prov(r"k_\phi", "N/m^(n+2)", "literature", "Wong 2008 dry sand; fallback"),
    "Soil.n": Prov("n", "-", "literature", "Wong 2008 dry sand; fallback"),
    "Soil.c": Prov("c", "Pa", "literature", "silica sand No. 5, SFI25 Table 4 (unit printed as N/m3, read as Pa)"),
    "Soil.phi_s": Prov(r"\phi_s", "rad", "literature", "silica sand No. 5, 22.3 deg, SFI25 Table 4 after Matsumoto 2013"),
    "Soil.K": Prov("K", "m", "literature", "Wong 2008 range 0.001 to 0.025 m as quoted in SFI25 Table 4, log-midpoint"),
    "Soil.slip_ref": Prov("s_{ref}", "-", "assumed", "slip at which H_max is evaluated"),
    # Actuator
    "Actuator.tau": Prov(r"\tau", "s", "assumed", "stepper position loop"),
    "Actuator.v_max": Prov("v_{max}", "m/s", "assumed", "mass crosses the rail within one phase"),
    "Actuator.a_max": Prov("a_{max}", "m/s^2", "assumed", ""),
    "Actuator.T_phase": Prov("T_{phase}", "s", "assumed", ""),
    "Actuator.dt": Prov(r"\Delta t", "s", "study", "integration step"),
    "Actuator.Kp": Prov("K_p", "m", "assumed", "PI on the load fraction"),
    "Actuator.Ki": Prov("K_i", "m/s", "assumed", "PI on the load fraction"),
    "Actuator.mismatch": Prov(r"\delta x_b/L", "-", "study", "plant mismatch that gives the PI a task"),
    # Study
    "Study.rho_star": Prov(r"\rho^\ast", "-", "manuscript", "target load ratio"),
    "Study.theta_ref_deg": Prov(r"\theta_{ref}", "deg", "study", ""),
    "Study.seed": Prov("seed", "-", "study", "Monte Carlo seed"),
    "Study.n_mc": Prov("n_{MC}", "-", "study", "soil samples"),
    "Study.n_cycles": Prov("cycles", "-", "study", "simulated PPL cycles"),
    "Study.n_mc": Prov("n_{MC}", "-", "study", "soil and geometry samples"),
}


SHEET = "parameter sheet of the built rover (Q. He, 2026-11-29)"

# Entries that differ for the updated rover. Values the sheet does not define keep the 3D page's
# assumption (docs/viz) and are marked assumed.
PROVENANCE_UPDATED: dict[str, Prov] = {
    "Rover.M": Prov("M", "kg", "measured", SHEET + ": 16.93 kg weighed plus the 5 kg movable mass"),
    "Rover.f": Prov(r"f = m_m/M", "-", "measured", "5 kg movable mass; set by hand, no rail actuator fitted"),
    "Rover.f_pair": Prov(r"m_{pair}/M", "-", "assumed", "sheet: integrated chassis, not separated; 3D page value"),
    "Rover.L_max": Prov(r"L_{max}", "m", "measured", SHEET),
    "Rover.stroke": Prov(r"L_{max}-L_{min}", "m", "measured", SHEET + ": wheelbase 195 to 375 mm; stroke used in trials not stated"),
    "Rover.r": Prov("r", "m", "measured", "wheel diameter 170 mm (correction of 2026-12-04)"),
    "Rover.b": Prov("b", "m", "measured", "wheel width 60 mm (correction of 2026-12-04)"),
    "Rover.rail_on": Prov("rail frame", "-", "assumed", "chassis and rail fixed to the rear pair; not stated on the sheet"),
    "Rover.rail_start": Prov(r"\xi_{rail,0}", "m", "assumed", "rail zero 111 mm behind the rear contact (3D page); swept +-50 mm"),
    "Rover.rail_len": Prov("R", "m", "measured", SHEET + ": 507 mm usable of a 530 mm rail"),
    "Rover.xi_body": Prov(r"\xi_b", "m", "measured", "from the measured front-load fraction 0.488 at L = 360 mm, pairs at the contacts"),
    "Rover.h_body": Prov("h_b", "m", "measured", "from the base CoG height 203 mm (inclined weighing, corrected 2026-12-04), pairs at r"),
    "Rover.h_rail": Prov("h_{rail}", "m", "assumed", "CoG of the movable mass; mounting plane 282 mm measured, 310 mm assumed"),
    "Actuator.tau": Prov(r"\tau", "s", "assumed", "proposed rail actuator; none fitted"),
    "Actuator.v_max": Prov("v_{max}", "m/s", "assumed", "proposed rail actuator; none fitted"),
    "Actuator.a_max": Prov("a_{max}", "m/s^2", "assumed", "proposed rail actuator; none fitted"),
    "Actuator.T_phase": Prov("T_{phase}", "s", "study", "peak wheelbase rate of the 180 mm stroke below the 115 mm/s no-load speed (datasheet)"),
    "Study.f_list": Prov("f", "-", "study", "swept around the measured 0.228"),
}

PRESET_NAMES = ("updated", "submitted")
DEFAULT_PRESET = "updated"


def preset(name: str = DEFAULT_PRESET) -> tuple[Rover, Actuator, Study]:
    """Rover, actuator, and study of a named preset."""
    if name == "updated":
        return ROVER_UPDATED, ACTUATOR_UPDATED, STUDY_UPDATED
    if name == "submitted":
        return Rover(), Actuator(), Study()
    raise ValueError(f"unknown preset {name!r}; choose from {PRESET_NAMES}")


def provenance(name: str = DEFAULT_PRESET) -> dict[str, Prov]:
    """Provenance registry of a named preset."""
    if name not in PRESET_NAMES:
        raise ValueError(f"unknown preset {name!r}")
    return {**PROVENANCE, **PROVENANCE_UPDATED} if name == "updated" else dict(PROVENANCE)


def provenance_rows(rv: Rover, soil: Soil, act: Actuator, st: Study, preset_name: str = "submitted") -> list[dict]:
    """Rows for the parameter table, values read from the live dataclass instances."""
    PROVENANCE = provenance(preset_name)  # noqa: N806 (local registry of the preset)
    rows = []
    for obj, name in ((rv, "Rover"), (soil, "Soil"), (act, "Actuator"), (st, "Study")):
        for fld in fields(obj):
            key = f"{name}.{fld.name}"
            if key not in PROVENANCE:
                continue
            p = PROVENANCE[key]
            val = getattr(obj, fld.name)
            rows.append({"key": key, "symbol": p.symbol, "value": val, "unit": p.unit,
                         "source": p.source, "note": p.note})
    return rows
