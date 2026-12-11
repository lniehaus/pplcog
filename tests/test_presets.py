"""Rover presets: the updated rover is the default, the submitted rover stays reproducible."""

import numpy as np
import pytest

from pplcog.frame import h_cog, x_body
from pplcog.params import (ACTUATOR_UPDATED, DEFAULT_PRESET, ROVER_UPDATED, STUDY_UPDATED, Actuator, Rover, Soil,
                           Study, preset, provenance_rows)
from pplcog.sim.learning import soil_population
from pplcog.sim.params_sim import SIM_UPDATED, SimParams, sim_params
from pplcog.sim.wheel_soil import WheelTable


def test_default_is_the_updated_rover():
    assert DEFAULT_PRESET == "updated"
    rv, act, st = preset()
    assert rv is ROVER_UPDATED and act is ACTUATOR_UPDATED and st is STUDY_UPDATED
    rv, act, st = preset("submitted")
    assert rv == Rover() and act == Actuator() and st.f_list == Study().f_list


def test_sim_params_of_the_presets():
    assert sim_params("submitted") == SimParams()
    p = sim_params("updated", k_bull=0.5)
    assert p.k_bull == 0.5 and all(getattr(p, k) == v for k, v in SIM_UPDATED.items())
    with pytest.raises(ValueError):
        sim_params("unknown")


def test_provenance_marks_measured_values():
    rv, act, st = preset("updated")
    src = {r["key"]: r["source"] for r in provenance_rows(rv, Soil(), act, st, "updated")}
    for k in ("Rover.M", "Rover.f", "Rover.r", "Rover.b", "Rover.L_max", "Rover.rail_len"):
        assert src[k] == "measured"
    assert src["Actuator.tau"] == "assumed"   # no rail actuator is fitted
    old = {r["key"]: r["source"] for r in provenance_rows(Rover(), Soil(), Actuator(), Study())}
    assert old["Rover.M"] == "sibling"


def test_study_matches_the_measured_rover():
    assert STUDY_UPDATED.f_ref == pytest.approx(ROVER_UPDATED.f, abs=1e-3)
    assert STUDY_UPDATED.f_ref in STUDY_UPDATED.f_list
    assert STUDY_UPDATED.rail_start_sweep[1] == ROVER_UPDATED.rail_start


def test_peak_wheelbase_rate_within_actuator():
    """The cosine wheelbase profile peaks at pi * stroke / (2 T_phase); it must not exceed vL_max."""
    rv, act, _ = preset("updated")
    assert np.pi * rv.stroke / (2 * act.T_phase) <= sim_params("updated").vL_max


def test_level_load_inside_wheel_table_for_every_soil():
    """At the static level load Mg/4 per wheel, no soil of the main population leaves the wheel table."""
    rv, p = ROVER_UPDATED, sim_params("updated")
    W = rv.M * rv.g / 4
    for soil in soil_population(p):
        tab = WheelTable.build(soil, rv, p)
        assert not tab.at_limit(W, 0.0)
        assert tab.sinkage(W, 0.0) < p.z_max_frac * rv.r


def _page_balance_limit_deg(L, M, mm, fp, rail0, rail, xiB, hB, hM):
    """Quasi-static balance limit of the 3D page (docs/viz/index.html, limEq) from its own parametrisation."""
    mb = M - mm; mp = fp * M; mbody = mb - 2 * mp
    xb = (mp * L + mbody * xiB) / mb
    h = (mb * hB + mm * hM) / M
    return np.degrees(np.arctan(((mm * (rail0 + rail) + mb * xb) / M - L / 2) / h))


def test_updated_rover_matches_viz_page():
    """The page's "Updated" preset (base CoG height, rail offset, unit split) describes the same rover."""
    rv = ROVER_UPDATED
    page = dict(M=21.9, mm=5.0, fp=0.12, rail0=-0.111, rail=0.507, xiB=0.174, hB=0.203, hM=0.31)
    for L in (rv.L_max, rv.L_min):
        ours = np.degrees(np.arctan(((rv.m_m * rv.rail_hi + rv.m_b * x_body(L, rv)) / rv.M - L / 2) / h_cog(rv)))
        assert abs(ours - _page_balance_limit_deg(L, **page)) < 0.5
    assert rv.L_min == pytest.approx(0.195) and rv.m_m == pytest.approx(5.0)
    assert rv.r == pytest.approx(0.085) and rv.b == pytest.approx(0.060)
