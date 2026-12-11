"""Items added for Reviewer 3 (round 2): tuned heuristic H, Holm-Bonferroni adjustment, terrain-class variants."""

import numpy as np
import pytest

from pplcog.params import ROVER_UPDATED, preset
from pplcog.sim.cog_controllers import PhaseHeuristic, delta_max_for_run, feedforward_xi
from pplcog.sim.experiment import CONDITIONS, holm
from pplcog.sim.learning import HeuristicArtefact, StageAArtefact, soil_population, strata
from pplcog.sim.locomotion import PhaseState
from pplcog.sim.params_sim import sim_params
from pplcog.sim.simulate import run_episode
from pplcog.sim.wheel_soil import WheelTable

RV, ACT, _ = preset("updated")
P = sim_params("updated")


def _zero(slopes=(0.0, 10.0, 20.0, 30.0)):
    z = np.zeros(len(slopes))
    return HeuristicArtefact(np.array(slopes), z, z.copy(), z.copy(), z.copy())


def test_holm_hand_example():
    adj = holm([0.01, 0.04, 0.03, np.nan])
    np.testing.assert_allclose(adj[:3], [0.03, 0.06, 0.06])
    assert np.isnan(adj[3])


def test_holm_is_monotone_and_capped():
    p = np.array([0.5, 0.001, 0.2, 0.9, 0.04])
    adj = holm(p)
    order = np.argsort(p)
    assert np.all(np.diff(adj[order]) >= -1e-15)
    assert np.all(adj >= p) and np.all(adj <= 1.0)


def test_heuristic_condition_is_listed():
    assert "H" in CONDITIONS


def test_heuristic_offsets_interpolate_and_hold():
    h = HeuristicArtefact(np.array([0.0, 10.0, 20.0]), np.array([0.0, 0.1, 0.0]), np.array([-0.1, 0.0, 0.0]),
                          np.zeros(3), np.zeros(3))
    assert h.g(1, 5.0) == pytest.approx(0.05)
    assert h.g(1, 35.0) == pytest.approx(0.0)
    assert h.g(0, -5.0) == pytest.approx(-0.1)


def test_heuristic_without_offset_is_the_physics_set_point():
    theta = np.radians(10.0)
    for art in (None, _zero()):
        c = PhaseHeuristic(RV, theta, P, art)
        for phase in (1, 2, 3, 4):
            ps = PhaseState(phase=phase, cycle=0, s=0.5, L_ref=RV.L_min, Ldot_ref=0.0, anchor=None, driver=None,
                            boundary=False)
            assert c.xi_ref(ps, RV.L_min, theta) == pytest.approx(feedforward_xi(RV.L_min, theta, RV))


def test_heuristic_offsets_bounded_by_envelope():
    theta = np.radians(10.0)
    Dm = delta_max_for_run(RV, theta, P)
    big = HeuristicArtefact(np.array([10.0]), np.array([10 * Dm]), np.array([-10 * Dm]), np.zeros(1), np.zeros(1))
    c = PhaseHeuristic(RV, theta, P, big)
    assert 0 < c.dx[1] <= Dm and -Dm <= c.dx[0] < 0


def test_zero_heuristic_run_equals_b3():
    soil = soil_population(P, rv=RV)[40]
    tab = WheelTable.build(soil, RV, P)
    theta = np.radians(10.0)
    h = run_episode(RV, ACT, P, soil, theta, "H", artefact=_zero(), n_cycles=2, tab=tab, seed=3)
    b = run_episode(RV, ACT, P, soil, theta, "B3", artefact=None, n_cycles=2, tab=tab, seed=3)
    assert h.d == pytest.approx(b.d) and h.cot == pytest.approx(b.cot) and h.completed == b.completed


def test_single_class_strata_and_slope_only_table():
    labels, cuts = strata(np.array([0.3, 0.1, 0.2]), 1)
    assert cuts.size == 0 and np.all(labels == 0)
    table = {(0, 0): 0.1, (0, 1): 0.2}
    art = StageAArtefact(None, table, np.array([0.0, 10.0, 20.0]), cuts, np.nan, np.nan, {})
    assert art.classify({}, np.radians(5.0)) == 0
    assert art.set_point(0, np.radians(15.0)) == 0.2


def test_updated_rover_is_the_one_under_test():
    assert RV is ROVER_UPDATED


def test_soil_rejection_keeps_the_submitted_population():
    rv_s, _, _ = preset("submitted")
    p_s = sim_params("submitted")
    info = {}
    filtered = soil_population(p_s, rv=rv_s, info=info)
    assert info["rejected"] == 0
    assert [s.k_phi for s in filtered] == [s.k_phi for s in soil_population(p_s)]


def test_updated_population_is_inside_the_wheel_table():
    from pplcog.sim.learning import soil_valid
    info = {}
    soils = soil_population(P, rv=RV, info=info)
    assert len(soils) == P.n_soils and info["rejected"] > 0
    assert all(soil_valid(s, RV, P) for s in soils)
