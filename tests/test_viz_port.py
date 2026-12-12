"""The 3D page (docs/viz/index.html) runs its own JavaScript port of the Wong-Reece wheel.

These tests run the page's code in Node and compare it with the simulator: the rover preset,
the three silica-sand samples, and the wheel forces W, DP and T. Skipped when Node is not installed.
"""

import json
import re
import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from pplcog.params import Soil, preset
from pplcog.sim.params_sim import SoilWR
from pplcog.sim.wheel_soil import wheel_forces_grid

PAGE = Path(__file__).resolve().parents[1] / "docs" / "viz" / "index.html"
NODE = shutil.which("node")
pytestmark = pytest.mark.skipif(NODE is None, reason="node not installed")

PAGE_ROVER = {"C": "updated"}   # the page shows the built rover only
SLIPS = (0.0, 0.15, 0.5)
SINK_FRAC = (0.05, 0.15, 0.3, 0.5)   # sinkage as a fraction of r


def _page_code() -> str:
    """The page's presets, soils and wheel model, cut from the HTML by their declarations."""
    lines = PAGE.read_text(encoding="utf-8").splitlines()

    def block(start, stop):
        i = next(k for k, s in enumerate(lines) if s.startswith(start))
        j = next(k for k in range(i + 1, len(lines)) if lines[k].startswith(stop))
        return "\n".join(lines[i:j])

    return "\n".join(["const D2R=Math.PI/180;",
                      block("const PRE=", "const SK="),
                      block("const SOILS=", "const SOIL_LABEL="),
                      block("const GL=", "const SLIP=")])


def _run_page(cases) -> dict:
    script = _page_code() + """
const cases=JSON.parse(process.argv[1]);
const out=cases.map(([k,soil,z,s])=>{const p=PRE[k];return wheel(z,s,{r:p.r*1e-3,b:p.b*1e-3},SOILS[soil])});
console.log(JSON.stringify({PRE,SOILS,out}));
"""
    res = subprocess.run([NODE, "-e", script, json.dumps(cases)], capture_output=True, text=True, check=True)
    return json.loads(res.stdout)


def _soil(name: str) -> SoilWR:
    base = Soil()
    lo = {k: v[0] for k, v in base.ranges.items()}
    hi = {k: v[1] for k, v in base.ranges.items()}
    if name == "soft":
        base = Soil(k_c=lo["k_c"], k_phi=lo["k_phi"], n=hi["n"])
    elif name == "stiff":
        base = Soil(k_c=hi["k_c"], k_phi=hi["k_phi"], n=lo["n"])
    return SoilWR(base=base)


def test_page_presets_and_soils_match_the_simulator():
    page = _run_page([])
    for key, name in PAGE_ROVER.items():
        rv = preset(name)[0]
        p = page["PRE"][key]
        assert p["r"] * 1e-3 == pytest.approx(rv.r) and p["b"] * 1e-3 == pytest.approx(rv.b), name
        assert p["M"] == pytest.approx(rv.M) and p["mm"] == pytest.approx(rv.m_m), name
    for name in ("nominal", "soft", "stiff"):
        s, S = _soil(name), page["SOILS"][name]
        assert S["kc"] * 1e3 == pytest.approx(s.k_c) and S["kphi"] * 1e3 == pytest.approx(s.k_phi), name
        assert S["n"] == pytest.approx(s.n) and S["c"] == pytest.approx(s.c), name
        assert np.radians(S["phi"]) == pytest.approx(s.phi_s) and S["K"] * 1e-3 == pytest.approx(s.K), name
        assert (S["a0"], S["a1"], S["lam"]) == pytest.approx((s.a0, s.a1, s.lam)), name
        assert S["rho"] * 9.81 == pytest.approx(s.gamma_s), name


def test_page_wheel_matches_wheel_forces_grid():
    cases = [(k, soil, f * preset(name)[0].r, s)
             for k, name in PAGE_ROVER.items() for soil in ("nominal", "soft", "stiff")
             for f in SINK_FRAC for s in SLIPS]
    out = _run_page(cases)["out"]
    for (k, soil, z, s), js in zip(cases, out):
        rv = preset(PAGE_ROVER[k])[0]
        W, DP, T = wheel_forces_grid(z, s, _soil(soil), SimpleNamespace(r=rv.r, b=rv.b))
        tag = f"{PAGE_ROVER[k]} {soil} z={z * 1e3:.1f} mm s={s}"
        assert js["W"] == pytest.approx(float(W), rel=1e-6), tag
        assert js["DP"] == pytest.approx(float(DP), rel=1e-6, abs=1e-6 * abs(float(W))), tag
        assert js["T"] == pytest.approx(float(T), rel=1e-6), tag
