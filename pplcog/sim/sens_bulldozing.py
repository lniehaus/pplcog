"""Sensitivity of the steepest completed slope to the bulldozing term of the anchor capacity.

The Bekker bulldozing term in `rover.anchor_capacity` assumes an undisturbed soil wall behind the
anchored wheel, but a sliding anchor moves back into its own rut. This study scales the term with
`SimParams.k_bull` and repeats the steepest-slope search for the PPL conditions on the held-out soils.
Wheel driving (B1) never anchors, so it does not depend on k_bull and is not rerun.

With --motion the term is also applied as motion resistance of every moving wheel (consistency case:
a moving wheel pays what an anchored wheel is credited with). Then wheel driving depends on k_bull too,
B1 is included, and k_bull = 0 is skipped because it equals the plain run.

Run: uv run python -m pplcog.sim.sens_bulldozing [--motion] [--n-jobs N]
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

from ..params import DEFAULT_PRESET, PRESET_NAMES, preset
from .experiment import steepest_matrix
from .learning import soil_population
from .params_sim import sim_params

OUT = Path(__file__).resolve().parents[2] / "out"
CONDS = ("B2", "B3")
K_VALUES = (1.0, 0.5, 0.0)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-jobs", type=int, default=-1)
    ap.add_argument("--motion", action="store_true", help="also charge moving wheels the bulldozing resistance")
    ap.add_argument("--rover", choices=PRESET_NAMES, default=DEFAULT_PRESET,
                    help="parameter preset; the old-geometry results of 2026-12-03 are the submitted rover")
    args = ap.parse_args(argv)
    rv, act, _ = preset(args.rover)
    p0 = sim_params(args.rover, bull_on_motion=args.motion)
    conds = ("B1",) + CONDS if args.motion else CONDS
    k_values = (1.0, 0.5) if args.motion else K_VALUES
    soils = soil_population(p0, rv=rv)
    test_idx = list(range(p0.n_train, p0.n_train + p0.n_rep))
    res: dict = {"rover": f"preset {args.rover} (params.preset)", "conditions": conds, "bull_on_motion": args.motion, "test_soils": test_idx,
                 "steep_tol_deg": p0.steep_tol, "runs": {}}
    # same convention as run_sim: the default preset writes untagged files
    suffix = "" if args.rover == DEFAULT_PRESET else f"_{args.rover}"
    out = OUT / (f"sens_bulldozing_motion{suffix}.json" if args.motion else f"sens_bulldozing{suffix}.json")
    for k in k_values:
        t0 = time.time()
        p = replace(p0, k_bull=k)
        steep = steepest_matrix(rv, act, p, soils, test_idx, {}, args.n_jobs, conds)
        per = {c: [float(steep[(c, si)]) for si in test_idx] for c in conds}
        res["runs"][f"{k:g}"] = {"steepest_deg": per,
                                "mean_deg": {c: float(np.nanmean(v)) for c, v in per.items()},
                                "nan": {c: int(np.sum(~np.isfinite(v))) for c, v in per.items()},
                                "minutes": round((time.time() - t0) / 60, 1)}
        print(f"k_bull={k:g}: " + ", ".join(f"{c} {res['runs'][f'{k:g}']['mean_deg'][c]:.1f} deg" for c in conds)
              + f" ({res['runs'][f'{k:g}']['minutes']} min)", flush=True)
        out.write_text(json.dumps(res, indent=1))
    print(f"written {out}")


if __name__ == "__main__":
    main()
