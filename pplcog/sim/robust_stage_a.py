"""Robustness of Stage A to the definition of the terrain classes (Reviewer 3, round 2).

The main study defines three terrain classes by terciles of the simulated drawbar pull over load at a reference
slip (`learning.strata` of `traction_index`), which may leak the simulator's structure into the classes. This study
refits Stage A on the same grid-search runs (`learning.stage_a_grid`, shared with the main study through the cache)
with other class definitions and evaluates each variant on the held-out soils:

- traction_3: the main study (three drawbar-pull terciles, gradient-boosted classifier);
- slope_only: one class, i.e. a set point per slope only and no classifier;
- traction_2, traction_4: two and four drawbar-pull quantile classes;
- phi_3: terciles of the soil friction angle, a soil parameter, instead of a simulated quantity;
- oracle_3: the main table with the true class of each held-out soil instead of the classifier.

Run after the main study (it reuses its cached fits): uv run python -m pplcog.sim.robust_stage_a [--rover ...]
Output: out/stageA_robustness{tag}.json and out/stageA_robustness{tag}.md.
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass

import numpy as np
from joblib import Parallel, delayed

from ..params import DEFAULT_PRESET, PRESET_NAMES
from .experiment import holm, one_run, paired_stats, run_metric, steepest_slope
from .learning import StageAArtefact, fit_stage_a_from_grid, strata
from .run_sim import OUT, load_context

VARIANTS = {   # name: (class source, number of classes, classifier)
    "traction_3": ("traction", 3, True),
    "slope_only": ("traction", 1, True),   # one class; labels reported as no classifier
    "traction_2": ("traction", 2, True),
    "traction_4": ("traction", 4, True),
    "phi_3": ("phi", 3, True),
    "oracle_3": ("traction", 3, False),
}


@dataclass
class OracleClass:
    """Stage A artefact that returns the true class of the soil instead of the classifier's prediction."""
    art: StageAArtefact
    cls: int

    def classify(self, feat, theta):
        return self.cls

    def set_point(self, cls, theta):
        return self.art.set_point(cls, theta)


def _labels(ctx: dict, source: str, n: int):
    if source == "traction":
        return strata(ctx["idx"], n)
    phi = np.array([s.phi_s for s in ctx["soils"]])
    return strata(phi, n)


def _eval(ctx, name, artefacts_per_soil, n_jobs):
    """Protocol runs (all slopes) and steepest slope of one Stage A variant on the held-out soils."""
    rv, act, p, soils, test = (ctx[k] for k in ("rv", "act", "p", "soils", "test_all"))
    runs = Parallel(n_jobs=n_jobs)(delayed(one_run)(rv, act, p, soils, si, th, "A", artefacts_per_soil[si])
                                   for th in p.slopes_deg for si in test)
    steep = Parallel(n_jobs=n_jobs)(delayed(steepest_slope)(rv, act, p, soils, si, "A", artefacts_per_soil[si])
                                    for si in test)
    for s in runs:
        s.condition = name
    return runs, dict(zip(test, steep))


def _eval_baseline(ctx, cond, n_jobs):
    rv, act, p, soils, test = (ctx[k] for k in ("rv", "act", "p", "soils", "test_all"))
    runs = Parallel(n_jobs=n_jobs)(delayed(one_run)(rv, act, p, soils, si, th, cond, None)
                                   for th in p.slopes_deg for si in test)
    steep = Parallel(n_jobs=n_jobs)(delayed(steepest_slope)(rv, act, p, soils, si, cond, None) for si in test)
    return runs, dict(zip(test, steep))


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-jobs", type=int, default=-1)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--rover", choices=PRESET_NAMES, default=DEFAULT_PRESET)
    args = ap.parse_args(argv)
    ctx = load_context(args.n_jobs, args.quick, rover=args.rover)
    rv, p, test, train = (ctx[k] for k in ("rv", "p", "test_all", "train_idx"))
    t0 = time.time()
    # results are cached per variant, keyed on the study context and the variant's table and classes
    c_variant = ctx["mem"].cache(_eval_variant, ignore=["_ctx", "_per_soil", "n_jobs"])
    c_base = ctx["mem"].cache(_eval_baseline_cached, ignore=["_ctx", "n_jobs"])

    S, steep, info = [], {}, {}
    r, st = c_base(ctx["art_key"], "B2", args.n_jobs, _ctx=ctx)
    S += r; steep["B2"] = st
    for name, (source, n, use_clf) in VARIANTS.items():
        labels, cuts = _labels(ctx, source, n)
        art = fit_stage_a_from_grid(rv, p, ctx["G"], labels, train, test, cuts, n_classes=n)
        per_soil = {si: (art if use_clf else OracleClass(art, int(labels[si]))) for si in test}
        a_fp = tuple(sorted((k, round(float(v), 9)) for k, v in art.table.items()))
        r, st = c_variant(ctx["art_key"], name, a_fp, tuple(int(labels[si]) for si in test), use_clf, args.n_jobs,
                          _ctx=ctx, _per_soil=per_soil)
        S += r; steep[name] = st
        clf = use_clf and n > 1   # one class: the classifier is trivial, so report none
        info[name] = {"class_source": source if n > 1 else "none", "n_classes": n, "classifier": clf,
                      "cv_accuracy": art.cv_accuracy if clf else None,
                      "test_accuracy": art.test_accuracy if clf else None,
                      "class_sizes_train": [int(np.sum(labels[train] == c)) for c in range(n)],
                      "table_xi_over_R": {f"class{c}_slope{int(p.slopes_deg[b])}": (v - rv.rail_lo) / rv.rail_len
                                          for (c, b), v in art.table.items()},
                      "table_fallback_to_physics": len(art.table_fallback)}
        print(f"{name}: steepest {np.nanmean(list(st.values())):.1f} deg", flush=True)

    out = {"rover": args.rover, "test_soils": test, "slopes_deg": list(p.slopes_deg), "variants": info,
           "metrics": {}, "steepest_mean_deg": {k: float(np.nanmean(list(v.values()))) for k, v in steep.items()},
           "steepest_deg": {k: [float(v[si]) for si in test] for k, v in steep.items()}, "vs_B2": {}, "vs_main": {}}
    for name in VARIANTS:
        out["metrics"][name] = {str(th): {m: _mean(S, name, th, m) for m in ("slip_mean", "cot")}
                                | {"completed": sum(s.completed for s in S if s.condition == name and s.theta_deg == th)}
                                for th in p.slopes_deg}
        for ref, key in (("B2", "vs_B2"), ("traction_3", "vs_main")):
            if name == ref:
                continue
            rows = [paired_stats(S, m, name, ref, th) for th in p.slopes_deg for m in ("slip_mean", "cot")]
            adj = holm([r["t_p"] for r in rows])
            out[key][name] = [{k: r[k] for k in ("slope_deg", "metric", "n", "mean_diff", "d_z", "t_p", "wilcoxon_p")}
                              | {"t_p_holm": float(a)} for r, a in zip(rows, adj)]
    out["metrics"]["B2"] = {str(th): {m: _mean(S, "B2", th, m) for m in ("slip_mean", "cot")} for th in p.slopes_deg}
    out["minutes"] = round((time.time() - t0) / 60, 1)
    tag = ctx["tag"]
    (OUT / f"stageA_robustness{tag}.json").write_text(json.dumps(out, indent=1, default=float))
    (OUT / f"stageA_robustness{tag}.md").write_text(table_md(out))
    print(table_md(out))


def _eval_variant(key, name, a_fp, labels, use_clf, n_jobs, _ctx=None, _per_soil=None):
    """Cache wrapper; key is the study context (load_context art_key), a_fp the variant's table."""
    return _eval(_ctx, name, _per_soil, n_jobs)


def _eval_baseline_cached(key, cond, n_jobs, _ctx=None):
    return _eval_baseline(_ctx, cond, n_jobs)


def _mean(S, cond, th, m):
    v = np.array([run_metric(s, m) for s in S if s.condition == cond and s.theta_deg == th and s.completed])
    v = v[np.isfinite(v)] if v.size else v
    return float(np.mean(v)) if v.size else float("nan")


def table_md(out: dict) -> str:
    sl = [str(th) for th in out["slopes_deg"]]
    head = "| Variant | classes | test acc. | steepest (deg) | " + " | ".join(f"CoT {float(t):g} deg" for t in sl) + " |"
    lines = [head, "|" + "---|" * (4 + len(sl))]
    for name, v in out["variants"].items():
        acc = v["test_accuracy"]
        acc = "n/a" if acc is None or not np.isfinite(acc) else f"{100 * acc:.0f} %"
        cots = [f"{out['metrics'][name][t]['cot']:.3f}" for t in sl]
        lines.append(f"| {name} | {v['n_classes']} ({v['class_source']}) | {acc} | "
                     f"{out['steepest_mean_deg'][name]:.1f} | " + " | ".join(cots) + " |")
    cots = [f"{out['metrics']['B2'][t]['cot']:.3f}" for t in sl]
    lines.append(f"| B2 (mass centred) | - | - | {out['steepest_mean_deg']['B2']:.1f} | " + " | ".join(cots) + " |")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    main()
