"""Phase 4 step 8: information curves, the expected posterior width against SNR, systematic budget and resolution.

    inference/.venv/Scripts/python inference/scripts/information_curves.py --emulator native/build/diag/emulator-verify-125-25.bin
        --out validation/results/information-curves-patch.json --plot docs/phase-4/information-curves-patch.png

Widths are raymarcher_infer.info.expected_width: the Laplace sd at noiseless data (Gauss-Newton Fisher, exact at zero
residual, plus the prior's Hessian), calibrated by the step 8 SBC runs at 0.6 Jy and a 1% budget. EHT 2017 M87 coverage
on 2017-04-11 throughout; thermal SNR cut 3. Three scans at a = 0.94, i = 60 deg, PA 0.4 rad:
- total flux 0.05-5 Jy (SNR), with the 1% budget and thermal only;
- the fractional systematic budget 0.1-10% at 0.6 Jy;
- theta_g 1.6-5.8 uas/M at 0.6 Jy and 1%: the ring's size against the array's fixed resolution (V = A theta_g^2 f(theta_g u),
  so scaling theta_g at fixed total flux is scaling the baselines).
Points whose spin or inclination sd exceeds half the emulator's range are flagged: there the posterior is truncated by the
range and the Gaussian width only says the parameter is not constrained within it.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import raymarcher_infer as ri  # noqa: E402
from raymarcher_infer.info import expected_width  # noqa: E402

PRODUCTS = [("complex visibilities", ri.Product.VISIBILITY), ("amplitudes", ri.Product.AMPLITUDE),
            ("closure phases", ri.Product.CLOSURE_PHASE), ("log closure amplitudes", ri.Product.LOG_CLOSURE_AMP)]
BASE = dict(a=0.94, i=np.radians(60.0), theta_g=3.8, pa=0.4)
# Reference palette (dataviz skill, light mode), categorical slots 1-4 in fixed order; validated adjacent-pair.
COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]
MARKERS = ["o", "s", "^", "D"]


def theta(theta_g=BASE["theta_g"]):
    return np.array([BASE["a"], BASE["i"], theta_g, BASE["pa"]])


def row(w, em):
    half_a = 0.5 * (em.bounds.a[1] - em.bounds.a[0])
    half_i = 0.5 * (em.bounds.i[1] - em.bounds.i[0])
    return {"sd_a": float(w.sd[0]), "sd_i_deg": float(np.degrees(w.sd[1])), "sd_theta_g": float(w.sd[2]),
            "sd_pa_deg": float(np.degrees(w.sd[3])), "corr": w.corr.tolist(), "n_vis": w.n_vis, "n_data": w.n_data,
            "beyond_range": bool(w.sd[0] > half_a or w.sd[1] > half_i)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--emulator", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--plot")
    args = ap.parse_args()
    em = ri.Emulator(args.emulator)
    t0 = time.perf_counter()
    fluxes = np.geomspace(0.05, 5.0, 21)
    budgets = np.geomspace(0.001, 0.1, 17)
    sizes = np.linspace(1.6, 5.8, 15)
    scans = {"flux_sys1pct": [], "flux_thermal": [], "budget": [], "theta_g": []}
    for name, prod in PRODUCTS:
        for key, xs, kw in (("flux_sys1pct", fluxes, lambda x: dict(flux_jy=x, sys_frac=0.01)),
                            ("flux_thermal", fluxes, lambda x: dict(flux_jy=x, sys_frac=0.0)),
                            ("budget", budgets, lambda x: dict(flux_jy=0.6, sys_frac=x))):
            pts = []
            for x in xs:
                try:
                    pts.append({"x": float(x), **row(expected_width(em, prod, theta(), **kw(x)), em)})
                except (RuntimeError, np.linalg.LinAlgError) as e:  # e.g. too few baselines above the cut for closures
                    pts.append({"x": float(x), "error": str(e)})
            scans[key].append({"product": name, "points": pts})
        pts = []
        for x in sizes:
            w = expected_width(em, prod, theta(x), flux_jy=0.6, sys_frac=0.01)
            r = row(w, em)
            r["sd_theta_g_rel"] = r["sd_theta_g"] / float(x)
            pts.append({"x": float(x), **r})
        scans["theta_g"].append({"product": name, "points": pts})
    try:
        git = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=Path(__file__).parent).stdout.strip()
    except OSError:
        git = ""
    out = {"id": "information-curves-patch",
           "description": "Expected posterior sd (Laplace at noiseless data) vs total flux, systematic budget and theta_g, "
                          "four data products, EHT 2017 M87 coverage 2017-04-11, thermal SNR cut 3, at a = 0.94, i = 60 deg, "
                          "PA 0.4 rad; emulator patch a 0.928-0.950, i 56.25-63.75 deg (local Fisher widths).",
           "emulator": Path(args.emulator).name, "truth": BASE, "git_commit": git,
           "seconds": time.perf_counter() - t0, "hardware": "one CPU thread (C API), Windows 11", "scans": scans}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=1))
    for key in scans:
        for s in scans[key]:
            ok = [p for p in s["points"] if "error" not in p]
            print(f"{key:13s} {s['product']:23s} sd_a {ok[0]['sd_a']:.2e} .. {ok[-1]['sd_a']:.2e}, "
                  f"sd_i {ok[0]['sd_i_deg']:.3f} .. {ok[-1]['sd_i_deg']:.3f} deg, errors {len(s['points']) - len(ok)}, "
                  f"beyond range {sum(p['beyond_range'] for p in ok)}")
    if args.plot:
        plot(out, args.plot)


def plot(out, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    surface, ink, ink2, grid = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": ink2, "axes.labelcolor": ink2, "xtick.color": ink2,
                         "ytick.color": ink2, "text.color": ink, "axes.facecolor": surface, "figure.facecolor": surface})
    cols = [("flux_sys1pct", "total flux (Jy), 1% budget", True),
            ("flux_thermal", "total flux (Jy), thermal only", True),
            ("budget", "systematic budget (fraction of |V|), 0.6 Jy", True),
            ("theta_g", "θ_g (µas/M), 0.6 Jy, 1%", False)]
    rows = [("sd_a", "sd(a)"), ("sd_i_deg", "sd(i) (deg)"), ("sd_theta_g", "sd(θ_g) (µas/M)"), ("sd_pa_deg", "sd(PA) (deg)")]
    fig, axes = plt.subplots(len(rows), len(cols), figsize=(12, 10), sharex="col", constrained_layout=True)
    for c, (key, xlabel, logx) in enumerate(cols):
        for r, (field, ylabel) in enumerate(rows):
            ax = axes[r, c]
            for k, s in enumerate(out["scans"][key]):
                pts = [p for p in s["points"] if "error" not in p]
                x = np.array([p["x"] for p in pts])
                y = np.array([p[field] for p in pts])
                beyond = np.array([p["beyond_range"] for p in pts])
                ax.plot(x, y, color=COLORS[k], lw=2, marker=MARKERS[k], ms=4, label=s["product"],
                        markevery=list(np.where(~beyond)[0]))
                if beyond.any():  # hollow markers where the width exceeds half the emulator's range
                    ax.plot(x[beyond], y[beyond], ls="none", marker=MARKERS[k], ms=5, mfc=surface, mec=COLORS[k], mew=1.5)
            ax.set_yscale("log")
            if logx:
                ax.set_xscale("log")
            ax.grid(True, which="major", color=grid, lw=0.6)
            ax.grid(True, which="minor", color=grid, lw=0.3, alpha=0.6)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
            if c == 0:
                ax.set_ylabel(ylabel)
            if r == len(rows) - 1:
                ax.set_xlabel(xlabel)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=4, frameon=False)
    fig.suptitle("Expected posterior width, EHT 2017 M87 coverage, a = 0.94, i = 60° (hollow: wider than half the emulator range)",
                 color=ink, fontsize=10)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130, bbox_inches="tight")


if __name__ == "__main__":
    main()
