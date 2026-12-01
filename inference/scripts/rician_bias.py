"""The deterministic Rician bias of a Gaussian amplitude likelihood: fit noiseless data whose amplitudes are the exact
mean of |V + n| (Rice), and report how far the MAP moves from the truth in Laplace sd.

    inference/.venv/Scripts/python inference/scripts/rician_bias.py --emulator native/build/diag/emulator-verify-125-25.bin
        [--run validation/results/sbc-laplace-patch-amplitude.json] [--out validation/results/rician-bias-patch.json]

The data from add_noise are V + n with n complex Gaussian (sigma per component), so |D| is Rice distributed with mean
sigma sqrt(pi / 2) L_1/2(-|V|^2 / (2 sigma^2)) > |V|. The amplitude loss in obs.h is Gaussian about |V|, so its expected
data are biased high on every baseline; the bias is largest at low SNR. With the data set to the Rice mean, the MAP's
offset from the truth is that bias's effect on the fit (to first order, the mean of the noisy MAPs' offsets).
Truths: a theta_g grid at the patch centre (a = 0.94, i = 60 deg, PA 0.4), plus the truths of --run if given.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.special import i0e, i1e

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import raymarcher_infer as ri  # noqa: E402


def rice_mean(nu, sigma):
    """sigma sqrt(pi/2) L_1/2(-x), x = nu^2 / (2 sigma^2), with L_1/2(-x) = e^(-x/2) [(1 + x) I0(x/2) + x I1(x/2)];
    written with the exponentially scaled Bessel functions so it stays finite at high SNR."""
    x = nu * nu / (2 * sigma * sigma)
    return sigma * np.sqrt(np.pi / 2) * ((1 + x) * i0e(x / 2) + x * i1e(x / 2))


def bias_at(em, prior, truth):
    p = ri.Problem(em, ri.Product.AMPLITUDE, truth)
    _, sigma, D = p.arrays()  # noiseless: D = V(truth)
    amp = np.abs(D)
    m = rice_mean(amp, sigma)
    p.set_data(D * (m / amp))
    fit = ri.map_fit(p, prior, starts=truth[None, :])
    lap = ri.laplace(p, prior, fit.theta)
    off = fit.theta - truth
    off[3] = ri.wrap_pa(off[3], np.pi)
    snr = amp / sigma
    return {"truth": truth.tolist(), "theta_g": float(truth[2]), "n_vis": p.n_vis,
            "snr_median": float(np.median(snr)), "snr_min": float(np.min(snr)), "frac_snr_below_5": float(np.mean(snr < 5)),
            "mean_rel_amp_bias": float(np.mean((m - amp) / sigma)),
            "map_minus_truth_sd": (off / lap.sd).tolist(), "laplace_sd": lap.sd.tolist()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--emulator", required=True)
    ap.add_argument("--run")
    ap.add_argument("--out")
    args = ap.parse_args()
    em = ri.Emulator(args.emulator)
    prior = ri.Prior(a=em.bounds.a, i=em.bounds.i)
    rows = []
    for th in (1.6, 2.0, 2.5, 3.0, 3.8, 4.5, 5.5):
        r = bias_at(em, prior, np.array([0.94, np.radians(60.0), th, 0.4]))
        rows.append(r)
        print(f"theta_g {th:.1f}: {r['n_vis']} vis, median SNR {r["snr_median"]:.1f}, min {r["snr_min"]:.1f}, SNR < 5 {r['frac_snr_below_5']:.2f}, "
              f"mean amp bias {r['mean_rel_amp_bias']:.3f} sigma; MAP - truth {np.round(r['map_minus_truth_sd'], 2)} sd",
              flush=True)
    out = {"grid": rows}
    if args.run:
        d = json.loads(Path(args.run).read_text())
        b, z = [], []
        for r in d["datasets_detail"]:
            t = np.array(r["truth"])
            b.append(bias_at(em, prior, t)["map_minus_truth_sd"])
            z.append(((np.array(r["map"]) - t) / np.array(r["laplace_sd"])).tolist())
        b, z = np.array(b), np.array(z)
        for j, name in enumerate(["spin", "inclination", "theta_g"]):
            c = np.corrcoef(b[:, j], z[:, j])[0, 1]
            print(f"{name}: predicted bias {np.mean(b[:, j]):+.2f} sd on average (range {b[:, j].min():+.2f} .. "
                  f"{b[:, j].max():+.2f}); SBC MAP - truth {np.mean(z[:, j]):+.2f} sd on average; correlation {c:.2f}")
        out["run"] = {"file": Path(args.run).name, "predicted_bias_sd": b.tolist(), "sbc_map_minus_truth_sd": z.tolist()}
    if args.out:
        Path(args.out).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
