"""Step 9: local (truncated-prior) neural posterior estimation, with and without the gradient-augmented score loss.

    inference/.venv/Scripts/python inference/scripts/npe_local.py --emulator native/build/diag/emulator-verify-125-25.bin
        --out validation/results/npe-local-patch.json

Box: theta uniform within +-k Fisher sd (k = 8) of the patch centre (a = 0.94, i = 60 deg, theta_g 3.8, PA 0.4); complex
visibilities, 0.6 Jy, 1% budget, C API version 2 data model, the fixed baseline set of raymarcher_infer.simulate.
Simulations (with exact scores) are cached in native/build/diag/npe-local-sims.npz. Variants: training sizes 10k, 30k and
100k, each with score weight 0 (plain NPE) and 1 (gradient-augmented). Each is tested on the same 10,000 held-out
simulations: held-out -log q (in theta units; lower is better, a proper score), SBC ranks among 199 draws (bands of
raymarcher_infer.sbc for n = 10,000), TARP (KS p and the largest |ECP - alpha|), and the flow's sd against the Fisher sd
at the truth on 500 of them.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

CENTRE = np.array([0.94, np.radians(60.0), 3.8, 0.4])
NAMES = ["spin", "inclination", "theta_g", "position angle"]
_W = {}


def _init(path):
    import raymarcher_infer as ri
    from raymarcher_infer.simulate import Simulator

    _W["sim"] = Simulator(ri.Emulator(path), CENTRE)


def _sim(job):
    theta, seed = job
    x, _, score = _W["sim"].simulate_with_score(theta, np.random.default_rng(seed))
    return x.astype(np.float32), score


def fisher_sd(sim, theta):
    VJ = sim.visibilities(theta)
    s = sim.sigma(VJ[:, 0])
    J = np.concatenate([VJ[:, 1:].real, VJ[:, 1:].imag]) / np.concatenate([s, s])[:, None]
    return np.sqrt(np.diag(np.linalg.inv(J.T @ J)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--emulator", required=True)
    ap.add_argument("--k", type=float, default=8.0)
    ap.add_argument("--train", type=int, default=100000)
    ap.add_argument("--test", type=int, default=10000)
    ap.add_argument("--sizes", type=int, nargs="+", default=[10000, 30000, 100000])
    ap.add_argument("--weights", type=float, nargs="+", default=[0.0, 1.0])
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--cache", default="native/build/diag/npe-local-sims.npz")
    ap.add_argument("--seed", type=int, default=20261128)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    import raymarcher_infer as ri
    from raymarcher_infer.npe import NPE, tarp
    from raymarcher_infer.sbc import ranks_of, summarise
    from raymarcher_infer.simulate import Simulator

    sim = Simulator(ri.Emulator(args.emulator), CENTRE)
    sd0 = fisher_sd(sim, CENTRE)
    lo, hi = CENTRE - args.k * sd0, CENTRE + args.k * sd0
    n_all = args.train + args.test
    cache = Path(args.cache)
    if cache.exists() and np.load(cache)["theta"].shape[0] == n_all:
        z = np.load(cache)
        theta, X, S, t_sim = z["theta"], z["X"], z["S"], float(z["seconds"])
        print(f"read {n_all} simulations from {cache}", flush=True)
    else:
        rng = np.random.default_rng(args.seed)
        theta = lo + (hi - lo) * rng.random((n_all, 4))
        seeds = rng.integers(2**62, size=n_all)
        t0 = time.perf_counter()
        with Pool(args.workers, initializer=_init, initargs=(args.emulator,)) as pool:
            res = pool.map(_sim, list(zip(theta, seeds)), chunksize=128)
        X = np.array([r[0] for r in res])
        S = np.array([r[1] for r in res])
        t_sim = time.perf_counter() - t0
        np.savez(cache, theta=theta, X=X, S=S, seconds=t_sim)
        print(f"{n_all} simulations with scores in {t_sim:.0f} s ({args.workers} processes)", flush=True)
    th_tr, X_tr, S_tr = theta[: args.train], X[: args.train], S[: args.train]
    th_te, X_te = theta[args.train:], X[args.train:]
    fs = np.array([fisher_sd(sim, t) for t in th_te[:500]])
    x_mean, x_sd = X_tr.mean(0), X_tr.std(0) + 1e-6
    L = 199
    variants = []
    for n in args.sizes:
        for w in args.weights:
            m = NPE(sim.features, 0.5 * (lo + hi), 0.5 * (hi - lo), x_mean, x_sd, seed=1)
            tr = m.fit(X_tr[:n], th_tr[:n], score=S_tr[:n], score_weight=w, seed=1)
            nll = m.nll(X_te, th_te)
            rng = np.random.default_rng(7)
            draws = np.array([m.sample(x, L) for x in X_te])
            ranks = np.array([ranks_of(d, t) for d, t in zip(draws, th_te)])
            rep = summarise(ranks, L, NAMES)
            _, tarp_p, tarp_d = tarp(draws, th_te, lo, hi, rng)
            ratio = np.median(draws[:500].std(1) / fs, axis=0)
            v = {"train_size": n, "score_weight": w, "epochs": tr.epochs, "best_epoch": tr.best_epoch, "seconds_train": tr.seconds,
                 "heldout_nll": nll, "flow_sd_over_fisher_median": ratio.tolist(), "tarp_ks_p": tarp_p, "tarp_max_ecp_error": tarp_d,
                 "validation_nll": tr.validation_nll, **rep.to_dict()}
            variants.append(v)
            cov = rep.coverage
            print(f"n {n:6d} score {w:.0f}: {tr.epochs} epochs ({tr.seconds:.0f} s), held-out -log q {nll:.3f}, sd/Fisher "
                  f"{np.round(ratio, 2)}, 68% {np.round(cov[:, 0], 3)}, 95% {np.round(cov[:, 1], 3)}, rank p "
                  f"{np.round(rep.rank_p, 3)}, TARP p {tarp_p:.3f} (max err {tarp_d:.3f}), SBC {'PASS' if rep.passed else 'FAIL'}",
                  flush=True)
    out = {"id": "npe-local-patch", "box_k_fisher_sd": args.k, "box_lo": lo.tolist(), "box_hi": hi.tolist(),
           "fisher_sd_centre": sd0.tolist(), "train_total": args.train, "test": args.test, "seconds_simulate": t_sim,
           "hardware": f"CPU: {args.workers} processes for simulation, torch {__import__('torch').__version__} CPU for training; Windows 11",
           "variants": variants}
    Path(args.out).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
