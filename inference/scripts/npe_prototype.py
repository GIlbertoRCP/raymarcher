"""Step 9 feasibility prototype: neural posterior estimation (NPE) with a conditional neural spline flow (zuko), on the
a = 0.94 patch, complex visibilities, 0.6 Jy, 1% budget, the fixed baseline set of raymarcher_infer.simulate.

    inference/.venv/Scripts/python inference/scripts/npe_prototype.py --emulator native/build/diag/emulator-verify-125-25.bin
        --mode global --sims 50000 --out validation/results/npe-prototype-global.json

Modes:
- global: theta from the patch prior (a, i uniform / isotropic over the patch, theta_g 1.5-6, PA uniform on the circle);
- local: theta uniform in a box of +-k Fisher sd around a centre (the patch centre, a = 0.94, i = 60 deg, theta_g 3.8,
  PA 0.4): amortised over data whose posterior lies inside the box (truncated-prior NPE, Deistler et al. 2022).
Measured on held-out simulations: the flow's posterior sd against the Fisher sd at the truth (the Laplace width the SBC
runs calibrate), and SBC ranks of the truth among the flow's draws (coverage at 68% and 95%).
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
_W = {}


def _init(emulator_path):
    import raymarcher_infer as ri
    from raymarcher_infer.simulate import Simulator

    _W["em"] = ri.Emulator(emulator_path)
    _W["sim"] = Simulator(_W["em"], CENTRE)


def _simulate(args):
    theta, seed = args
    x, _ = _W["sim"].simulate(theta, np.random.default_rng(seed))
    return x.astype(np.float32)


def fisher_sd(sim, theta):
    VJ = sim.visibilities(theta)
    s = sim.sigma(VJ[:, 0])
    J = np.concatenate([VJ[:, 1:].real, VJ[:, 1:].imag]) / np.concatenate([s, s])[:, None]
    return np.sqrt(np.diag(np.linalg.inv(J.T @ J)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--emulator", required=True)
    ap.add_argument("--mode", choices=["global", "local"], default="global")
    ap.add_argument("--k", type=float, default=8.0, help="local box half-width in Fisher sd")
    ap.add_argument("--sims", type=int, default=50000)
    ap.add_argument("--test", type=int, default=200)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--seed", type=int, default=20261127)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    import torch
    import zuko

    import raymarcher_infer as ri
    from raymarcher_infer.simulate import Simulator
    from raymarcher_infer.sbc import ranks_of, summarise

    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    em = ri.Emulator(args.emulator)
    sim = Simulator(em, CENTRE)
    prior = ri.Prior(a=em.bounds.a, i=em.bounds.i)
    if args.mode == "global":
        lo = np.array([prior.a[0], prior.i[0], prior.theta_g[0], -np.pi])
        hi = np.array([prior.a[1], prior.i[1], prior.theta_g[1], np.pi])

        def draw(n):
            return prior.sample(rng, n)
    else:
        sd0 = fisher_sd(sim, CENTRE)
        lo, hi = CENTRE - args.k * sd0, CENTRE + args.k * sd0

        def draw(n):
            return lo + (hi - lo) * rng.random((n, 4))
    n_all = args.sims + args.test
    theta = draw(n_all)
    seeds = rng.integers(2**62, size=n_all)
    t0 = time.perf_counter()
    with Pool(args.workers, initializer=_init, initargs=(args.emulator,)) as pool:
        X = np.array(pool.map(_simulate, list(zip(theta, seeds)), chunksize=64))
    t_sim = time.perf_counter() - t0
    print(f"{n_all} simulations in {t_sim:.0f} s ({args.workers} processes)", flush=True)

    centre, half = 0.5 * (lo + hi), 0.5 * (hi - lo)
    y = ((theta - centre) / half).astype(np.float32)  # each target in [-1, 1]
    mu, sdx = X[: args.sims].mean(0), X[: args.sims].std(0) + 1e-6
    Xn = ((X - mu) / sdx).astype(np.float32)
    Xtr, ytr = torch.from_numpy(Xn[: args.sims]), torch.from_numpy(y[: args.sims])
    Xte, yte = torch.from_numpy(Xn[args.sims:]), torch.from_numpy(y[args.sims:])
    n_val = args.sims // 10
    Xva, yva, Xtr, ytr = Xtr[:n_val], ytr[:n_val], Xtr[n_val:], ytr[n_val:]

    embed = torch.nn.Sequential(torch.nn.Linear(sim.features, 512), torch.nn.ELU(), torch.nn.Linear(512, 256), torch.nn.ELU(),
                                torch.nn.Linear(256, 64))
    flow = zuko.flows.NSF(features=4, context=64, transforms=5, hidden_features=(128, 128))
    params = list(embed.parameters()) + list(flow.parameters())
    opt = torch.optim.Adam(params, lr=1e-3)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=4)
    best, best_state, t0 = np.inf, None, time.perf_counter()
    history = []
    for ep in range(args.epochs):
        perm = torch.randperm(len(Xtr))
        embed.train()
        for b in range(0, len(Xtr), 256):
            idx = perm[b:b + 256]
            loss = -flow(embed(Xtr[idx])).log_prob(ytr[idx]).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        with torch.no_grad():
            val = float(-flow(embed(Xva)).log_prob(yva).mean())
        sched.step(val)
        history.append(val)
        if val < best:
            best = val
            best_state = ([p.detach().clone() for p in embed.parameters()], [p.detach().clone() for p in flow.parameters()])
        if ep % 5 == 0 or ep == args.epochs - 1:
            print(f"epoch {ep}: validation -log q {val:.3f}, {time.perf_counter() - t0:.0f} s", flush=True)
    with torch.no_grad():
        for p, v in zip(embed.parameters(), best_state[0]):
            p.copy_(v)
        for p, v in zip(flow.parameters(), best_state[1]):
            p.copy_(v)
    t_train = time.perf_counter() - t0

    L = 199
    ratios, ranks = [], []
    with torch.no_grad():
        for k in range(args.test):
            q = flow(embed(Xte[k:k + 1]))
            d = q.sample((L,)).squeeze(1).numpy().astype(np.float64) * half + centre
            t = theta[args.sims + k]
            ranks.append(ranks_of(d, t, circular={3: 2 * np.pi} if args.mode == "global" else None))
            fs = fisher_sd(sim, t)
            sd = d.std(0)
            if args.mode == "global":
                ang = d[:, 3]
                R = np.hypot(np.mean(np.cos(ang)), np.mean(np.sin(ang)))
                sd[3] = np.sqrt(-2 * np.log(max(R, 1e-300)))
            ratios.append(sd / fs)
    ratios = np.array(ratios)
    rep = summarise(np.array(ranks), L, ["spin", "inclination", "theta_g", "position angle"])
    med = np.median(ratios, axis=0)
    prior_over_fisher = (hi - lo) / fisher_sd(sim, CENTRE)
    print(f"flow sd / Fisher sd, median over {args.test} test sets: {np.round(med, 2)}; prior width / Fisher sd at the centre "
          f"{np.round(prior_over_fisher, 0)}; SBC pass {rep.passed}, coverage 95% {np.round(rep.coverage[:, 1], 3)}")
    out = {"id": f"npe-prototype-{args.mode}", "mode": args.mode, "k": args.k if args.mode == "local" else None,
           "sims": args.sims, "test": args.test, "epochs": args.epochs, "seconds_simulate": t_sim, "seconds_train": t_train,
           "hardware": f"CPU, {args.workers} processes for simulation, torch CPU for training, Windows 11",
           "box_lo": lo.tolist(), "box_hi": hi.tolist(), "prior_width_over_fisher_sd": prior_over_fisher.tolist(),
           "validation_history": history, "flow_sd_over_fisher_sd_median": med.tolist(),
           "flow_sd_over_fisher_sd_quartiles": np.percentile(ratios, [25, 75], axis=0).tolist(), **rep.to_dict()}
    Path(args.out).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
