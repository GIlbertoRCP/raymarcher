"""Neural posterior estimation (step 9): a conditional neural spline flow (zuko) on an MLP embedding of the data, trained by
maximum likelihood on simulations, optionally with the gradient-augmented (score) loss of Brehmer et al. 2020.

Targets are standardised to a box: y = (theta - centre) / half_width, so a uniform prior on the box is uniform on [-1, 1]^4.
Inside a uniform prior the posterior score equals the likelihood score, which the simulator gives exactly
(Simulator.simulate_with_score), so the score loss regresses d log q(y | x) / dy on half_width * d log p(x | theta) / dtheta.

Training (MODELLING CHOICES, fixed before the runs): Adam with lr 3e-4, gradient norm clipped at 5, the learning rate halved
after 5 epochs without improvement, early stopping after 12, the best validation epoch kept; 10% of the training set held
out for validation; the score loss weighted so its typical size matches the likelihood loss (weight / mean squared score).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch
import zuko


def make_model(features: int, context: int = 64, transforms: int = 5, hidden=(128, 128)):
    embed = torch.nn.Sequential(torch.nn.Linear(features, 512), torch.nn.ELU(), torch.nn.Linear(512, 256), torch.nn.ELU(),
                                torch.nn.Linear(256, context))
    flow = zuko.flows.NSF(features=4, context=context, transforms=transforms, hidden_features=hidden)
    return embed, flow


@dataclass
class TrainResult:
    epochs: int
    best_epoch: int
    validation_nll: list = field(default_factory=list)
    seconds: float = 0.0


class NPE:
    def __init__(self, features: int, centre, half_width, x_mean, x_sd, seed: int = 0):
        torch.manual_seed(seed)
        self.embed, self.flow = make_model(features)
        self.centre, self.half = np.asarray(centre, dtype=np.float64), np.asarray(half_width, dtype=np.float64)
        self.x_mean, self.x_sd = np.asarray(x_mean, dtype=np.float32), np.asarray(x_sd, dtype=np.float32)

    def _x(self, X):
        return torch.from_numpy(((np.asarray(X, dtype=np.float32) - self.x_mean) / self.x_sd).astype(np.float32))

    def _y(self, theta):
        return torch.from_numpy(((np.asarray(theta) - self.centre) / self.half).astype(np.float32))

    def params(self):
        return list(self.embed.parameters()) + list(self.flow.parameters())

    def fit(self, X, theta, score=None, score_weight: float = 0.0, epochs: int = 200, batch: int = 256, lr: float = 3e-4,
            clip: float = 5.0, patience: int = 12, seed: int = 0) -> TrainResult:
        import time

        g = torch.Generator().manual_seed(seed)
        Xt, yt = self._x(X), self._y(theta)
        st = None
        if score is not None and score_weight > 0:
            s_y = np.asarray(score) * self.half  # d log p / dy
            st = torch.from_numpy(s_y.astype(np.float32))
            w_s = score_weight / float(np.mean(s_y**2))
        n = len(Xt)
        perm = torch.randperm(n, generator=g)
        n_val = n // 10
        iv, it = perm[:n_val], perm[n_val:]
        opt = torch.optim.Adam(self.params(), lr=lr)
        sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=5)
        best, best_state, best_ep, since = np.inf, None, -1, 0
        hist, t0 = [], time.perf_counter()
        for ep in range(epochs):
            self.embed.train()
            order = it[torch.randperm(len(it), generator=g)]
            for b in range(0, len(order), batch):
                idx = order[b:b + batch]
                ctx = self.embed(Xt[idx])
                if st is None:
                    loss = -self.flow(ctx).log_prob(yt[idx]).mean()
                else:
                    y = yt[idx].clone().requires_grad_(True)
                    lp = self.flow(ctx).log_prob(y)
                    (gy,) = torch.autograd.grad(lp.sum(), y, create_graph=True)
                    loss = -lp.mean() + w_s * ((gy - st[idx]) ** 2).sum(1).mean()
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.params(), clip)
                opt.step()
            self.embed.eval()
            with torch.no_grad():
                val = float(-self.flow(self.embed(Xt[iv])).log_prob(yt[iv]).mean())
            hist.append(val)
            sched.step(val)
            if val < best - 1e-4:
                best, best_ep, since = val, ep, 0
                best_state = [p.detach().clone() for p in self.params()]
            else:
                since += 1
                if since >= patience:
                    break
        with torch.no_grad():
            for p, v in zip(self.params(), best_state):
                p.copy_(v)
        return TrainResult(len(hist), best_ep, hist, time.perf_counter() - t0)

    @torch.no_grad()
    def sample(self, x, n: int) -> np.ndarray:
        """n posterior draws of theta for one data vector x."""
        q = self.flow(self.embed(self._x(np.atleast_2d(x))))
        y = q.sample((n,)).squeeze(1).numpy().astype(np.float64)
        return y * self.half + self.centre

    @torch.no_grad()
    def nll(self, X, theta) -> float:
        """Mean -log q(theta | x) in theta units (the box Jacobian removed), a proper score on held-out simulations."""
        lp = self.flow(self.embed(self._x(X))).log_prob(self._y(theta)).numpy()
        return float(-np.mean(lp) + np.sum(np.log(self.half)))


def tarp(draws: np.ndarray, truths: np.ndarray, lo, hi, rng: np.random.Generator):
    """
    TARP expected coverage (Lemos et al. 2023). draws: n x L x k, truths: n x k, in a box [lo, hi]. For each test a
    reference point uniform in the box; f = fraction of draws closer to it than the truth (distances in box-scaled
    coordinates). Calibrated posteriors give f uniform on [0, 1]: returns (f, the Kolmogorov-Smirnov p value of f against
    uniform, the largest |ECP(alpha) - alpha| over alpha).
    """
    from scipy.stats import kstest

    lo, hi = np.asarray(lo), np.asarray(hi)
    scale = hi - lo
    ref = lo + scale * rng.random(truths.shape)
    d_draw = np.linalg.norm((draws - ref[:, None, :]) / scale, axis=2)
    d_true = np.linalg.norm((truths - ref) / scale, axis=1)
    f = np.mean(d_draw < d_true[:, None], axis=1)
    alpha = np.linspace(0, 1, 101)
    ecp = np.array([np.mean(f < a) for a in alpha])
    return f, float(kstest(f, "uniform").pvalue), float(np.max(np.abs(ecp - alpha)))
