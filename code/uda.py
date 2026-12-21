"""uda.py - unsupervised domain adaptation on Crop36 -> Crop36-C, first-pass convergence check (S).

    python p3/uda.py --model dann      # dann | cdan | shot
Source: Crop36 train crops with labels (36 classes). Target: the same crops under one fixed corruption (contrast
0.5, brightness +0.25, 3x3 Gaussian blur, Gaussian noise std 0.15 with a fixed noise seed), labels never used for
training. Test: Crop36 test crops under the same corruption. Metric: target test accuracy.
Reference: a source-only model of the same network and budget (trained in the same job; for SHOT the source model
before adaptation). Pass: training loss decreased and target accuracy above the reference.
Workshop deviation: the registry names FL36 -> FL36-C (fixed corruption of the Phase 2 kit); the corruption is
defined here instead because that kit is not on this server.

DANN (Ganin et al. 2016): gradient reversal, domain MLP, lambda = 2 / (1 + exp(-10 p)) - 1.
CDAN (Long et al. 2018): domain MLP on the multilinear map f (x) softmax(g), same schedule (no entropy weighting).
SHOT (Liang et al. 2020): source model with label smoothing 0.1 (bottleneck + BN, weight-normalised classifier),
then the classifier is frozen and the feature extractor adapted on target with information maximisation
(entropy - diversity) + 0.3 x CE on centroid pseudo-labels refreshed every 200 steps.
The logged loss: DANN / CDAN = source classification loss; SHOT = the adaptation loss.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from p3common import common, finish, loss_decreased, make_run, seed  # noqa: E402

K = 36


def corrupt(x):
    """fixed corruption, x in [-1, 1] -> [-1, 1]."""
    g = torch.Generator(device="cpu").manual_seed(1234)
    v = (x + 1) / 2 * 0.5 + 0.25
    k = torch.tensor([1., 2., 1.])
    k = (k[:, None] * k[None]) / 16
    v = F.conv2d(v, k.view(1, 1, 3, 3).to(x.device), padding=1)
    v = v + torch.randn(v.shape, generator=g).to(x.device) * 0.15
    return v.clamp(0, 1) * 2 - 1


class Feat(nn.Module):
    def __init__(self):
        super().__init__()
        c = lambda i, o: nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(),  # noqa: E731
                                       nn.MaxPool2d(2))
        self.f = nn.Sequential(c(1, 32), c(32, 64), c(64, 128), c(128, 128), nn.AdaptiveAvgPool2d(1), nn.Flatten())
        self.bottleneck = nn.Sequential(nn.Linear(128, 128), nn.BatchNorm1d(128))

    def forward(self, x):
        return self.bottleneck(self.f(x))


class GRL(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, lam):
        ctx.lam = lam
        return x.view_as(x)

    @staticmethod
    def backward(ctx, g):
        return -ctx.lam * g, None


def accuracy(feat, head, x, y):
    feat.eval()
    head.eval()
    with torch.no_grad():
        p = torch.cat([head(feat(x[i:i + 1024])).argmax(1) for i in range(0, len(x), 1024)])
    feat.train()
    head.train()
    return (p == y).float().mean().item()


def sample(x, bs, rng, y=None):
    i = torch.from_numpy(rng.choice(len(x), bs, replace=False)).to(x.device)
    return (x[i], y[i]) if y is not None else x[i]


def train_source(xs, ys, steps, bs, rng, dev, smooth=0.0, run=None, log=True):
    feat = Feat().to(dev)
    head = nn.utils.parametrizations.weight_norm(nn.Linear(128, K)).to(dev)
    opt = torch.optim.Adam(list(feat.parameters()) + list(head.parameters()), 1e-3)
    for step in range(steps):
        x, y = sample(xs, bs, rng, ys)
        loss = F.cross_entropy(head(feat(x)), y, label_smoothing=smooth)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if run is not None and log and step % 25 == 0:
            run.log(step, loss=loss.item())
    return feat, head


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=["dann", "cdan", "shot"])
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--adapt-steps", type=int, default=1500, help="SHOT target adaptation steps")
    ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--max-min", type=float, default=60)
    a = ap.parse_args()
    s = seed()
    rng = np.random.default_rng(s)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data, _ = common.load_crops(dev)
    xs, ys = data["train"]
    xt = corrupt(xs)                                   # target train images (labels unused)
    xte, yte = corrupt(data["test"][0]), data["test"][1]
    run = make_run(f"ua_{a.model}", "UNSUP_A", "S-train", a.max_min)
    notes = f"source {len(xs)} labelled crops, target {len(xt)} unlabelled corrupted crops, test {len(xte)}"

    if a.model == "shot":
        feat, head = train_source(xs, ys, a.steps, a.bs, rng, dev, smooth=0.1)
        ref = accuracy(feat, head, xte, yte)
        for p in head.parameters():
            p.requires_grad_(False)
        opt = torch.optim.SGD(feat.parameters(), 1e-3, momentum=0.9, weight_decay=1e-3)
        pseudo = None
        for step in range(a.adapt_steps):
            if step % 200 == 0:                                       # centroid pseudo-labels (cosine)
                feat.eval()
                with torch.no_grad():
                    f = torch.cat([feat(xt[i:i + 1024]) for i in range(0, len(xt), 1024)])
                    p = torch.cat([F.softmax(head(f[i:i + 1024]), 1) for i in range(0, len(f), 1024)])
                    fn = F.normalize(f, dim=1)
                    c = F.normalize(p.T @ fn, dim=1)
                    lab = (fn @ c.T).argmax(1)
                    for _ in range(1):
                        oh = F.one_hot(lab, K).float()
                        c = F.normalize(oh.T @ fn, dim=1)
                        lab = (fn @ c.T).argmax(1)
                    pseudo = lab
                feat.train()
            i = torch.from_numpy(rng.choice(len(xt), a.bs, replace=False)).to(dev)
            out = head(feat(xt[i]))
            pr = F.softmax(out, 1)
            ent = -(pr * (pr + 1e-6).log()).sum(1).mean()
            pm = pr.mean(0)
            div = (pm * (pm + 1e-6).log()).sum()
            loss = ent + div + 0.3 * F.cross_entropy(out, pseudo[i])
            opt.zero_grad()
            loss.backward()
            opt.step()
            if step % 25 == 0:
                run.log(step, loss=loss.item(), ent=ent.item(), div=div.item())
            if run.out_of_time():
                break
        acc = accuracy(feat, head, xte, yte)
        notes += f"; source {a.steps} steps (label smoothing 0.1), adaptation {step + 1} steps"
    else:
        f0, h0 = train_source(xs, ys, a.steps, a.bs, np.random.default_rng(s + 1), dev)
        ref = accuracy(f0, h0, xte, yte)
        del f0, h0
        feat = Feat().to(dev)
        head = nn.Linear(128, K).to(dev)
        din = 128 if a.model == "dann" else 128 * K
        disc = nn.Sequential(nn.Linear(din, 512), nn.ReLU(), nn.Dropout(0.5), nn.Linear(512, 512), nn.ReLU(),
                             nn.Dropout(0.5), nn.Linear(512, 1)).to(dev)
        opt = torch.optim.Adam(list(feat.parameters()) + list(head.parameters()) + list(disc.parameters()), 1e-3)
        for step in range(a.steps):
            p_ = step / a.steps
            lam = 2 / (1 + np.exp(-10 * p_)) - 1
            x, y = sample(xs, a.bs, rng, ys)
            xtb = sample(xt, a.bs, rng)
            f = feat(torch.cat([x, xtb]))
            out = head(f)
            cls = F.cross_entropy(out[:a.bs], y)
            if a.model == "dann":
                dinp = f
            else:
                sm = F.softmax(out, 1).detach()
                dinp = torch.bmm(sm[:, :, None], f[:, None, :]).flatten(1)
            dl = disc(GRL.apply(dinp, lam)).squeeze(1)
            dom = F.binary_cross_entropy_with_logits(dl, torch.cat([torch.ones(a.bs), torch.zeros(a.bs)]).to(dev))
            loss = cls + dom
            opt.zero_grad()
            loss.backward()
            opt.step()
            if step % 25 == 0:
                run.log(step, loss=cls.item(), domain=dom.item(), lam=round(lam, 3))
            if run.out_of_time():
                break
        acc = accuracy(feat, head, xte, yte)
        notes += f"; {step + 1} steps, source-only reference trained with the same budget"
    conv = loss_decreased(run)
    ok = conv and acc > ref
    reason = "converged, target accuracy above the source-only model" if ok else \
        ("no loss decrease" if not conv else "target accuracy not above the source-only model")
    finish(run, "pass" if ok else "fail", reason, "target test accuracy", acc, ref, notes)


if __name__ == "__main__":
    main()
