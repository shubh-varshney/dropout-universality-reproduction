"""
CIFAR-10 MLP experiments from "Dropout Universality" (Sec. 4, App. D.3): same average dropout
(0.1), different placement across depth.  Results are saved as one JSON file per (profile, seed),
so you can stop the script at any time and re-run it: finished runs are skipped.

Usage:
    python 02_train_mlp.py --smoke     # 3 epochs, 1 seed, 2 profiles: checks that everything works
    python 02_train_mlp.py             # the real experiment (edit the CONFIG block first if you like)
"""
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# ============================== CONFIG (edit here) ==============================
EPOCHS = 75                 # paper: 75
SEEDS = list(range(5))      # paper: 25 per profile. 5 is a good first pass, extend later.
RUN = "all"                # "core" (5 profiles), "all" (adds ramps, block slides, 2x/3x dropout)
WIDTH = 256                 # paper: width 256, 6 hidden layers
BATCH = 100
LR, WD = 1e-4, 1e-7         # AdamW learning rate and weight decay
LR_FRAC = 1e-3              # cosine decay down to LR * LR_FRAC = 1e-7
SW2, SB2 = 1.98, 0.02       # init: weight variance 1.98/fan_in, bias variance 0.02
N_TRAIN, N_TEST = 5000, 5000
SPLIT_SEED = 0              # which CIFAR-10 images form the 5000/5000 subset
DEVICE = "cpu"              # try "mps" later to test the Apple GPU
OUT_DIR = "results"

# Dropout probability for each of the 6 hidden layers (mean = 0.1 unless stated otherwise)
PROFILES = {
    "none":       [0.0] * 6,
    "uniform":    [0.1] * 6,
    "step_early": [0.2, 0.2, 0.2, 0.0, 0.0, 0.0],      # = block in layers 1-3
    "big_step":   [0.3, 0.3, 0.0, 0.0, 0.0, 0.0],
    "step_late":  [0.0, 0.0, 0.0, 0.2, 0.2, 0.2],      # = block in layers 4-6
    "lin_dec":    [0.20, 0.16, 0.12, 0.08, 0.04, 0.0],
    "lin_inc":    [0.0, 0.04, 0.08, 0.12, 0.16, 0.20],
    "block_2_4":  [0.0, 0.2, 0.2, 0.2, 0.0, 0.0],
    "block_3_5":  [0.0, 0.0, 0.2, 0.2, 0.2, 0.0],
    "double":     [0.2] * 6,                           # 2x the budget, everywhere
    "triple":     [0.3] * 6,                           # 3x the budget, everywhere
}
CORE = ["none", "uniform", "step_early", "big_step", "step_late"]
# ================================================================================


def load_data():
    from torchvision import datasets            # imported here so the error message is clear
    train = datasets.CIFAR10("data", train=True, download=True)
    test = datasets.CIFAR10("data", train=False, download=True)
    rng = np.random.default_rng(SPLIT_SEED)
    i_tr = rng.choice(len(train.data), N_TRAIN, replace=False)
    i_te = rng.choice(len(test.data), N_TEST, replace=False)
    x_tr = train.data[i_tr].astype(np.float32) / 255.0          # (N, 32, 32, 3)
    x_te = test.data[i_te].astype(np.float32) / 255.0
    y_tr = np.asarray(train.targets)[i_tr]
    y_te = np.asarray(test.targets)[i_te]
    mean = x_tr.mean(axis=(0, 1, 2))                             # per-channel statistics
    std = x_tr.std(axis=(0, 1, 2))
    x_tr = ((x_tr - mean) / std).reshape(N_TRAIN, -1)
    x_te = ((x_te - mean) / std).reshape(N_TEST, -1)
    to = lambda a, dt: torch.from_numpy(np.ascontiguousarray(a)).to(dt).to(DEVICE)
    return (to(x_tr, torch.float32), to(y_tr, torch.long),
            to(x_te, torch.float32), to(y_te, torch.long))


def make_mlp(probs):
    layers, d_in = [], 3 * 32 * 32
    for p in probs:                                  # affine -> ReLU -> dropout, six times
        layers += [nn.Linear(d_in, WIDTH), nn.ReLU(), nn.Dropout(p)]
        d_in = WIDTH
    layers.append(nn.Linear(WIDTH, 10))              # readout (no dropout)
    model = nn.Sequential(*layers)
    for m in model:
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, 0.0, math.sqrt(SW2 / m.in_features))
            nn.init.normal_(m.bias, 0.0, math.sqrt(SB2))
    return model


@torch.no_grad()
def evaluate(model, x, y):
    model.eval()                                     # dropout OFF
    logits = model(x)
    loss = F.cross_entropy(logits, y).item()
    acc = (logits.argmax(1) == y).float().mean().item() * 100.0
    return loss, acc


def run_one(probs, seed, data):
    x_tr, y_tr, x_te, y_te = data
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = make_mlp(probs).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD)
    hist = {"train_loss": [], "test_loss": [], "test_acc": []}
    n = x_tr.shape[0]
    for epoch in range(EPOCHS):
        lr = LR * (LR_FRAC + (1 - LR_FRAC) / 2 * (1 + math.cos(math.pi * epoch / max(EPOCHS - 1, 1))))
        for g in opt.param_groups:
            g["lr"] = lr
        model.train()                                # dropout ON
        perm = torch.randperm(n)
        running = 0.0
        for i in range(0, n, BATCH):
            idx = perm[i:i + BATCH].to(DEVICE)
            loss = F.cross_entropy(model(x_tr[idx]), y_tr[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            running += loss.item() * len(idx)
        te_loss, te_acc = evaluate(model, x_te, y_te)
        hist["train_loss"].append(running / n)
        hist["test_loss"].append(te_loss)
        hist["test_acc"].append(te_acc)
    return hist


if __name__ == "__main__":
    names = CORE if RUN == "core" else list(PROFILES)
    if "--smoke" in sys.argv:
        EPOCHS, SEEDS, names, OUT_DIR = 3, [0], ["none", "step_early"], "results_smoke"
    os.makedirs(OUT_DIR, exist_ok=True)

    print(f"device={DEVICE}  torch={torch.__version__}  epochs={EPOCHS}  seeds={SEEDS}")
    data = load_data()
    print("data:", [tuple(t.shape) for t in data])

    total = len(names) * len(SEEDS)
    done = 0
    for seed in SEEDS:                               # seed-major order: every profile gets seed 0 first
        for name in names:
            done += 1
            path = os.path.join(OUT_DIR, f"{name}_seed{seed}.json")
            if os.path.exists(path):
                print(f"[{done}/{total}] {name} seed {seed}: already done, skipping")
                continue
            t0 = time.time()
            hist = run_one(PROFILES[name], seed, data)
            with open(path, "w") as f:
                json.dump({"profile": name, "probs": PROFILES[name], "seed": seed, **hist}, f)
            print(f"[{done}/{total}] {name:<11} seed {seed}  {time.time() - t0:5.0f}s  "
                  f"final test loss {hist['test_loss'][-1]:.3f}  acc {hist['test_acc'][-1]:.2f}%")
    print("All done. Next: python 03_summarize.py")
