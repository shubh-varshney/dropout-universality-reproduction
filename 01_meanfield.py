"""
Mean-field check of "Dropout Universality" (Sec. 3 and App. D.1). CPU only, runs in seconds.

At the edge of chaos (t = 0) we add dropout of increasing strength and measure
  m  = 1 - c*   (how far dropout pushes the fixed-point correlation below 1)
  xi            (depth correlation length, xi = -1 / ln(lambda), lambda = F'(c*))
as a function of the dropout field h = 1 - F(1).  The paper predicts power laws:
  smooth activation (tanh):  m ~ h^(1/2),  xi ~ h^(-1/2)
  kinked activation (ReLU):  m ~ h^(2/3),  xi ~ h^(-1/3)
"""
import os
import numpy as np
from scipy.optimize import brentq
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ---- Gaussian quadrature for integrals  \int Dz f(z),  Dz = standard normal measure ----
NODES, WEIGHTS = np.polynomial.hermite_e.hermegauss(80)
WEIGHTS = WEIGHTS / np.sqrt(2.0 * np.pi)
Z1, Z2 = np.meshgrid(NODES, NODES, indexing="ij")
W2 = np.outer(WEIGHTS, WEIGHTS)


def gauss1(values):
    return float(np.sum(WEIGHTS * values))


# ============================ smooth class: tanh ============================
def tanh_integrals(q):
    s = np.sqrt(q)
    t = np.tanh(s * NODES)
    i_phi2 = gauss1(t ** 2)             # \int Dz phi(sqrt(q) z)^2
    i_dphi2 = gauss1((1 - t ** 2) ** 2)  # \int Dz phi'(sqrt(q) z)^2
    return i_phi2, i_dphi2


def tanh_critical_point(rho, sb2):
    """Find the variance fixed point q and weight variance sw2 such that, WITH dropout
    (keep probability rho), the network sits exactly at the edge of chaos (chi_rho = 1)."""
    def f(q):
        i2, d2 = tanh_integrals(q)
        return q - i2 / (rho * d2) - sb2
    q = brentq(f, 1e-6, 20.0)
    _, d2 = tanh_integrals(q)
    return q, 1.0 / d2


def tanh_corr_map(c, q, sw2, sb2):
    s = np.sqrt(q)
    u1 = s * Z1
    u2 = s * (c * Z1 + np.sqrt(max(1.0 - c * c, 0.0)) * Z2)
    e = np.sum(W2 * np.tanh(u1) * np.tanh(u2))
    return (sw2 * e + sb2) / q


def tanh_point(p_drop, sb2=0.05):
    rho = 1.0 - p_drop
    q, sw2 = tanh_critical_point(rho, sb2)
    i2, _ = tanh_integrals(q)
    h = 1.0 - (sw2 * i2 + sb2) / q                    # dropout field  h = 1 - F(1)
    c_star = brentq(lambda c: tanh_corr_map(c, q, sw2, sb2) - c, 0.0, 1.0)
    eps = 1e-6
    lam = (tanh_corr_map(c_star + eps, q, sw2, sb2)
           - tanh_corr_map(c_star - eps, q, sw2, sb2)) / (2 * eps)
    return h, 1.0 - c_star, -1.0 / np.log(lam)


# ================= kinked class: ReLU ("formal channel" of App. D.1) =================
def relu_corr_map(c, rho):
    c = min(max(c, -1.0), 1.0)
    f_relu = (np.sqrt(1.0 - c * c) + (np.pi - np.arccos(c)) * c) / np.pi
    return f_relu + 1.0 - 1.0 / rho                    # chi = 1  (t = 0)


def relu_point(p_drop):
    rho = 1.0 - p_drop
    h = 1.0 / rho - 1.0
    c_star = brentq(lambda c: relu_corr_map(c, rho) - c, 0.0, 1.0, xtol=1e-15)
    lam = (np.pi - np.arccos(c_star)) / np.pi          # F'(c*) for the ReLU map
    return h, 1.0 - c_star, -1.0 / np.log(lam)


def slope(x, y):
    return np.polyfit(np.log(x), np.log(y), 1)[0]


if __name__ == "__main__":
    drops = [0.0005, 0.001, 0.002, 0.005, 0.01, 0.02, 0.05]   # dropout probabilities
    tanh_res = np.array([tanh_point(p) for p in drops])
    relu_res = np.array([relu_point(p) for p in drops])

    print(f"{'p_drop':>8} | {'h':>10} {'m':>10} {'xi':>9}  (tanh)  |  {'h':>10} {'m':>10} {'xi':>9}  (ReLU)")
    for p, a, b in zip(drops, tanh_res, relu_res):
        print(f"{p:8.4f} | {a[0]:10.3e} {a[1]:10.3e} {a[2]:9.2f}          |  "
              f"{b[0]:10.3e} {b[1]:10.3e} {b[2]:9.2f}")

    print("\nFitted exponents (log-log slopes)   [theory | paper's fit, Table 6]")
    print(f"  tanh: m ~ h^{slope(tanh_res[:,0], tanh_res[:,1]):.4f}    [0.5000 | 0.5171]")
    print(f"  tanh: xi ~ h^{slope(tanh_res[:,0], tanh_res[:,2]):.4f}   [-0.5000 | -0.4716]")
    print(f"  ReLU: m ~ h^{slope(relu_res[:,0], relu_res[:,1]):.4f}    [0.6667 | 0.6656]")
    print(f"  ReLU: xi ~ h^{slope(relu_res[:,0], relu_res[:,2]):.4f}   [-0.3333 | -0.3528]")

    os.makedirs("figures", exist_ok=True)
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    for res, name in [(tanh_res, "tanh (smooth)"), (relu_res, "ReLU (kinked)")]:
        ax[0].loglog(res[:, 0], res[:, 1], "o-", label=name)
        ax[1].loglog(res[:, 0], res[:, 2], "o-", label=name)
    h = tanh_res[:, 0]
    ax[0].loglog(h, 2.0 * h ** 0.5 * 0.5, "k--", lw=0.8, label="slope 1/2 (guide)")
    ax[0].set_xlabel("dropout field h"); ax[0].set_ylabel("m = 1 - c*"); ax[0].legend()
    ax[1].set_xlabel("dropout field h"); ax[1].set_ylabel("correlation length xi"); ax[1].legend()
    fig.tight_layout()
    fig.savefig("figures/meanfield_scaling.png", dpi=150)
    print("\nSaved figures/meanfield_scaling.png")
