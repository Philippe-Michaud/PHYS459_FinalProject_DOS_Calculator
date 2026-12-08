"""Minimal density-of-states calculator.

    g(E) = (g_s / (2 pi)^d)  *  Integral_{S_E} dS / |grad eps|

The constant-energy surface S_E is the root set of eps(k) = E.  Units hbar = m = 1,
spin degeneracy 2.
"""
import numpy as np
import matplotlib.pyplot as plt
from scipy.ndimage import map_coordinates
from skimage.measure import find_contours, marching_cubes


def dos(eps, dk, E, g_s=2):
    """DOS at one energy, for eps sampled on a uniform grid of spacing dk."""
    d = eps.ndim

    # --- gradient on the whole grid ------------------------------------
    grads = np.gradient(eps, dk) if d > 1 else [np.gradient(eps, dk)]
    gmag = np.sqrt(sum(g ** 2 for g in grads))
    sample = lambda pts: map_coordinates(gmag, pts.T, order=1, mode="nearest")

    # --- roots of eps(k) = E, weighted by 1 / |grad eps| ---------------
    if d == 1:                                    # roots: isolated points
        s = eps - E
        i = np.nonzero(s[:-1] * s[1:] < 0)[0]
        total = np.sum(dk / np.abs(np.diff(eps)[i]))

    elif d == 2:                                  # roots: a contour
        total = 0.0
        for c in find_contours(eps, E):           # (N, 2) index coordinates
            length = np.linalg.norm(np.diff(c, axis=0), axis=1) * dk
            total += np.sum(length / sample(0.5 * (c[:-1] + c[1:])))

    else:                                         # roots: a surface
        verts, faces, *_ = marching_cubes(eps, E)
        tri = verts[faces]
        area = 0.5 * np.linalg.norm(np.cross((tri[:, 1] - tri[:, 0]) * dk,
                                             (tri[:, 2] - tri[:, 0]) * dk), axis=1)
        total = np.sum(area / sample(tri.mean(axis=1)))

    return g_s / (2 * np.pi) ** d * total


if __name__ == "__main__":
    E = np.linspace(0.1, 1.5, 30)
    exact = {1: lambda e: np.sqrt(2) / (np.pi * np.sqrt(e)),
             2: lambda e: np.full_like(e, 1 / np.pi),
             3: lambda e: np.sqrt(2 * e) / np.pi ** 2}

    fig, axs = plt.subplots(1, 3, figsize=(10, 3.2))
    for ax, d, n in zip(axs, (1, 2, 3), (2001, 601, 121)):
        k = np.linspace(-2, 2, n)                              # 1. meshgrid
        eps = sum(x ** 2 for x in np.meshgrid(*[k] * d, indexing="ij")) / 2
        g = [dos(eps, k[1] - k[0], e) for e in E]              # 2-4. roots, grad, integral

        print(f"{d}D  max rel. error {np.max(np.abs(g - exact[d](E)) / exact[d](E)):.2e}")
        ax.plot(E, exact[d](E), color="0.6", lw=2, label="analytic")   # 5. plot
        ax.plot(E, g, "o", ms=4, label="numerical")
        ax.set(xlabel="$E$", ylabel="$g(E)$", title=f"{d}D", ylim=(0, None))

    axs[0].legend(frameon=False)
    fig.tight_layout()
    fig.savefig("dos_min.png", dpi=150)