"""What each sensor contributes.  Writes ../figures/sensing.png."""

import sys
from plotstyle import *
from animate import *

F = sys.argv[1] if len(sys.argv) > 1 else os.path.join(here, "..", "figures")
W = make_world(SEED)
W["lit"] = W["t"].shadow(SUN)
S, D = sense(W, SEED)
k, n = np.linspace(5, 675, 16).astype(int)[10], 10 * 3 + 1
e = np.array([*D["P"][k], W["t"].sample(W["t"].z, *D["P"][k]) + 1.8])
img, r, cl = view(W, e, np.radians(90))
rng = np.random.default_rng(1)
fig, ax = plt.subplots(2, 3, figsize=(7.2, 3.9), height_ratios=(1, 1.15))
ax[0, 0].imshow(img)
ax[0, 0].set_title("Camera, false colour")
q = ax[0, 1].imshow(np.where(r < 16, r, np.nan), cmap="viridis", vmin=1, vmax=16)
ax[0, 1].set_title("Stereo: distance [m]")
plt.colorbar(q, ax=ax[0, 1], shrink=0.6, aspect=10, pad=0.02)
sw = 5200 / (TI[cl] + 45) * (1 + 0.10 * rng.normal(size=cl.shape)) + 1.5 * rng.normal(size=cl.shape)
q = ax[0, 2].imshow(np.where(np.isfinite(r), sw, np.nan), cmap="inferno", vmin=0, vmax=35)
ax[0, 2].set_title("Thermal: day-night swing [K]")
plt.colorbar(q, ax=ax[0, 2], shrink=0.6, aspect=10, pad=0.02)
[noaxis(a) for a in ax[0]]
# distributions of the two class cues over the whole survey, averaged per map cell as in the map
co = ["#8C8577", "#B98A12", "#3E5470"]
R_, H_, K_ = [], [], []
for s in S:
    i, j = cell_index(s["X"][:, 0], s["X"][:, 1])
    g = (i >= 0) & (j >= 0) & (i < M) & (j < M)
    d = i[g] * M + j[g]
    c1 = np.bincount(d, minlength=M * M)
    u = c1 > 3
    R_.append((np.bincount(d, s["ratio"][g], M * M)[u] / c1[u]))
    H_.append((np.bincount(d, s["swing"][g], M * M)[u] / c1[u]))
    K_.append(truth_layers(W)["cls"].ravel()[u])
R_, H_, K_ = map(np.concatenate, (R_, H_, K_))
for a, v, b, t, x in (
    (ax[1, 0], R_, np.linspace(0.88, 1.10, 45), "Colours overlap", "red / blue ratio [-]"),
    (ax[1, 1], H_, np.linspace(2, 36, 45), "Temperatures separate", "day-night swing [K]"),
):
    for z in range(3):
        a.hist(v[K_ == z], b, density=True, histtype="stepfilled", color=co[z], alpha=0.35)
        a.hist(
            v[K_ == z],
            b,
            density=True,
            histtype="step",
            color=co[z],
            lw=1.2,
            ls=LS[z],
            label=CLS[z],
        )
    a.set(yticks=[], xlabel=x, title=t)
    a.spines["left"].set_visible(False)
fig.legend(*ax[1, 1].get_legend_handles_labels(), loc="outside lower left", ncol=3)
L = LayeredMap(SETS["all four"])
[L.add(s) for s in S]
i, j = cell_index(*D["P"].T)
p = L.prob()[i, j]
pr = p @ S0 + (p @ S1) * np.clip(D["slope"], 0, None) ** 1.3
L.add_drive(D)
ax[1, 2].plot(pr, D["slip"], ".", color=C["light"], ms=3)
x = np.array([0, pr.max()])
ax[1, 2].plot(x, x, color="k", ls=":", lw=1, label="slip model as given")
ax[1, 2].plot(x, L.scale * x, color=C["blue"], label=f"fitted: {L.scale:.2f} times")
ax[1, 2].set(
    xlabel="slip expected [-]", ylabel="slip measured [-]", title="Odometry corrects the slip"
)
ax[1, 2].legend(fontsize=7, loc="upper left")
[letter(a, s) for a, s in zip(ax.flat, "abcdef")]
fig.savefig(f"{F}/sensing.png")
print(
    "fitted scale",
    L.scale,
    "cells",
    len(K_),
    "colour medians",
    [np.median(R_[K_ == z]).round(3) for z in range(3)],
    "swing medians",
    [np.median(H_[K_ == z]).round(1) for z in range(3)],
)
