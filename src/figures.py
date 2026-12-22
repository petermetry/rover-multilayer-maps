import json
from matplotlib.colors import ListedColormap, LightSource
from plotstyle import *
from run import *

F = os.path.join(here, "..", "figures")
R = json.load(open(f"{OUT}/results.json"))
n = R["worlds"]
m = R["mean"]
_, (W, S, D, T, maps, ft) = one(int(os.environ.get("W", 12)))
ext = [-M * CELL / 2, M * CELL / 2] * 2
c, _g = grid()
xy = lambda p: (c[np.array(p) % M], c[np.array(p) // M])
cm = ListedColormap(["#C9C3B8", "#E8C46A", "#5B6F8A"])
L, Y, _, _ = maps["all four"]
tl = truth_layers(W)
un = np.where(L.n > 0, np.nan, 1.0)

fig, ax = plt.subplots(2, 4, figsize=(7.2, 4.1))
kw = dict(origin="lower", extent=ext)
hs = LightSource(135, 35).hillshade(tl["z"], dx=CELL, dy=CELL, vert_exag=2)
ax[0, 0].imshow(hs, cmap="gray", **kw)
ax[0, 0].plot(*D["P"].T, color=C["blue"], lw=1.2)
ax[0, 0].plot(*D["P"][np.linspace(5, 675, 16).astype(int)].T, "o", color="w", mec=C["blue"], ms=3.5)
ax[0, 0].set_title("Survey drive")
ax[0, 1].imshow(tl["cls"], cmap=cm, vmin=0, vmax=2, **kw)
ax[0, 1].set_title("True ground class")
for a, k in ((ax[0, 2], "camera"), (ax[0, 3], "all four")):
    a.imshow(maps[k][1]["p"].argmax(-1), cmap=cm, vmin=0, vmax=2, **kw)
    a.set_title("Camera only" if k == "camera" else "All sensors")
for a, A, t, mp, v in (
    (ax[1, 0], T["hazard"], "True hazards", "Greys", 1),
    (ax[1, 1], Y["hazard"], "Hazard probability", "Greys", 1),
    (ax[1, 2], np.clip(Y["s0"] + Y["s1"] * 0.2**1.3, 0, 1), "Slip at 11 deg", "YlOrBr", 0.6),
    (ax[1, 3], Y["sci"], "Science value", "Purples", 0.25),
):
    im = a.imshow(A, cmap=mp, vmin=0, vmax=v, **kw)
    a.set_title(t)
    if v < 1:
        fig.colorbar(im, ax=a, shrink=0.75, aspect=14, pad=0.02)
for a in ax.flat:
    a.set(xticks=[-20, 0, 20], yticks=[-20, 0, 20])
    a.tick_params(length=2)
for a in ax[:, 1:].flat:
    a.set_yticklabels([])
for a in ax[0]:
    a.set_xticklabels([])
for a in (ax[0, 2], ax[0, 3], ax[1, 1], ax[1, 2], ax[1, 3]):
    a.contourf(c, c, np.isfinite(un), [0.5, 1], colors=["#ffffff"], alpha=0.75)
    a.contour(c, c, np.isfinite(un), [0.5], colors=C["red"], linewidths=0.5)
h = [plt.Rectangle((0, 0), 1, 1, fc=cm(i)) for i in range(3)] + [
    plt.Rectangle((0, 0), 1, 1, fc="w", ec=C["red"], lw=0.6)
]
fig.legend(h, [*CLS, "never observed"], loc="outside lower center", ncol=4)
ax[1, 0].set(xlabel="east [m]", ylabel="north [m]")
fig.savefig(f"{F}/layers.png")
plt.close(fig)

names = ["camera", "depth", "camera + depth", "camera + depth + thermal", "all four"]
lab = ["camera", "depth", "camera + depth", "+ thermal", "+ odometry"]
x = np.arange(5)
fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.7))
for a, k, t, s in (
    (ax[0], "cls", "Ground class correct [%]", 100),
    (ax[1], "slip_rmse", "Slip error at 11 deg [-]", 1),
):
    v, e = np.array([m[q][k] for q in names]).T * s
    a.errorbar(x, v, 1.96 * e, fmt="o", color=C["blue"], capsize=2)
    a.set_title(t)
raw = R["raw"]
ax[2].set_title("Extra plan cost [%]")
for i, (k, l, cc) in enumerate(
    (
        ("regret_risk", "risk first", C["red"]),
        ("regret_energy", "energy first", C["orange"]),
        ("regret_science", "science first", C["purple"]),
    )
):
    v, e = np.array([m[q][k] for q in names]).T * 100
    ax[2].errorbar(x + 0.16 * (i - 1), v, 1.96 * e, fmt=MK[i], color=cc, capsize=2, label=l)
ax[2].set(
    yscale="log",
    yticks=[5, 10, 20, 50, 100, 200],
    yticklabels=["5", "10", "20", "50", "100", "200"],
)
ax[2].minorticks_off()
ax[2].legend(loc="upper right")
ax[0].set_ylim(50, 101)
ax[1].set_ylim(0, 0.18)
for a, s in zip(ax, "abc"):
    a.set_xticks(x, lab, rotation=35, ha="right", rotation_mode="anchor")
    letter(a, s)
    a.set_xlim(-0.5, 4.5)
fig.savefig(f"{F}/sensors.png")
plt.close(fig)

fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.8), width_ratios=(1, 1, 1.1))
et = index(edges(T))
st, gl = free(T, START), free(T, GOAL)
W3 = [
    ("energy first", np.array([0.7, 0.02, 0.28]), C["orange"], "-"),
    ("risk first", np.array([0.02, 0.8, 0.18]), C["red"], "--"),
    ("science first", np.array([0.1, 0.1, 0.8]), C["purple"], ":"),
]
for a, Q, t in ((ax[0], T, "Plans on the true map"), (ax[1], Y, "Plans on the fused map")):
    a.imshow(np.where(T["hazard"] > 0.5, 0.25, 1), cmap="gray", vmin=0, vmax=1, **kw)
    a.contourf(c, c, T["sci"], [0.15, 1], colors=[C["purple"]], alpha=0.25)
    ed = edges(Q)
    for l, w, cc, ls in W3:
        a.plot(*xy(plan(ed, w, st, gl)), color=cc, ls=ls, label=l, lw=1.6)
    a.set(
        title=t,
        xlabel="east [m]",
        xticks=[-20, 0, 20],
        yticks=[-20, 0, 20],
        xlim=(-20, 20),
        ylim=(-20, 20),
    )
ax[0].set_ylabel("north [m]")
ax[1].set_yticklabels([])
fig.legend(*ax[0].get_legend_handles_labels(), loc="outside lower left", ncol=3)
for k, cc, mk, l in (
    ("camera", C["grey"], "s", "camera only"),
    ("depth", C["orange"], "^", "depth only"),
    ("all four", C["blue"], "o", "all four"),
    ("perfect map", "k", "D", "perfect map"),
):
    ax[2].plot(m[k]["energy"][0], m[k]["hazards"][0], mk, color=cc, ms=6)
    ax[2].annotate(
        l,
        (m[k]["energy"][0], m[k]["hazards"][0]),
        ((6, 2) if k != "all four" else (-10, 7)),
        textcoords="offset points",
        fontsize=8,
    )
ax[2].set(
    xlabel="energy / lowest possible [-]",
    ylabel="hazard cells crossed per plan",
    title="Balanced plan, 40 worlds",
    xlim=(1.035, 1.125),
    ylim=(-0.3, 10.2),
)
[letter(a, s) for a, s in zip(ax, "abc")]
fig.savefig(f"{F}/plans.png")
