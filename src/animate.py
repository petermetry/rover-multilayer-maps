"""The survey drive filling the map, view by view, and three plans on the finished map.  Writes ../figures/survey.gif."""

import sys
from matplotlib.colors import ListedColormap
from plotstyle import *
from run import *

F = sys.argv[1] if len(sys.argv) > 1 else os.path.join(here, "..", "figures")
SEED, PX = 12, (256, 144)
TINT = np.array([[1.0, 0.95, 0.88], [1.12, 0.93, 0.66], [0.86, 0.90, 1.0]])
SUN = sun_vector(200, 32)


def view(W, e, yaw):
    """Colour image of what the rover sees, with the same camera as in sense()."""
    f = PX[0] / 2 / np.tan(np.radians(35))
    R = look_at(e, e + [np.cos(yaw), np.sin(yaw), -0.28])
    I, r, P = render(W["t"], e, R, f, *PX, SUN, W["lit"], tmax=60)
    m = np.isfinite(r)
    c = np.zeros(m.shape, int)
    c[m] = W["t"].sample(W["cls"].astype(float), P[m][:, 0], P[m][:, 1], 0)
    q = np.clip(I / np.percentile(I[m], 97), 0, 1)[..., None] ** 0.75 * TINT[c]
    q[~m] = 0.02
    return np.clip(q, 0, 1), r, c


if __name__ == "__main__":
    W = make_world(SEED)
    W["lit"] = W["t"].shadow(SUN)
    S, D = sense(W, SEED)
    T = true_model(W)
    L = LayeredMap(SETS["all four"])
    stops = np.linspace(5, 675, 16).astype(int)
    yaw = np.radians((30, 90, 150))
    st, gl = free(T, START), free(T, GOAL)
    ext, (c, _) = [-M * CELL / 2, M * CELL / 2] * 2, grid()
    cm = ListedColormap(["#C9C3B8", "#E8C46A", "#5B6F8A"])
    fig, ax = plt.subplots(2, 2, figsize=(8.0, 5.9), dpi=100, width_ratios=(1.55, 1))
    ax = np.array([ax[0, 0], ax[0, 1], ax[1, 1], ax[1, 0]])
    im = [ax[0].imshow(np.zeros((PX[1], PX[0], 3)))]
    kw = dict(origin="lower", extent=ext)
    im += [
        ax[1].imshow(np.zeros((M, M)), cmap=cm, vmin=0, vmax=2, **kw),
        ax[2].imshow(np.zeros((M, M)), cmap="Greys", vmin=0, vmax=1, **kw),
        ax[3].imshow(np.zeros((M, M)), cmap="YlOrBr", vmin=0, vmax=0.6, **kw),
    ]
    noaxis(ax[0])
    ti = [
        ax[0].set_title("Rover camera"),
        ax[1].set_title("Ground type"),
        ax[2].set_title("Hazard probability"),
        ax[3].set_title("Expected slip at 11 deg"),
    ]
    fig.colorbar(im[3], ax=ax[3], shrink=0.8, aspect=16, pad=0.02)
    wedge, rover, path, fog, pl = [], [], [], [], []
    for a in ax[1:]:
        a.set(
            xlim=(-20, 20),
            ylim=(-20, 20),
            xticks=[-20, 0, 20],
            yticks=[-20, 0, 20],
            facecolor="#FFFFFF",
        )
        fog.append(a.imshow(np.zeros((M, M, 4)), zorder=2, **kw))
        path.append(a.plot([], [], color=C["blue"], lw=1.2, zorder=3)[0])
        wedge.append(a.fill([0], [0], fc=C["blue"], alpha=0.18, lw=0, zorder=3)[0])
        rover.append(a.plot([], [], "o", color="w", mec=C["blue"], mew=1.5, ms=6, zorder=4)[0])
        pl.append(
            [
                a.plot([], [], color=q, ls=s, lw=1.8, zorder=5, label=l)[0]
                for l, q, s in (
                    ("energy first", C["orange"], "-"),
                    ("risk first", C["red"], "--"),
                    ("science first", C["purple"], ":"),
                )
            ]
        )
    ax[1].legend(
        [plt.Rectangle((0, 0), 1, 1, fc=cm(i)) for i in range(3)],
        CLS,
        loc="lower left",
        bbox_to_anchor=(1.0, 0.0),
        fontsize=7.5,
    )
    done = [0]

    def show():
        Y = L.layers()
        im[1].set_data(Y["p"].argmax(-1))
        im[2].set_data(Y["hazard"])
        im[3].set_data(Y["s0"] + Y["s1"] * 0.2**1.3)
        q = np.ones((M, M, 4)) * [0.93, 0.93, 0.93, 1]
        q[L.n > 0, 3] = 0
        [h.set_data(q) for h in fog]
        return Y

    def draw(n):
        if n < 48:
            k = stops[n // 3]
            e = np.array([*D["P"][k], W["t"].sample(W["t"].z, *D["P"][k]) + 1.8])
            L.add(S[n])
            im[0].set_data(view(W, e, yaw[n % 3])[0])
            show()
            u = yaw[n % 3] + np.radians(np.linspace(-35, 35, 15))
            tri = np.r_[[e[:2]], e[:2] + 14 * np.c_[np.cos(u), np.sin(u)]]
            for a, b, w in zip(path, rover, wedge):
                a.set_data(*D["P"][: k + 1].T)
                b.set_data([e[0]], [e[1]])
                w.set_xy(tri)
            ti[0].set_text(
                f"Rover camera, stop {n // 3 + 1} of 16.  Map: {100 * (L.n > 0).mean():.0f} % seen"
            )
        elif n == 50:
            L.add_drive(D)
            Y = show()
            ti[3].set_text(f"Slip at 11 deg, corrected by odometry (x {L.scale:.2f})")
            ed = edges(Y)
            xy = [
                np.array(plan(ed, np.array(w), st, gl))
                for w in ([0.7, 0.02, 0.28], [0.02, 0.8, 0.18], [0.1, 0.1, 0.8])
            ]
            for a, g, w in zip(ax[1:], pl, wedge):
                [h.set_data(c[p % M], c[p // M]) for h, p in zip(g, xy)]
                w.set_xy([[99, 99]] * 3)
            ax[2].legend(handles=pl[1], loc="lower left", bbox_to_anchor=(1.0, 0.0), fontsize=7.5)
            ti[2].set_text("Hazard probability, and three plans")
            print("scale", round(L.scale, 3))

    movie(f"{F}/survey.gif", fig, draw, 58, fps=5, colors=128, dither="bayer:bayer_scale=4", hold=3)
