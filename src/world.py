"""Ground truth and simulated sensors.  Three ground types with different traction, thermal inertia and colour."""

from lunar import *

CLS = ["firm regolith", "loose sand", "bedrock"]
TI = np.array([260.0, 140.0, 900.0])  # thermal inertia [J m^-2 K^-1 s^-1/2]
RATIO = np.array([1.00, 1.06, 0.90])  # mean red/blue ratio; dust makes the classes overlap
S0, S1 = np.array([0.03, 0.10, 0.01]), np.array(
    [0.9, 2.6, 0.35]
)  # slip = s0 + s1 * tan(slope)^1.3 (uphill)
RES, N, CELL, M = 0.1, 480, 0.4, 100  # terrain grid 48 m; map grid 40 m at 0.4 m


def make_world(seed):
    rng = np.random.default_rng(seed)
    t = make_terrain(
        N,
        RES,
        seed,
        relief=0.55,
        dmin=2,
        dmax=14,
        density=0.18,
        rock_k=0.035,
        rock_dmin=0.25,
        rock_dmax=1.3,
    )
    f, g = fractal(N, rng, 3.6), fractal(N, rng, 3.6)
    low = -(t.z - gaussian_filter(t.z, 40)) / 0.3
    cls = np.zeros((N, N), int)
    cls[f + 0.5 * low > 0.75] = 1
    cls[(g > 1.05) & (cls == 0)] = 2
    dust = np.clip(0.45 + 0.25 * fractal(N, rng, 3), 0, 0.95)
    ratio = 1 + (RATIO[cls] - 1) * (1 - dust) + 0.012 * fractal(N, rng, 2)
    sci = np.zeros((N, N))
    ax = t.axis()  # science: a few altered outcrops, value decays with distance
    b = np.argwhere(cls == 2)
    b = b[(np.abs(b - N / 2) < N * 0.38).all(1)]
    for i, j in (b[rng.integers(len(b), size=4)] if len(b) else rng.integers(100, 380, (3, 2))):
        sci += np.exp(-((ax[None] - ax[j]) ** 2 + (ax[:, None] - ax[i]) ** 2) / (2 * 1.6**2))
    return dict(t=t, cls=cls, ratio=ratio, sci=np.clip(sci, 0, 1))


def grid():
    c = (np.arange(M) - (M - 1) / 2) * CELL
    return c, np.meshgrid(c, c)


def cell_index(x, y):
    return np.floor(y / CELL + M / 2).astype(int), np.floor(x / CELL + M / 2).astype(int)


def truth_layers(W):
    """Layers a perfect map would hold, on the planning grid."""
    k = int(CELL / RES)
    o = (N - M * k) // 2
    blk = (
        lambda a: a[o : o + M * k, o : o + M * k]
        .reshape(M, k, M, k)
        .transpose(0, 2, 1, 3)
        .reshape(M, M, -1)
    )
    z = W["t"].z
    Z = blk(z)
    return dict(
        z=Z.mean(-1),
        step=Z.max(-1) - Z.min(-1),
        cls=np.array(
            [np.bincount(r, minlength=3).argmax() for r in blk(W["cls"]).reshape(M * M, -1)]
        ).reshape(M, M),
        sci=blk(W["sci"]).mean(-1),
    )


def drive(seed):
    """Survey drive: an S through the area, with panoramas at sixteen stops."""
    u = np.linspace(-17, 17, 341)
    w = 2 * np.sin(u / 5 + seed % 5)
    return np.concatenate([np.c_[u, -10 + w], np.c_[-u, 3 + w]])


def sense(W, seed, px=(256, 144)):
    """Sixteen stops, three headings each: per pixel range (stereo), colour ratio, day-night temperature swing.  Along the drive: slip, vibration."""
    rng = np.random.default_rng(seed + 99)
    t, P, out = W["t"], drive(seed), []
    w, h = px
    f = w / 2 / np.tan(np.radians(35))
    for k in np.linspace(5, 675, 16).astype(int):
        e = np.array([*P[k], t.sample(t.z, *P[k]) + 1.8])
        for yaw in np.radians((30, 90, 150)):
            R = look_at(e, e + [np.cos(yaw), np.sin(yaw), -0.28])
            T = np.empty((h, w), np.float32)
            import lunar

            lunar._lib.raycast(
                t.z,
                t.n,
                t.res,
                t.x0,
                t.x0,
                t.zmax,
                e.astype(np.float32),
                np.ascontiguousarray(R, np.float32),
                f,
                (w - 1) / 2,
                (h - 1) / 2,
                w,
                h,
                30,
                0.04,
                T,
            )
            u, v = np.meshgrid(np.arange(w) - (w - 1) / 2, np.arange(h) - (h - 1) / 2)
            d = np.stack([u / f, v / f, np.ones_like(u)], -1)
            n = np.linalg.norm(d, axis=-1)
            d = d / n[..., None] @ R.T
            ok = T > 0
            r = T[ok]
            X = e + d[ok] * r[:, None]
            c = t.sample(W["cls"].astype(float), X[:, 0], X[:, 1], 0).astype(int)
            s = 0.0013 * (r / n[ok]) ** 2 + 0.004
            rn = r + s * rng.normal(size=len(r))
            Xn = e + d[ok] * rn[:, None]
            swing = 5200 / (TI[c] + 45) * (1 + 0.10 * rng.normal(size=len(r))) + 1.5 * rng.normal(
                size=len(r)
            )  # K, larger for low thermal inertia
            out.append(
                dict(
                    X=Xn,
                    r=r,
                    s=s,
                    ratio=t.sample(W["ratio"], X[:, 0], X[:, 1]) + 0.035 * rng.normal(size=len(r)),
                    swing=swing,
                )
            )
    dz = np.gradient(t.sample(gaussian_filter(t.z, 4), P[:, 0], P[:, 1]), 0.1)
    dz[338:344] = 0
    c = t.sample(W["cls"].astype(float), P[:, 0], P[:, 1], 0).astype(int)
    tr = (
        S0[c] * 1.35 + S1[c] * 1.35 * np.clip(dz, 0, None) ** 1.3
    )  # this rover slips 35 % more than the prior says
    return out, dict(P=P, slope=dz, slip=np.clip(tr + 0.03 * rng.normal(size=len(P)), 0, 1))
