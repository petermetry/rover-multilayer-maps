"""Fusion of the sensor streams into one layered map, and multi-objective planning on it."""

import heapq
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.stats import norm
from world import *

PRIOR = np.array([0.62, 0.24, 0.14])
SCI = np.array([0.013, 0.013, 0.21])  # mean science value per class, from 30 other worlds
STEP_MAX, SLOPE_MAX = 0.22, np.tan(np.radians(20))
MASS_G = 60 * 3.71


class LayeredMap:
    """use: subset of {'camera','depth','thermal','odometry'}.  Unobserved cells keep the prior."""

    def __init__(self, use):
        self.use = set(use)
        self.w, self.wz, self.zmin, self.zmax = (
            np.zeros((M, M)),
            np.zeros((M, M)),
            np.full((M, M), 9.0),
            np.full((M, M), -9.0),
        )
        self.n = np.zeros((M, M))
        self.logp = np.tile(np.log(PRIOR), (M, M, 1))
        self.ratio = np.zeros((M, M))
        self.scale = 1.0
        self.vz = np.zeros((M, M))

    def add(self, S):
        i, j = cell_index(S["X"][:, 0], S["X"][:, 1])
        k = (i >= 0) & (j >= 0) & (i < M) & (j < M)
        i, j = i[k], j[k]
        id_ = i * M + j
        bc = lambda v: np.bincount(id_, v, M * M).reshape(M, M)
        cnt = bc(np.ones(len(id_)))
        c1 = np.maximum(cnt, 1)
        if "depth" in self.use:
            z, s = S["X"][k, 2], S["s"][k]
            W = 1 / s**2
            self.w += bc(W)
            self.wz += bc(W * z)
            o = np.argsort(z)
            q = s[o] < 0.09
            a = np.full(M * M, 9.0)
            b = np.full(M * M, -9.0)
            zz = z[o][q]
            ii = id_[o][q]
            ss = s[o][q]
            a[ii[::-1]] = (zz + 1.2 * ss)[::-1]
            b[ii] = zz - 1.2 * ss
            self.zmin = np.minimum(self.zmin, a.reshape(M, M))
            self.zmax = np.maximum(self.zmax, b.reshape(M, M))
        seen = cnt > 0
        if "camera" in self.use:
            m = bc(S["ratio"][k]) / c1
            v = 0.035**2 / c1 + 0.034**2  # pixel noise averages out, dust cover does not
            mu = 1 + (RATIO - 1) * 0.55
            self.logp += np.where(
                seen[..., None], 0.5 * -((m[..., None] - mu) ** 2) / v[..., None], 0
            )
            self.ratio = np.where(seen, m, self.ratio)
        if "thermal" in self.use:
            m = bc(S["swing"][k]) / c1
            mu = 5200 / (TI + 45)
            sd = np.sqrt((0.10 * mu) ** 2 / c1[..., None] + 2.25 / c1[..., None] + (0.12 * mu) ** 2)
            self.logp += np.where(
                seen[..., None], -0.5 * ((m[..., None] - mu) / sd) ** 2 - np.log(sd), 0
            )
        self.n += cnt

    def add_drive(self, D):
        """Wheel slip measured on the way calibrates the slip model that is applied to the whole map."""
        if "odometry" not in self.use:
            return
        i, j = cell_index(*D["P"].T)
        p = self.prob()[i, j]
        pred = p @ S0 + (p @ S1) * np.clip(D["slope"], 0, None) ** 1.3
        self.scale = float((pred @ D["slip"] + 0.02) / (pred @ pred + 0.02))

    def prob(self):
        q = np.exp(self.logp - self.logp.max(-1, keepdims=True))
        return q / q.sum(-1, keepdims=True)

    def layers(self):
        z = np.where(self.w > 0, self.wz / np.maximum(self.w, 1e-9), np.nan)
        if np.isnan(z).all():
            z = np.zeros((M, M))
            seen = np.zeros((M, M), bool)
        else:
            from scipy.ndimage import distance_transform_edt

            seen = self.w > 0
            ix = distance_transform_edt(~seen, return_distances=False, return_indices=True)
            z = z[tuple(ix)]
        step = np.where(self.zmax > self.zmin, self.zmax - self.zmin, 0.10)
        step = np.where(seen, step, 0.12)
        sd = np.where(seen, 0.035, 0.10)
        p_step = 1 - norm.cdf((STEP_MAX - step) / sd)
        gy, gx = np.gradient(gaussian_filter(z, 0.8), CELL)
        g = np.hypot(gx, gy)
        p_sl = 1 - norm.cdf((SLOPE_MAX - g) / np.where(seen, 0.05, 0.15))
        P = self.prob()
        sci = P @ SCI
        return dict(
            z=z,
            hazard=1 - (1 - p_step) * (1 - p_sl),
            p=P,
            s0=P @ S0 * self.scale,
            s1=P @ S1 * self.scale,
            sci=sci,
            seen=seen,
        )


def true_model(W):
    T = truth_layers(W)
    gy, gx = np.gradient(gaussian_filter(T["z"], 0.8), CELL)
    g = np.hypot(gx, gy)
    P = np.eye(3)[T["cls"]]
    return dict(
        z=T["z"],
        hazard=np.where((T["step"] > STEP_MAX) | (g > SLOPE_MAX), 1.0, 0.0),
        p=P,
        s0=P @ S0 * 1.35,
        s1=P @ S1 * 1.35,
        sci=T["sci"],
    )


NB = [(0, 1), (1, 0), (1, 1), (1, -1), (0, -1), (-1, 0), (-1, -1), (-1, 1)]


def edges(L):
    """For every grid edge: energy [kJ], expected hazard cells crossed, and distance spent away from science value [m]."""
    I, J, E, K, S = [], [], [], [], []
    id_ = np.arange(M * M).reshape(M, M)
    zs = gaussian_filter(L["z"], 0.8)
    for di, dj in NB:
        a = (slice(max(0, -di), M - max(0, di)), slice(max(0, -dj), M - max(0, dj)))
        b = (slice(max(0, di), M + min(0, di)), slice(max(0, dj), M + min(0, dj)))
        d = CELL * np.hypot(di, dj)
        s = (zs[b] - zs[a]) / d
        sl = np.clip(
            0.5 * (L["s0"][a] + L["s0"][b])
            + 0.5 * (L["s1"][a] + L["s1"][b]) * np.clip(s, 0, None) ** 1.3,
            0,
            0.93,
        )
        e = (MASS_G * (0.12 + np.clip(s, -0.05, None)) / 0.5 + 30 / 0.06) * d / (1 - sl) / 1000
        h = np.maximum(L["hazard"][a], L["hazard"][b])
        r = h * d / CELL + 0.5 * np.clip(sl - 0.4, 0, None) * d
        I.append(id_[a].ravel())
        J.append(id_[b].ravel())
        E.append(e.ravel())
        K.append(r.ravel())
        S.append((d * (1 - 0.5 * (L["sci"][a] + L["sci"][b]))).ravel())
    return [np.concatenate(x) for x in (I, J, E, K, S)]


def plan(ed, w, s, g):
    I, J, E, K, S = ed
    c = w[0] * E + w[1] * K * 12 + w[2] * S * 4 + 1e-4
    D, P = dijkstra(
        coo_matrix((c, (I, J)), (M * M, M * M)).tocsr(), indices=s, return_predecessors=True
    )
    q = [g]
    while q[-1] != s:
        q.append(P[q[-1]])
    return q[::-1]


def evaluate(path, et):
    """True energy, hazard cells crossed and science distance of a path."""
    I, J, E, K, S = et["e"]
    k = [et["idx"][(a, b)] for a, b in zip(path, path[1:])]
    return np.array([E[k].sum(), K[k].sum(), (et["len"][k] - S[k]).sum()])


def index(ed):
    I, J = ed[:2]
    L = CELL * np.where(((I // M) != (J // M)) & ((I % M) != (J % M)), np.sqrt(2), 1.0)
    return dict(
        e=ed, idx={(a, b): k for k, (a, b) in enumerate(zip(I.tolist(), J.tolist()))}, len=L
    )


WEIGHTS = [
    np.array([a, b, 1 - a - b])
    for a in (0.02, 0.1, 0.25, 0.45, 0.7)
    for b in (0.02, 0.1, 0.25, 0.5, 0.8)
    if a + b < 1.0
]


def true_cost(path, et, w):
    """Weighted cost of a path on the true map: the quantity the planner believes it is minimising."""
    I, J, E, K, S = et["e"]
    k = [et["idx"][(a, b)] for a, b in zip(path, path[1:])]
    return w[0] * E[k].sum() + w[1] * K[k].sum() * 12 + w[2] * S[k].sum() * 4
