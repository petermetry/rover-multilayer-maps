import json, os, time, pickle
from mapping import *

here = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(here, "..", "results")
SETS = {
    "camera": ["camera"],
    "depth": ["depth"],
    "camera + depth": ["camera", "depth"],
    "camera + depth + thermal": ["camera", "depth", "thermal"],
    "all four": ["camera", "depth", "thermal", "odometry"],
}
START, GOAL = (12, 12), (84, 86)


def free(T, c):
    """Hazard-free cell on firm ground closest to c: where the rover is parked, and where it is asked to go."""
    i, j = np.mgrid[0:M, 0:M]
    bad = gaussian_filter((T["hazard"] > 0.5).astype(float), 1) > 0.05
    return int(np.where(bad, 1e9, np.hypot(i - c[0], j - c[1])).argmin())


def one(seed):
    W = make_world(seed)
    S, D = sense(W, seed)
    T = true_model(W)
    et = index(edges(T))
    st, gl = free(T, START), free(T, GOAL)
    R, ref, maps = {}, None, {}
    best = [plan(et["e"], w, st, gl) for w in WEIGHTS]
    ft = np.array([evaluate(p, et) for p in best])
    J0 = np.array([true_cost(p, et, w) for p, w in zip(best, WEIGHTS)])
    tl = truth_layers(W)
    for k, u in SETS.items():
        L = LayeredMap(u)
        [L.add(s) for s in S]
        L.add_drive(D)
        Y = L.layers()
        ed = edges(Y)
        paths = [plan(ed, w, st, gl) for w in WEIGHTS]
        F = np.array([evaluate(p, et) for p in paths])
        q = L.n > 0
        hz = T["hazard"] > 0.5
        pr = Y["hazard"] > 0.5
        bal = evaluate(plan(ed, np.array([0.25, 0.5, 0.25]), st, gl), et)
        sl = lambda A, s: A["s0"] + A["s1"] * s**1.3
        rg = np.array([true_cost(p, et, w) / j - 1 for p, w, j in zip(paths, WEIGHTS, J0)])
        R[k] = dict(
            regret=float(rg.mean()),
            **{
                f"regret_{n}": float(rg[[w[a] > 0.44 for w in WEIGHTS]].mean())
                for a, n in enumerate(("energy", "risk", "science"))
            },
            cls=float((Y["p"].argmax(-1) == tl["cls"])[q].mean()),
            haz_found=float((pr & hz & q).sum() / max((hz & q).sum(), 1)),
            haz_false=float((pr & ~hz & q).sum() / (~hz & q).sum()),
            slip_rmse=float(np.sqrt(((sl(Y, 0.2) - sl(T, 0.2))[q] ** 2).mean())),
            energy=float(bal[0] / ft[:, 0].min()),
            hazards=float(bal[1]),
            science=float(bal[2]),
            seen=float(q.mean()),
        )
        maps[k] = (L, Y, F, paths)
    b = evaluate(plan(et["e"], np.array([0.25, 0.5, 0.25]), st, gl), et)
    R["perfect map"] = dict(
        regret=0.0, energy=float(b[0] / ft[:, 0].min()), hazards=float(b[1]), science=float(b[2])
    )
    return R, (W, S, D, T, maps, ft)


if __name__ == "__main__":
    t = time.time()
    A = []
    for s in range(40):
        A.append(one(s)[0])
        print(
            s,
            round(time.time() - t),
            {k: round(v["regret"], 2) for k, v in A[-1].items()},
            flush=True,
        )
    R = {
        k: {
            m: [
                float(np.mean([a[k][m] for a in A])),
                float(np.std([a[k][m] for a in A]) / np.sqrt(len(A))),
            ]
            for m in A[0][k]
        }
        for k in A[0]
    }
    json.dump(dict(mean=R, worlds=len(A), raw=A), open(f"{OUT}/results.json", "w"))
    for k, v in R.items():
        print("%-26s" % k, {m: round(x[0], 3) for m, x in v.items()})
