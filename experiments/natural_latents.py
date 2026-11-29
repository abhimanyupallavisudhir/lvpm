"""Natural latents (Wentworth & Lorell) and the latent bottleneck: checks for
section 8 of notes/latent-meaning.md.

A latent L over observables Y_1..Y_n is *natural* when it is a mediator (the
Y_i are independent given L) and a redund (each Y_i alone determines L). With
errors eps_med = TC(Y | L) and eps_red = max_i H(L | Y_i), the note proves

    L_tau(L) - min_Z L_tau(Z)  <=  eps_med + (1 + n tau) eps_red     for tau in [1/n, 1),

so an exact natural latent is the bottleneck optimum for every such tau, with
no forecast regret, and an approximate one is approximately optimal.

Run:  PYTHONPATH=. .venv/bin/python experiments/natural_latents.py     (about 15 s)
"""

import itertools

import numpy as np

from lvpm.latent_bottleneck import bottleneck_curve, entropy, model_from_coupling, model_joint, stats


def objective(pxy, tau):
    s = stats(pxy)
    return s["rate"] - tau * sum(s["i_views"])


def cond_entropy_latent_given(pxy, axes_kept):
    """H(X | Y_S) for a joint p(x, y), S = axes_kept (observable indices)."""
    n = pxy.ndim - 1
    drop = tuple(j + 1 for j in range(n) if j not in axes_kept)
    m = pxy.sum(axis=drop)
    return entropy(m) - entropy(m.sum(0))


def naturality_errors(pxy):
    n = pxy.ndim - 1
    return stats(pxy)["residual"], max(cond_entropy_latent_given(pxy, (i,)) for i in range(n))


def gacs_korner(py):
    """Entropy (bits) of the maximal common function of Y_1..Y_n: the connected
    components of the graph that links (i, a) and (j, b) whenever some outcome
    with positive probability has y_i = a and y_j = b."""
    n = py.ndim
    nodes = [(i, a) for i in range(n) for a in range(py.shape[i])]
    parent = {v: v for v in nodes}

    def find(v):
        while parent[v] != v:
            parent[v] = parent[parent[v]]
            v = parent[v]
        return v

    for y in zip(*np.nonzero(py > 0)):
        for i in range(1, n):
            parent[find((i, y[i]))] = find((0, y[0]))
    mass = {}
    for y in zip(*np.nonzero(py > 0)):
        r = find((0, y[0]))
        mass[r] = mass.get(r, 0.0) + py[y]
    return entropy(list(mass.values()))


def block_model(leak=0.0, n=3):
    """L in {0, 1}; Y_i in {0, 1, 2, 3}. Given L = 0 each Y_i falls in {0, 1},
    given L = 1 in {2, 3}, except that with probability `leak` it is drawn from
    the other block. The Y_i are independent given L. leak = 0 is an exact
    natural latent."""
    pi = np.array([0.4, 0.6])
    inside = [np.array([[.7, .3, 0, 0], [0, 0, .2, .8]]),
              np.array([[.5, .5, 0, 0], [0, 0, .6, .4]]),
              np.array([[.1, .9, 0, 0], [0, 0, .35, .65]]),
              np.array([[.8, .2, 0, 0], [0, 0, .5, .5]])][:n]
    conds = [(1 - leak) * c + leak * c[::-1] for c in inside]
    return model_joint(pi, conds)


def exact():
    pxy = block_model()
    py = pxy.sum(0)
    n = py.ndim
    h = entropy(pxy.sum(axis=tuple(range(1, n + 1))))
    e_med, e_red = naturality_errors(pxy)
    print(f"[1] Exact natural latent: n = {n} four-valued indicators, H(L) = {h:.4f} bits, "
          f"eps_med = {e_med:.1e}, eps_red = {e_red:.1e}")
    print(f"    Gacs-Korner common information of P(Y): {gacs_korner(py):.4f}")
    print("    tau     (1 - n tau) H(L)   min L_tau (|Z| = 4)   I(Z;Y)    H(L|Z)    I(Z;Y|L)   regret on P(Y)")
    for tau in (0.2, 0.3, 0.4, 0.6, 0.8, 0.95, 0.999):
        q = bottleneck_curve(py, 4, [tau], restarts=30, seed=0)[0]["q"]
        pzy = q * py
        s = stats(pzy)
        pi, conds = model_from_coupling(pzy)
        m = model_joint(pi, conds).sum(0)
        regret = float((py[py > 0] * np.log2(py[py > 0] / m[py > 0])).sum())
        # joint of (Z, L, Y): L is a function of Y here, so p(z, l, y) = q(z|y) p(l, y)
        pl_given_y = pxy / np.maximum(py, 1e-300)
        pzl = np.tensordot(pzy, pl_given_y, axes=(tuple(range(1, n + 1)), tuple(range(1, n + 1))))
        h_l_given_z = entropy(pzl) - entropy(pzl.sum(1))
        i_zy_given_l = s["rate"] - (entropy(pzl.sum(1)) + entropy(pzl.sum(0)) - entropy(pzl))
        print(f"    {tau:<7} {(1 - n * tau) * h:+.5f}           {objective(pzy, tau) + 0.0:+.5f}             "
              f"{abs(s['rate']):.4f}    {h_l_given_z:.1e}   {max(i_zy_given_l, 0):.1e}    {max(regret, 0):.1e}")


def approximate():
    print("[2] Approximate natural latents: gap L_tau(L) - min_Z L_tau(Z) against the bound "
          "eps_med + (1 + n tau) eps_red (bits)")
    print("    leak    mix     eps_med   eps_red   tau    gap       bound     lower bound holds for 2000 random Z")
    rng = np.random.default_rng(0)
    for leak, mix in ((0.0, 0.0), (0.001, 0.0), (0.01, 0.0), (0.0, 0.02), (0.01, 0.02), (0.05, 0.05)):
        pxy = block_model(leak)
        n = pxy.ndim - 1
        if mix:
            # a dependent component that the latent does not explain
            dep = np.zeros(pxy.shape[1:])
            for a in range(4):
                dep[(a,) * n] = 0.25
            pxy = (1 - mix) * pxy + mix * np.array([0.5, 0.5]).reshape((2,) + (1,) * n) * dep
        py = pxy.sum(0)
        h = entropy(pxy.sum(axis=tuple(range(1, n + 1))))
        e_med, e_red = naturality_errors(pxy)
        h_l_given_y = entropy(pxy) - entropy(py)
        for tau in (0.5, 0.9):
            best = min(objective(bottleneck_curve(py, k, [tau], restarts=20, seed=1)[0]["q"] * py, tau)
                       for k in (2, 4))
            gap = objective(pxy, tau) - best
            bound = e_med + (1 + n * tau) * e_red
            floor = (1 - n * tau) * h - e_med - h_l_given_y
            ok = best >= floor - 1e-9
            for _ in range(2000):
                k = int(rng.integers(2, 5))
                q = rng.dirichlet(np.full(k, rng.choice([0.05, 0.3, 1.0])), size=py.shape)
                q = q.transpose((n,) + tuple(range(n)))
                ok = ok and objective(q * py, tau) >= floor - 1e-9
            print(f"    {leak:<7} {mix:<7} {e_med:.4f}    {e_red:.4f}    {tau:<6} {abs(gap):.4f}    {bound:.4f}    {ok}")


def generic():
    """A generic noisy latent-class model has no natural latent, exact or
    approximate: no single indicator comes close to determining the latent."""
    def bern(v):
        v = np.asarray(v, dtype=float)
        return np.stack([1 - v, v], -1)

    print("[3] A generic latent-class model (three noisy binary indicators): the true latent is far from natural")
    pxy = model_joint(np.array([.4, .6]), [bern([.2, .85]), bern([.3, .9]), bern([.1, .7])])
    py = pxy.sum(0)
    e_med, e_red = naturality_errors(pxy)
    print(f"    eps_med = {e_med:.1e}, eps_red = max_i H(X|Y_i) = {e_red:.4f} bits of H(X) = "
          f"{entropy(pxy.sum(axis=(1, 2, 3))):.4f};  Gacs-Korner {gacs_korner(py):.4f}")
    for tau in (0.5, 0.9, 0.99):
        best = min(objective(bottleneck_curve(py, k, [tau], restarts=20, seed=2)[0]["q"] * py, tau) for k in (2, 3))
        print(f"    tau = {tau}: L_tau(true latent) - min L_tau = {objective(pxy, tau) - best:+.4f} bits "
              f"(bound {e_med + (1 + 3 * tau) * e_red:.2f}: vacuous)")


def batches():
    """Replicated indicators make a latent natural: group m conditionally i.i.d.
    binary indicators into each of n = 2 batches; eps_red falls geometrically."""
    print("[4] Batches of m replicated binary indicators (two-state latent, P(Y=1|x) = 0.2 / 0.85), n = 2 batches")
    print("    m     eps_red = H(X | one batch)    gap at tau = 0.9    bound")
    pi, c = np.array([.4, .6]), np.array([.2, .85])
    from scipy.stats import binom
    for m in (1, 2, 4, 8, 16, 32):
        counts = np.stack([binom.pmf(np.arange(m + 1), m, c[x]) for x in range(2)])  # (2, m+1): sufficient
        pxy = model_joint(pi, [counts, counts])
        py = pxy.sum(0)
        e_med, e_red = naturality_errors(pxy)
        tau = 0.9
        best = min(objective(bottleneck_curve(py, k, [tau], restarts=10, seed=3)[0]["q"] * py, tau) for k in (2, 3))
        print(f"    {m:<5} {e_red:.5f}                       {objective(pxy, tau) - best:+.5f}             "
              f"{e_med + (1 + 2 * tau) * e_red:.5f}")


if __name__ == "__main__":
    exact()
    approximate()
    generic()
    batches()
