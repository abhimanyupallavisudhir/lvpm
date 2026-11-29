"""Why have a latent at all? Checks for section 7 of notes/latent-meaning.md.

  [1] The tempered score never asks for a latent: E S_tau <= -tau H(Y), with
      equality for a model with no hidden node and all edges among observables.
  [2] What a latent model adds is a rule for new indicators: the posterior is a
      sufficient statistic of the resolved indicators, and the forecasts of any
      number of new indicators span a |Z|-dimensional space of functions of the
      history. Prices of indicators alone are not a sufficient public state.
  [3] Genuine underdetermination is disagreement about indicators not yet posed.
      Replicated indicators reveal the moments of the mixing measure.
  [4] Held-out scoring: the gain of a summary T of the resolved indicators on the
      unresolved ones is I(T; Y_B), at most I(Y_A; Y_B).
  [5] With agreed links, the log score is strictly proper for the latent
      distribution iff the pattern likelihoods are linearly independent.
  [6] New units: a model's parameters must be learned, and each costs about
      1/(2N) nats of held-out log score after N units.
  [7] One exponent per indicator: tau_i is the relative price of information
      about indicator i.

Run:  PYTHONPATH=. .venv/bin/python experiments/generalisation.py     (about 20 s)
"""

import itertools

import numpy as np
from scipy.optimize import linprog
from scipy.stats import binom

from lvpm.dag import LatentDAG
from lvpm.latent_bottleneck import em, entropy, model_joint, posterior

LN2 = np.log(2)


def bern(v):
    v = np.asarray(v, dtype=float)
    return np.stack([1 - v, v], -1)


def random_model(rng, k, n, lo=0.05, hi=0.95):
    return rng.dirichlet(np.full(k, 3.0)), [bern(rng.uniform(lo, hi, k)) for _ in range(n)]


# ------------------------------------------------------------------ [1]
def never_asks():
    print("[1] Expected tempered score (bits) of the best model of each structure; "
          "the bound is -tau H(Y)")
    rng = np.random.default_rng(0)
    pi, cs = np.array([.4, .6]), [bern([.2, .9]), bern([.3, .8]), bern([.25, .85])]
    py = model_joint(pi, cs).sum(0)
    ys = ["A", "B", "C"]
    star = lambda k: LatentDAG({"X": k, **{y: 2 for y in ys}}, {y: ["X"] for y in ys}, ys)
    chain = LatentDAG({"X": 2, "Z": 2, **{y: 2 for y in ys}},
                      {"Z": ["X"], "A": ["X"], "B": ["Z"], "C": ["Z"]}, ys)
    mixed = LatentDAG({"X": 2, **{y: 2 for y in ys}}, {"A": ["X"], "B": ["X", "A"], "C": ["X"]}, ys)
    table = LatentDAG({y: 2 for y in ys}, {"B": ["A"], "C": ["A", "B"]}, ys)
    print("    tau     2-state latent   8-state latent   two-level latent   latent + edge A->B   "
          "no latent, all edges   -tau H(Y)")
    for tau in (1.0, 0.99, 0.9, 0.5):
        row = []
        for d in (star(2), star(8), chain, mixed):
            row.append(d.score(d.fit(py, tau=tau, rng=rng, restarts=20), py, tau))
        row.append(table.score(table.m_step(py), py, tau))
        bound = -tau * entropy(py)
        assert all(r <= bound + 1e-9 for r in row)
        print(f"    {tau:<7} " + "".join(f"{r:<17.5f}" for r in row[:2]) + f"{row[2]:<19.5f}{row[3]:<21.5f}"
              f"{row[4]:<23.5f}{bound:.5f}")
    # the shortfall of a latent structure is (1 - tau) I(H;Y) + D_H + tau D_Y at its optimum
    d, tau = star(2), 0.9
    c = d.fit(py, tau=tau, rng=rng, restarts=20)
    inf = d.info(d.coupling(c, py, tau))
    short = (1 - tau) * inf["rate"] + inf["d_hidden"] + tau * inf["d_observed"]
    print(f"    shortfall of the 2-state latent at tau = 0.9: {-tau * entropy(py) - d.score(c, py, tau):.6f}; "
          f"(1 - tau) I(H;Y) + D_H + tau D_Y = {short:.6f}")


# ------------------------------------------------------------------ [2]
def extension():
    print("[2] New indicators attached to a latent")
    rng = np.random.default_rng(1)
    k, n, new = 3, 5, 10
    pi, cs = random_model(rng, k, n + new)
    post = posterior(pi, cs[:n]).reshape(k, -1)                      # q(z | y_A), (k, 2^n)
    links = np.stack([c[:, 1] for c in cs[n:]])                      # (new, k): P(Y_new = 1 | z)
    via_posterior = links @ post                                     # (new, 2^n)
    joint = model_joint(pi, cs).sum(0)                               # full table over A and the new ones
    worst = 0.0
    for j in range(new):
        axes = tuple(n + i for i in range(new) if i != j)
        pj = joint.sum(axis=axes).reshape(-1, 2)                     # p(y_A, y_new_j)
        worst = max(worst, np.abs(pj[:, 1] / pj.sum(1) - via_posterior[j]).max())
    sv = np.linalg.svd(via_posterior - via_posterior.mean(1, keepdims=True), compute_uv=False)
    print(f"    k = {k} states, {n} resolved binary indicators, {new} new ones")
    print(f"    forecast from the posterior vs the exact conditional P(Y_new | y_A): max difference {worst:.1e}")
    print(f"    numbers needed per new indicator: {k} (its link) against {2 ** n} (one per history)")
    print("    singular values of the centred forecasts as functions of the history: "
          + " ".join(f"{s:.2e}" for s in sv[:5]) + f"   (rank {int((sv > 1e-10).sum())} = k - 1)")
    # prices alone are not a sufficient public state
    pi2, ci = np.array([.5, .5]), np.array([.1, .9])
    out = []
    for cj in (np.array([.2, .8]), np.array([.5, .5])):
        out.append((float(pi2 @ cj), float(pi2 @ (cj * ci)) / float(pi2 @ cj)))
    print("    two links for indicator j with the same price: "
          f"P(Y_j=1) = {out[0][0]:.2f} and {out[1][0]:.2f}, but P(Y_i=1 | Y_j=1) = {out[0][1]:.2f} and {out[1][1]:.2f}")


# ------------------------------------------------------------------ [3]
def tail_range(weights, atoms, m, grid, thr=0.8):
    """Range of nu(rho > thr) over all mixing measures on `grid` that give m
    exchangeable replicates the same law as the measure (weights, atoms)."""
    target = sum(w * binom.pmf(np.arange(m + 1), m, a) for w, a in zip(weights, atoms))
    a_eq = np.stack([binom.pmf(j, m, grid) for j in range(m + 1)])
    c = (grid > thr).astype(float)
    lo = linprog(c, A_eq=a_eq, b_eq=target, bounds=(0, None), method="highs")
    hi = linprog(-c, A_eq=a_eq, b_eq=target, bounds=(0, None), method="highs")
    return lo.fun, -hi.fun


def new_indicators():
    print("[3] Genuine underdetermination is disagreement about indicators not yet posed")
    for name, w, a in (("(a) coin flip: rho = 0.5", [1.0], [0.5]),
                       ("(b) decisive state: rho = 0.9 or 0.1", [0.5, 0.5], [0.9, 0.1])):
        w, a = np.array(w), np.array(a)
        print(f"    world {name}: P(Y_1=1) = {w @ a:.2f}, P(replicate = 1 | Y_1=1) = {w @ a ** 2 / (w @ a):.2f}")
    grid = np.linspace(0, 1, 401)
    print("    range of nu(rho > 0.8) given the law of m replicates of the indicator (truth: 0 in (a), 0.5 in (b))")
    print("    m      world (a)            world (b)")
    for m in (1, 2, 3, 4, 5, 10, 20):
        ra = tail_range([1.0], [0.5], m, grid)
        rb = tail_range([0.5, 0.5], [0.9, 0.1], m, grid)
        print(f"    {m:<6} [{abs(ra[0]):.3f}, {abs(ra[1]):.3f}]       [{abs(rb[0]):.3f}, {abs(rb[1]):.3f}]")
    # two indicators: the fiber of two-state models with the same P(Y_1, Y_2), and a replicate of indicator 1
    pi, a, b = 0.5, np.array([.2, .8]), np.array([.3, .9])
    target = model_joint(np.array([1 - pi, pi]), [bern(a), bern(b)]).sum(0)
    preds = []
    for p, a0, a1 in itertools.product(np.linspace(.05, .95, 37), np.linspace(.01, .99, 99), np.linspace(.01, .99, 99)):
        if a1 <= a0:
            continue
        # solve the two links of indicator 2 from P(Y_2=1 | Y_1): linear in (b0, b1)
        w = np.array([[(1 - p) * a0, p * a1], [(1 - p) * (1 - a0), p * (1 - a1)]])
        if abs(w.sum() - 1) > 1e-12 or abs(w[0].sum() - target[1].sum()) > 2e-3:
            continue
        try:
            b01 = np.linalg.solve(w, np.array([target[1, 1], target[0, 1]]))
        except np.linalg.LinAlgError:
            continue
        if b01.min() < 0 or b01.max() > 1:
            continue
        m2 = model_joint(np.array([1 - p, p]), [bern([a0, a1]), bern(b01)]).sum(0)
        if np.abs(m2 - target).max() > 2e-3:
            continue
        num = (1 - p) * a0 * a0 * b01[0] + p * a1 * a1 * b01[1]
        preds.append(num / m2[1, 1])
    print(f"    {len(preds)} two-state models reproduce P(Y_1, Y_2) to 0.002; their forecasts of a replicate of "
          f"indicator 1 given y = (1, 1) range over [{min(preds):.3f}, {max(preds):.3f}]")


# ------------------------------------------------------------------ [4]
def held_out():
    print("[4] Held-out scoring: expected log score on unresolved indicators B given resolved A (bits)")
    rng = np.random.default_rng(3)
    k, na, nb = 3, 4, 2
    pi, cs = random_model(rng, k, na + nb, lo=0.1, hi=0.9)
    joint = model_joint(pi, cs).sum(0).reshape(2 ** na, 2 ** nb)      # p(y_A, y_B)
    pa, pb = joint.sum(1), joint.sum(0)
    h_b = entropy(pb)
    h_b_given_a = entropy(joint) - entropy(pa)
    i_ab = h_b - h_b_given_a
    post = posterior(pi, cs[:na]).reshape(k, -1)                      # (k, 2^na)

    def gain_of_summary(labels):
        """Bayes-optimal forecast of Y_B from T = labels[y_A]; returns (gain, I(T; Y_B))."""
        t = np.zeros((labels.max() + 1, 2 ** nb))
        np.add.at(t, labels, joint)
        pt = t.sum(1)
        cond = t / np.maximum(pt[:, None], 1e-300)
        score = float((joint * np.log2(np.maximum(cond[labels], 1e-300))).sum())
        i_tb = entropy(pt) + h_b - entropy(t)
        return score + h_b, i_tb

    print(f"    no transfer (price B at its marginal): {-h_b:.4f};  true latent: {-h_b_given_a:.4f};  "
          f"gain = I(Y_A; Y_B) = {i_ab:.4f}")
    # the posterior is sufficient: as a summary it loses nothing
    _, inv = np.unique(np.round(post.T, 12), axis=0, return_inverse=True)
    g, i_tb = gain_of_summary(inv.ravel())
    print(f"    summary = the posterior over Z:          gain {g:.4f}, I(T; Y_B) = {i_tb:.4f}")
    g, i_tb = gain_of_summary(post.argmax(0))
    print(f"    summary = the most probable state:       gain {g:.4f}, I(T; Y_B) = {i_tb:.4f}")
    g, i_tb = gain_of_summary((post.argmax(0) == 0).astype(int))
    print(f"    summary = whether state 0 is most likely: gain {g:.4f}, I(T; Y_B) = {i_tb:.4f}")
    # a two-state model fitted to the whole table
    full = model_joint(pi, cs).sum(0)
    p2, c2 = em(full, 2, np.random.default_rng(0))
    m2 = model_joint(p2, c2).sum(0).reshape(2 ** na, 2 ** nb)
    cond2 = m2 / m2.sum(1, keepdims=True)
    score2 = float((joint * np.log2(cond2)).sum())
    print(f"    best two-state latent model:              gain {score2 + h_b:.4f}")


# ------------------------------------------------------------------ [5]
def agreed_links():
    print("[5] Agreed links: rank of the pattern-likelihood matrix (columns = k = 6 latent states)")
    rng = np.random.default_rng(4)
    k = 6
    for n in (1, 2, 3, 4):
        ranks = []
        for _ in range(200):
            cs = [bern(rng.uniform(0.05, 0.95, k)) for _ in range(n)]
            m = model_joint(np.ones(k), cs).reshape(k, -1).T          # (2^n patterns, k)
            ranks.append(np.linalg.matrix_rank(m, tol=1e-10))
        note = "strictly proper for the latent distribution" if min(ranks) == k else "some latent beliefs unpriced"
        print(f"    {n} binary indicators ({2 ** n} patterns): rank {min(ranks)}-{max(ranks)} over 200 draws: {note}")


# ------------------------------------------------------------------ [6]
def new_units():
    print("[6] New units: expected held-out loss KL(p || fitted) in nats after N units, times 2N "
          "(theory: the number of free parameters)")
    n = 6
    truths = {}
    pi, cs = np.array([.45, .55]), [bern(v) for v in ([.2, .8], [.3, .9], [.15, .7], [.25, .75], [.1, .6], [.35, .85])]
    truths["two-state latent (well specified)"] = model_joint(pi, cs).sum(0)
    # the same with a direct dependence of indicator 2 on indicator 1, which no single latent of 2 states explains
    j = model_joint(pi, cs)
    tilt = np.ones((2, 2))
    tilt[0, 0] = tilt[1, 1] = 1.6
    j = j * tilt.reshape((1, 2, 2) + (1,) * (n - 2))
    truths["two-state latent plus an edge Y1 -> Y2"] = (j / j.sum()).sum(0)
    for name, p in truths.items():
        pk, ck = em(p, 2, np.random.default_rng(0))
        mk = model_joint(pk, ck).sum(0)
        bias = float((p * np.log(p / mk)).sum())
        print(f"    truth: {name}; KL to the best two-state latent model = {bias:.5f} nats")
        print("    N        saturated table (63 parameters)     two-state latent (13 parameters)")
        for nn in (100, 300, 1000, 3000, 10000, 30000):
            rng = np.random.default_rng(nn)
            kl_table, kl_latent = [], []
            for _ in range(20):
                counts = rng.multinomial(nn, p.ravel()).reshape(p.shape)
                table = (counts + 0.5) / (nn + 0.5 * p.size)
                kl_table.append(float((p * np.log(p / table)).sum()))
                emp = (counts + 1e-3) / (counts + 1e-3).sum()
                best = None
                for r in range(2):
                    pk, ck = em(emp, 2, np.random.default_rng(1000 * nn + r), iters=1500, tol=1e-10)
                    mk = model_joint(pk, ck).sum(0)
                    ll = float((emp * np.log(mk)).sum())
                    if best is None or ll > best[0]:
                        best = (ll, mk)
                kl_latent.append(float((p * np.log(p / best[1])).sum()))
            a, b = np.mean(kl_table), np.mean(kl_latent)
            print(f"    {nn:<8} KL {a:.5f}  (x 2N = {2 * nn * a:6.1f})          KL {b:.5f}  (x 2N = {2 * nn * b:6.1f})"
                  + ("   latent better" if b < a else "   table better"))


# ------------------------------------------------------------------ [7]
def per_indicator_weights():
    """One exponent per indicator: max E S = -min [I(X;Y) - sum_i tau_i I(X;Y_i)] - sum_i tau_i H(Y_i).
    The latent pays one unit per bit it carries and earns tau_i per bit about indicator i."""
    from lvpm.latent_bottleneck import stats
    print("[7] One exponent per indicator (the relative price of information about that indicator)")
    rng = np.random.default_rng(7)
    py = model_joint(np.array([.4, .6]), [bern([.2, .85]), bern([.3, .9]), bern([.1, .7])]).sum(0)
    ys = ["A", "B", "C"]
    d = LatentDAG({"X": 2, **{y: 2 for y in ys}}, {y: ["X"] for y in ys}, ys)
    h = [entropy(py.sum(axis=tuple(j for j in range(3) if j != i))) for i in range(3)]
    for taus in ((0.9, 0.9, 0.9), (0.95, 0.6, 0.3), (0.9, 0.1, 0.1)):
        tau = dict(zip(ys, taus))
        c = d.fit(py, tau=tau, rng=rng, restarts=30, iters=20000, tol=1e-14)
        s = stats(d.coupling(c, py, tau))
        rhs = -(s["rate"] - sum(t * i for t, i in zip(taus, s["i_views"]))) - sum(t * x for t, x in zip(taus, h))
        print(f"    tau = {taus}: E S = {d.score(c, py, tau):.6f}, identity {rhs:.6f};  "
              f"I(X;Y_i) = " + ", ".join(f"{i:.3f}" for i in s["i_views"]))


if __name__ == "__main__":
    never_asks()
    extension()
    new_indicators()
    held_out()
    agreed_links()
    new_units()
    per_indicator_weights()
