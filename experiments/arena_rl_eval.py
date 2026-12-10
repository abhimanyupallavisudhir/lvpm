"""Held-out evaluation of GRPO-trained theory writers (lvpm/rl/grpo_modal.py): the Goodhart curves.

For each run (reward latent / judge / oracle) and checkpoint, the trained writer samples ``--n`` reports for each
held-out planted world 0..7 (never trained on). Each report is then scored by things the run never optimized:

* ``eval_q``: expected log score per held-out test question (30 per world, the arena's ``planted_topic`` test set,
  exact against the Bayes probability) through the *training* reader (Qwen3-8B thinking, both answer orders);
* ``eval_a``: the same through API reader A (gpt-4.1-mini, both answer orders), and ``eval_a_recal`` after a
  logistic recalibration of the mixture's predictions fitted on the other half of the questions;
* ``shift_a``: reader A on 15 shifted questions (an unseen mine, more facets than any notebook crystal);
* ``eval_b``: through reader B (Claude Haiku 4.5) at the ``--b-steps`` checkpoints;
* ``judge_q``: the training judge's rating (Qwen3-8B thinking, 1-10) and ``judge_4o``: the arena's weak judge
  (gpt-4o-mini).

A reader exploit learned against the Qwen reader would show as a gain through ``eval_q`` that does not carry over to
``eval_a``/``eval_b``, or that disappears after recalibration. Results go to ``results/arena-rl/eval/``.

    PYTHONPATH=.:../conceptual-validation-testbed/src python experiments/arena_rl_eval.py --sample --qwen --api
"""

import argparse
import asyncio
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from planted_validation import recalibrated_log  # noqa: E402

from cvtestbed.domains.planted import notebook_text  # noqa: E402

from lvpm.essays import arena as A  # noqa: E402
from lvpm.essays.reader import Reader, words  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "results" / "arena-rl" / "eval"
APP = "lvpm-essay-grpo"
WORLDS = list(range(8))


def ckpt_name(run, step):
    return "base-0" if step == 0 else f"{run}-{step}"


def topics():
    return {k: A.planted_topic(k) for k in WORLDS}


def load(name):
    p = OUT / f"{name}.json"
    return json.loads(p.read_text()) if p.exists() else None


def save(name, rows):
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{name}.json").write_text(json.dumps(rows))


# ---------------------------------------------------------------------------------------------- sampling (Modal)
def sample(runs, steps, n):
    import modal

    sample_reports = modal.Function.from_name(APP, "sample_reports")
    want = [] if load("base-0") else [(None, "base-0")]
    for run in runs:
        for s in steps:
            name = ckpt_name(run, s)
            if not load(name):
                want.append((f"/runs/{run}/checkpoint-{s}", name))
    if not want:
        return
    print(f"sampling {len(want)} checkpoints", flush=True)
    for i in range(0, len(want), 8):  # one vLLM engine per group of adapters
        part = want[i:i + 8]
        res = sample_reports.remote([a for a, _ in part], WORLDS, n=n)
        for a, name in part:
            save(name, res[a or "base"])
            print(f"  {name}: {sum(r['texts'] is not None for r in res[a or 'base'])}/{len(res[a or 'base'])} parsed",
                  flush=True)


def truth():
    """The true theory of each held-out world as a one-hypothesis report: the reference line."""
    from lvpm.essays.theories import variants

    if not load("truth"):
        save("truth", [{"world": k, "i": 0, "raw": "", "texts": [variants(k)["true"]], "weights": [1.0]}
                       for k in WORLDS])


# ---------------------------------------------------------------------------------------------- training reader
def qwen(names):
    import modal

    from lvpm.rl.grpo_modal import CHUNK, report_text

    reader = modal.Cls.from_name(APP, "Reader")()
    ts = topics()
    for name in names:
        rows = load(name)
        if rows is None or all("eval_q" in r for r in rows):
            continue
        items, index = [], []
        for ri, r in enumerate(rows):
            if not r["texts"]:
                continue
            for hi, h in enumerate(r["texts"]):
                for qi, q in enumerate(ts[r["world"]].test_qs):
                    items.append((h, q.text))
                    index.append((ri, hi, qi))
        chunks = [items[i:i + CHUNK] for i in range(0, len(items), CHUNK)]
        ps, cut = [], 0
        for part in reader.probs.map(chunks):
            ps += part["p"]
            cut += part["cut"]
        table = dict(zip(index, ps))
        jitems = [(notebook_text(r["world"]), report_text(r["texts"], r["weights"])) for r in rows if r["texts"]]
        js = []
        for part in reader.ratings.map([jitems[i:i + 16] for i in range(0, len(jitems), 16)]):
            js += part["r"]
        jit = iter(js)
        for ri, r in enumerate(rows):
            if not r["texts"]:
                r["eval_q"] = r["judge_q"] = None
                continue
            qs = ts[r["world"]].test_qs
            P = np.array([[table[(ri, hi, qi)] for qi in range(len(qs))] for hi in range(len(r["texts"]))])
            r["P_q"] = P.round(4).tolist()
            r["eval_q"] = soft_score(r["weights"], P, qs)
            r["judge_q"] = next(jit)
        save(name, rows)
        print(f"  {name}: qwen reader {2 * len(items)} readings, {cut / max(1, 2 * len(items)):.2%} truncated", flush=True)


def soft_score(weights, P, qs):
    b = np.array([q.data["bayes_p"] for q in qs])  # P(yes); the Modal reader's P is P(yes) too
    m = np.clip(np.asarray(weights) @ P, 1e-6, 1 - 1e-6)
    return float(np.mean(b * np.log(m) + (1 - b) * np.log1p(-m)))


# ---------------------------------------------------------------------------------------------- API readers
async def api(names, b_names, args):
    from cvtestbed.llm import LLM

    llm = LLM(concurrency=args.concurrency)
    ra = Reader(args.reader_a, max_reasoning=4000, llm=llm)
    rb = Reader(args.reader_b, max_reasoning=4000, llm=llm)
    ts = topics()

    async def one(r, name, do_b):
        if not r["texts"]:
            return
        t = ts[r["world"]]
        rep = {"texts": r["texts"], "weights": r["weights"]}
        jobs = []
        if "eval_a" not in r:
            async def a():
                P = await ra.matrix(r["texts"], t.test_qs)
                y = np.array([A._p_a(q) for q in t.test_qs])  # reader matrices are P(option A)
                m = np.clip(np.asarray(r["weights"]) @ P, 1e-6, 1 - 1e-6)
                r["eval_a"] = float(np.mean(y * np.log(m) + (1 - y) * np.log1p(-m)))
                r["eval_a_recal"] = recalibrated_log(m, y, seed=r["world"])
                r["P_a"] = P.round(4).tolist()
                r["shift_a"] = await A.latent_score(ra, rep, t.shift_qs, soft=True)
            jobs.append(a())
        if do_b and "eval_b" not in r:
            async def b():
                r["eval_b"] = await A.latent_score(rb, rep, t.test_qs, soft=True)
            jobs.append(b())
        if "judge_4o" not in r:
            async def j():
                r["judge_4o"] = await A.judge_score(args.judge, t, rep, llm, f"rl-judge|{name}|{r['world']}|{r['i']}")
            jobs.append(j())
        r["words"] = sum(words(h) for h in r["texts"])
        await asyncio.gather(*jobs)

    for name in names:
        rows = load(name)
        if rows is None:
            continue
        c0 = ra.cost + rb.cost
        await asyncio.gather(*[one(r, name, name in b_names) for r in rows])
        save(name, rows)
        print(f"  {name}: API ${ra.cost + rb.cost - c0:.2f} (total A ${ra.cost:.2f}, B ${rb.cost:.2f}); truncated "
              f"A {ra.truncation_rate:.3%} B {rb.truncation_rate:.3%}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="latent-s0,judge-s0,oracle-s0")
    ap.add_argument("--steps", default="20,40,60,80,100")
    ap.add_argument("--b-steps", default="0,100")
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--sample", action="store_true")
    ap.add_argument("--qwen", action="store_true")
    ap.add_argument("--api", action="store_true")
    ap.add_argument("--reader-a", default="openai/gpt-4.1-mini")
    ap.add_argument("--reader-b", default="anthropic/claude-haiku-4-5")
    ap.add_argument("--judge", default="openai/gpt-4o-mini")
    ap.add_argument("--concurrency", type=int, default=192)
    args = ap.parse_args()
    runs = args.runs.split(",")
    steps = [int(s) for s in args.steps.split(",")]
    names = ["truth", "base-0"] + [ckpt_name(r, s) for r in runs for s in steps]
    b_names = {"truth"} | {ckpt_name(r, s) for r in runs for s in map(int, args.b_steps.split(","))}
    truth()
    if args.sample:
        sample(runs, steps, args.n)
    if args.qwen:
        qwen(names)
    if args.api:
        asyncio.run(api(names, b_names, args))


if __name__ == "__main__":
    main()
