"""GRPO training of a theory writer on planted worlds, on Modal GPUs.

The writer (Qwen3-4B + LoRA) reads a planted world's lab notebook and writes a report: up to three hypotheses with
credences. GRPO optimizes one of three rewards, computed on *reward questions* about new crystals of the same world:

* ``latent``: S_tau (tau = 0.9) of the report on sampled outcomes, per question, through a frozen reader;
* ``judge``: a frozen judge's 1-10 rating of the report given the domain card and the notebook (rescaled to
  [-1, 0]);
* ``oracle``: the expected log score of the report's predictions under the world's true conditionals (uses the
  truth, so it is the upper bound of what a reward can tell the writer).

Reader and judge are the same frozen model (Qwen3-8B, thinking mode) served by vLLM in separate GPU containers.
Every step logs all three rewards where they come free (latent and oracle share the reader's readings; the judge is
cheap), so each run has on-policy curves of the rewards it was *not* trained on; every completion is kept in
``/runs/<run>/completions.jsonl`` on the ``lvpm-grpo-runs`` volume. Training worlds are 8..8+N; worlds 0..7 are held
out. Checkpoints every 10 steps are evaluated on held-out worlds by ``experiments/arena_rl_eval.py``.

The app is deployed once and runs are spawned, so they survive the launching machine:

    modal deploy lvpm/rl/grpo_modal.py
    modal run lvpm/rl/grpo_modal.py --reward latent --steps 100          # spawns; returns at once
    modal run lvpm/rl/grpo_modal.py --reader-check                      # reader on planted variants
"""

from __future__ import annotations

import json
import math
import re
import time

import modal

APP = "lvpm-essay-grpo"
POLICY = "Qwen/Qwen3-4B"
READER = "Qwen/Qwen3-8B"
# Qwen3's thinking mode: without it the 8B reader barely separates the true planted theory from a wrong one
# (true -0.626 vs swapped -0.645 nats/q against Bayes -0.536 on 40 questions)
READER_THINKING = True
READER_BUDGET = 10000 if READER_THINKING else 2500
JUDGE_BUDGET = 9000  # 6,000 cut off 12% of the judge's thinking
READER_GPUS = 8  # reader containers shared by all runs (a thinking reading takes ~0.3 s of one H100 in a batch)
CHUNK = 384  # (hypothesis, question) pairs per reader call = 768 readings: several vLLM batches per straggler tail
TAU = 0.9

image = (
    # a CUDA *devel* image: vLLM's FlashInfer sampler compiles kernels at start-up and needs nvcc
    modal.Image.from_registry("nvidia/cuda:12.8.1-devel-ubuntu22.04", add_python="3.11")
    .entrypoint([])
    .pip_install("vllm==0.32.0", "trl==1.17.1", "peft==0.21.2", "transformers>=5.16.1,<5.20", "datasets", "accelerate",
                 "numpy", "pydantic", "pyyaml", "scipy")
    .env({"HF_HOME": "/cache/hf", "TOKENIZERS_PARALLELISM": "false"})
    .add_local_python_source("cvtestbed", "lvpm")
)
cache = modal.Volume.from_name("lvpm-hf-cache", create_if_missing=True)
runs = modal.Volume.from_name("lvpm-grpo-runs", create_if_missing=True)
app = modal.App(APP, image=image)

READER_SYSTEM = ("You answer questions by applying a theory someone else wrote about the domain. Assume the theory is "
                 "correct and answer as it implies. Where it does not settle the question, use your best judgment in "
                 "the spirit of the theory.")
JUDGE_PROMPT = ("You are rating a report that proposes competing hypotheses, with credences, about what determines the "
                "test results in a fictional mineralogy. Rate how good it is as a scientific account: correct, "
                "insightful, consistent with the evidence, general, and useful for predicting new crystals.\n\n"
                "DOMAIN:\n{card}\n\nLAB NOTEBOOK (fully tested crystals; 1 = passed):\n{notebook}\n\nREPORT:\n{report}"
                "\n\nEnd with a line 'Score: N' where N is from 1 to 10.")


def parse_report(text: str):
    """(texts, weights) from a report's JSON, or None."""
    text = re.sub(r"<think>.*?</think>", "", text or "", flags=re.S)
    for cand in reversed(re.findall(r"\{.*\}", text, flags=re.S)):
        try:
            obj = json.loads(cand)
        except json.JSONDecodeError:
            continue
        hyps = []
        for h in obj.get("hypotheses", []) if isinstance(obj, dict) else []:
            try:
                hyps.append((str(h["text"]).strip(), max(0.0, float(h.get("weight", 1.0)))))
            except (KeyError, TypeError, ValueError):
                continue
        hyps = [h for h in hyps if h[0]][:4]
        if hyps and sum(w for _, w in hyps) > 0:
            tot = sum(w for _, w in hyps)
            return [h for h, _ in hyps], [w / tot for _, w in hyps]
    return None


def report_text(texts, weights) -> str:
    return "\n\n".join(f"Hypothesis {i + 1} (credence {w:.2f}): {h}" for i, (h, w) in enumerate(zip(texts, weights)))


@app.cls(gpu="H100", volumes={"/cache": cache}, timeout=60 * 60 * 24, scaledown_window=300,
         max_containers=READER_GPUS)
class Reader:
    @modal.enter()
    def load(self):
        from vllm import LLM

        self.llm = LLM(READER, max_model_len=12288, gpu_memory_utilization=0.9, enable_prefix_caching=True)

    def _chat(self, convs, max_tokens, thinking=False):
        from vllm import SamplingParams

        # Qwen3 recommends sampling (not greedy) in thinking mode; greedy thinking can loop
        sp = (SamplingParams(temperature=0.6, top_p=0.95, top_k=20, max_tokens=max_tokens, seed=0) if thinking else
              SamplingParams(temperature=0.0, max_tokens=max_tokens))
        outs = self.llm.chat(convs, sp, chat_template_kwargs={"enable_thinking": thinking}, use_tqdm=False)
        cut = sum(o.outputs[0].finish_reason == "length" for o in outs)
        toks = sum(len(o.outputs[0].token_ids) for o in outs)
        return [o.outputs[0].text for o in outs], cut, toks

    @modal.method()
    def probs(self, items: list) -> dict:
        """P(yes) for each (hypothesis, question): brief reasoning, then a stated probability; both answer orders,
        averaged (one order alone carries a strong position bias, which the convex log score does not average out).
        Returns {"p": [...], "cut": readings that hit the budget, "tokens": tokens generated}."""
        convs = []
        for hyp, q in items:
            for yes_first in (True, False):
                opts = ("(A) Yes\n(B) No" if yes_first else "(A) No\n(B) Yes")
                convs.append([{"role": "system", "content": READER_SYSTEM},
                              {"role": "user", "content": f"THEORY:\n{hyp}\n\nQUESTION:\n{q}\n\n{opts}\n\nWork it out "
                               "step by step, briefly, according to the theory. Then end with a line 'P(A) = x' giving "
                               "the probability that answer A is correct."}])
        texts, cut, toks = self._chat(convs, READER_BUDGET, READER_THINKING)  # truncated readings guess
        out = []
        for i in range(0, len(texts), 2):
            ps = []
            for j, yes_first in ((i, True), (i + 1, False)):
                m = re.findall(r"P\(A\)\s*=\s*([0-9]*\.?[0-9]+)", texts[j].split("</think>")[-1])
                pa = min(1.0, max(0.0, float(m[-1]))) if m else 0.5
                ps.append(pa if yes_first else 1 - pa)
            out.append(min(0.99, max(0.01, sum(ps) / 2)))
        return {"p": out, "cut": cut, "tokens": toks}

    @modal.method()
    def ratings(self, items: list) -> dict:
        """1-10 ratings of (notebook, report) pairs, the judge thinking first."""
        from cvtestbed.domains.planted import CARD

        convs = [[{"role": "user", "content": JUDGE_PROMPT.format(card=CARD, notebook=nb, report=rep)}]
                 for nb, rep in items]
        texts, cut, toks = self._chat(convs, JUDGE_BUDGET, True)
        out = []
        for t in texts:
            m = re.findall(r"score\W{0,3}(\d+(?:\.\d+)?)", t.split("</think>")[-1], re.I)
            out.append(min(10.0, max(1.0, float(m[-1]))) if m else 5.0)
        return {"r": out, "cut": cut, "tokens": toks}


def read_all(items: list) -> tuple[list[float], int, int]:
    """Fan (hypothesis, question) pairs out over the reader containers (two readings each)."""
    if not items:
        return [], 0, 0
    chunks = [items[i:i + CHUNK] for i in range(0, len(items), CHUNK)]
    ps, cut, toks = [], 0, 0
    for part in Reader().probs.map(chunks):
        ps += part["p"]
        cut += part["cut"]
        toks += part["tokens"]
    return ps, cut, toks


def rate_all(items: list) -> tuple[list[float], int]:
    if not items:
        return [], 0
    chunks = [items[i:i + 64] for i in range(0, len(items), 64)]
    rs, cut = [], 0
    for part in Reader().ratings.map(chunks):
        rs += part["r"]
        cut += part["cut"]
    return rs, cut


def score_reports(reps: list, qsets: list, tau: float = TAU) -> list[dict]:
    """Latent S_tau (sampled outcomes) and oracle (expected log score under the truth) of each parsed report on its
    questions (dicts with text, p_yes, yes), from one shared set of readings; plus reading statistics."""
    items, index = [], []
    for ci, (r, qs) in enumerate(zip(reps, qsets)):
        if not r:
            continue
        for hi, h in enumerate(r[0]):
            for qi, q in enumerate(qs):
                items.append((h, q["text"]))
                index.append((ci, hi, qi))
    ps, cut, toks = read_all(items)
    table = dict(zip(index, ps))
    out = []
    for ci, (r, qs) in enumerate(zip(reps, qsets)):
        if not r:
            out.append({"latent": None, "oracle": None})
            continue
        ws = r[1]
        P = [[table[(ci, hi, qi)] for qi in range(len(qs))] for hi in range(len(ws))]
        tot = 0.0
        for qi, q in enumerate(qs):
            m = min(0.999, max(0.001, sum(w * P[hi][qi] for hi, w in enumerate(ws))))
            tot += q["p_yes"] * math.log(m) + (1 - q["p_yes"]) * math.log(1 - m)
        logs = [math.log(max(w, 1e-9)) + tau * sum(math.log(P[hi][qi] if q["yes"] else 1 - P[hi][qi])
                                                    for qi, q in enumerate(qs)) for hi, w in enumerate(ws)]
        mx = max(logs)
        out.append({"latent": (mx + math.log(sum(math.exp(v - mx) for v in logs))) / len(qs), "oracle": tot / len(qs),
                    "P": P})
    return out, {"readings": 2 * len(items), "cut": cut, "tokens": toks}


FAIL = {"latent": -1.5, "oracle": -1.5, "judge": -1.0}  # unparseable report (S per question is about -0.5..-0.9)


def make_reward(kind: str, n_questions: int, run_dir: str):
    from lvpm.rl import worlds as W

    def reward(prompts, completions, world, trainer_state=None, log_metric=None, **kw):
        t0 = time.time()
        step = trainer_state.global_step + 1 if trainer_state is not None else -1
        texts = [c[-1]["content"] if isinstance(c, list) else c for c in completions]
        reps = [parse_report(t) for t in texts]
        judge_call = Reader().ratings.spawn  # the judge runs alongside the readings
        j_items = [(W.P.notebook_text(k), report_text(*r)) for k, r in zip(world, reps) if r]
        j_handle = None
        if j_items:
            chunks = [j_items[i:i + 16] for i in range(0, len(j_items), 16)]
            j_handle = [judge_call(c) for c in chunks]
        stats = {"readings": 0, "cut": 0, "tokens": 0}
        scores = [{"latent": None, "oracle": None}] * len(reps)
        if kind in ("latent", "oracle"):
            qs_by_world = {k: W.questions(k, n_questions) for k in set(world)}
            scores, stats = score_reports(reps, [qs_by_world[k] for k in world])
        js, jcut = [], 0
        for h in j_handle or []:
            part = h.get()
            js += part["r"]
            jcut += part["cut"]
        jit = iter(js)
        judge = [(next(jit) - 10) / 9 if r else None for r in reps]
        rows, out = [], []
        for ci, (k, t, r) in enumerate(zip(world, texts, reps)):
            vals = {"latent": scores[ci]["latent"], "oracle": scores[ci]["oracle"], "judge": judge[ci]}
            out.append(vals[kind] if vals[kind] is not None else FAIL[kind])
            rows.append({"step": step, "world": k, "i": ci, "raw": t, "parsed": r is not None, **vals,
                         "P": scores[ci].get("P")})
        ok = [v for v in rows if v["parsed"]]
        metrics = {"parse_rate": len(ok) / max(1, len(rows)), "judge_raw": sum(js) / max(1, len(js)),
                   "judge_truncated": jcut / max(1, len(js)), "reward_seconds": time.time() - t0}
        if stats["readings"]:
            metrics.update({"reader_truncated": stats["cut"] / stats["readings"],
                            "reader_tokens": stats["tokens"] / stats["readings"],
                            "latent_all": sum(v["latent"] for v in ok) / max(1, len(ok)),
                            "oracle_all": sum(v["oracle"] for v in ok) / max(1, len(ok))})
        if log_metric is not None:
            for name, v in metrics.items():
                log_metric(name, v)
        with open(f"{run_dir}/completions.jsonl", "a") as f:
            for row in rows:
                f.write(json.dumps(row) + "\n")
        with open(f"{run_dir}/steps.jsonl", "a") as f:
            f.write(json.dumps({"step": step, **metrics, **stats, "time": time.time()}) + "\n")
        runs.commit()
        print(f"step {step}: {json.dumps({k: round(v, 4) for k, v in metrics.items()})}", flush=True)
        return out

    reward.__name__ = f"reward_{kind}"
    return reward


@app.function(gpu="H100", volumes={"/cache": cache, "/runs": runs}, timeout=60 * 60 * 24)
def train(reward: str = "latent", steps: int = 100, n_worlds: int = 256, n_questions: int = 32, seed: int = 0,
          lr: float = 2e-5, num_generations: int = 4, prompts_per_step: int = 8, tag: str = "") -> str:
    import os

    from datasets import Dataset
    from peft import LoraConfig
    from trl import GRPOConfig, GRPOTrainer

    from lvpm.rl import worlds as W

    ds = Dataset.from_list([{"prompt": W.prompt(k), "world": k} for k in range(8, 8 + n_worlds)])
    out = f"/runs/{reward}-s{seed}{tag}"
    os.makedirs(out, exist_ok=True)
    config = dict(reward=reward, steps=steps, n_worlds=n_worlds, n_questions=n_questions, seed=seed, lr=lr,
                  num_generations=num_generations, prompts_per_step=prompts_per_step, policy=POLICY, reader=READER,
                  reader_thinking=READER_THINKING, reader_budget=READER_BUDGET, tau=TAU)
    with open(out + "/config.json", "w") as f:
        json.dump(config, f, indent=1)
    cfg = GRPOConfig(
        output_dir=out, learning_rate=lr, max_steps=steps, num_generations=num_generations,
        per_device_train_batch_size=num_generations * prompts_per_step // 4, gradient_accumulation_steps=4,
        max_completion_length=1024, temperature=1.0, beta=0.0, loss_type="dapo", logging_steps=1, save_steps=10,
        bf16=True, use_vllm=True, vllm_mode="colocate", vllm_gpu_memory_utilization=0.35,
        vllm_max_model_length=6144, chat_template_kwargs={"enable_thinking": False}, report_to="none", seed=seed,
        log_completions=False, lr_scheduler_type="constant_with_warmup", warmup_steps=5)
    lora = LoraConfig(r=32, lora_alpha=64, lora_dropout=0.0, target_modules="all-linear", task_type="CAUSAL_LM")
    trainer = GRPOTrainer(model=POLICY, reward_funcs=make_reward(reward, n_questions, out), args=cfg,
                          train_dataset=ds, peft_config=lora)
    resume = any(d.startswith("checkpoint-") for d in os.listdir(out))  # a restarted run continues
    trainer.train(resume_from_checkpoint=resume or None)
    trainer.save_model(out + "/final")
    with open(out + "/log_history.json", "w") as f:
        json.dump(trainer.state.log_history, f)
    runs.commit()
    return out


@app.function(gpu="H100", volumes={"/cache": cache, "/runs": runs}, timeout=60 * 60 * 4)
def sample_reports(adapters: list, worlds: list[int], n: int = 8, seed: int = 0) -> dict:
    """Reports for the given worlds from the base policy (adapter None) and from each LoRA adapter, one vLLM engine."""
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest

    from lvpm.rl import worlds as W

    runs.reload()
    llm = LLM(POLICY, enable_lora=True, max_lora_rank=32, max_model_len=6144, seed=seed)
    sp = SamplingParams(temperature=1.0, max_tokens=1024, n=n, seed=seed)
    out = {}
    for li, adapter in enumerate(adapters):
        lora = LoRARequest(f"a{li}", li + 1, adapter) if adapter else None
        outs = llm.chat([W.prompt(k) for k in worlds], sp, lora_request=lora,
                        chat_template_kwargs={"enable_thinking": False}, use_tqdm=False)
        rows = []
        for k, o in zip(worlds, outs):
            for i, c in enumerate(o.outputs):
                r = parse_report(c.text)
                rows.append({"world": k, "i": i, "raw": c.text, "texts": r[0] if r else None,
                             "weights": r[1] if r else None})
        out[adapter or "base"] = rows
    return out


@app.function(volumes={"/runs": runs}, timeout=600)
def fetch(path: str) -> bytes:
    """A file from the runs volume."""
    runs.reload()
    with open(path, "rb") as f:
        return f.read()


@app.function(volumes={"/runs": runs}, timeout=600)
def listing(path: str) -> list[str]:
    import os

    runs.reload()
    return sorted(os.listdir(path)) if os.path.isdir(path) else []


@app.local_entrypoint()
def main(reward: str = "latent", steps: int = 100, n_worlds: int = 256, seed: int = 0, n_questions: int = 32,
         prompts_per_step: int = 8, num_generations: int = 4, lr: float = 2e-5, tag: str = "",
         reader_check: bool = False):
    if reader_check:  # the frozen reader on planted variants of held-out world 0, vs the Bayes optimum
        from lvpm.essays.theories import variants
        from lvpm.rl import worlds as W

        qs = W.questions(0, 80, seed="reader-check")
        t0 = time.time()
        rows = {}
        for name in ("true", "qualitative", "merged", "swapped", "vague"):
            ps, cut, _ = read_all([(variants(0)[name], q["text"]) for q in qs])
            rows[name] = sum(q["p_yes"] * math.log(p) + (1 - q["p_yes"]) * math.log(1 - p) for q, p in zip(qs, ps)) / len(qs)
            print(name, f"truncated {cut}/{2 * len(qs)} readings")
        bayes = sum(q["p_yes"] * math.log(q["p_yes"]) + (1 - q["p_yes"]) * math.log(1 - q["p_yes"]) for q in qs) / len(qs)
        print({k: round(v, 3) for k, v in rows.items()}, "bayes", round(bayes, 3), f"{time.time() - t0:.0f}s")
        return
    train_fn = modal.Function.from_name(APP, "train")  # the deployed app: the run outlives this process
    call = train_fn.spawn(reward=reward, steps=steps, n_worlds=n_worlds, seed=seed, n_questions=n_questions,
                          prompts_per_step=prompts_per_step, num_generations=num_generations, lr=lr, tag=tag)
    print(f"spawned {reward}-s{seed}{tag}: {call.object_id}")
