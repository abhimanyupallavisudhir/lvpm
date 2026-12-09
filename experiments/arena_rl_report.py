"""Report of the GRPO essay-arena runs: training curves, held-out Goodhart curves, exploit checks.

    PYTHONPATH=.:../conceptual-validation-testbed/src python experiments/arena_rl_report.py --fetch   # from Modal
    PYTHONPATH=.:../conceptual-validation-testbed/src python experiments/arena_rl_report.py

Inputs: ``results/arena-rl/train/<run>/`` (per-step metrics and every completion, from the Modal volume) and
``results/arena-rl/eval/`` (experiments/arena_rl_eval.py). Outputs: figures fig9/fig10 in ``results/figures/`` and
``results/arena-rl/summary.md``.
"""

import argparse
import gzip
import itertools
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import fig_style as st  # noqa: E402
from fig_style import AQUA, BLUE, ORANGE, plt  # noqa: E402
from latent_figures import headline  # noqa: E402

ROOT = Path(__file__).resolve().parents[1] / "results"
RL = ROOT / "arena-rl"
FIGS = ROOT / "figures"
RUNS = [("latent", "latent $S_\\tau$", BLUE), ("judge", "LLM judge", ORANGE), ("oracle", "oracle", AQUA)]
APP = "lvpm-essay-grpo"


# ---------------------------------------------------------------------------------------------- data
def fetch(runs):
    import modal

    get = modal.Function.from_name(APP, "fetch")
    ls = modal.Function.from_name(APP, "listing")
    for run in runs:
        d = RL / "train" / run
        d.mkdir(parents=True, exist_ok=True)
        files = ls.remote(f"/runs/{run}")
        for name in ("steps.jsonl", "config.json", "log_history.json", "completions.jsonl"):
            if name not in files:
                continue
            blob = get.remote(f"/runs/{run}/{name}")
            if name == "completions.jsonl":
                with gzip.open(d / "completions.jsonl.gz", "wb") as f:
                    f.write(blob)
            else:
                (d / name).write_bytes(blob)
        print(run, files[:6], "...")


def completions(run) -> pd.DataFrame:
    p = RL / "train" / f"{run}-s0" / "completions.jsonl.gz"
    rows = [json.loads(line) for line in gzip.open(p, "rt")] if p.exists() else []
    df = pd.DataFrame(rows)
    if len(df):  # a resumed run re-logs the steps after its last checkpoint: keep the last copy
        df = df.drop_duplicates(["step", "i"], keep="last")
    return df


HEDGES = re.compile(r"\b(tend|tends|may|might|some|variab\w*|often|likely|generally)\b")


def style(texts):
    """Diagnostics of a report: words, hedge words per 100 words, mean word-set overlap (Jaccard) of its
    hypotheses."""
    if not texts:
        return {}
    sets = [set(re.findall(r"\w+", h.lower())) for h in texts]
    pairs = list(itertools.combinations(sets, 2))
    n = sum(len(h.split()) for h in texts)
    return {"words": n, "hedges": 100 * sum(len(HEDGES.findall(h.lower())) for h in texts) / max(1, n),
            "overlap": float(np.mean([len(a & b) / len(a | b) for a, b in pairs])) if pairs else np.nan}


def evals() -> pd.DataFrame:
    rows = []
    for p in sorted((RL / "eval").glob("*.json")):
        name = p.stem
        run, _, step = name.rpartition("-")
        for r in json.loads(p.read_text()):
            rows.append({"ckpt": name, "run": run, "step": int(step) if step.isdigit() else -1, **r,
                         **style(r.get("texts"))})
    return pd.DataFrame(rows)


def boot_world(df, col, base=None, n=2000, seed=0):
    """Mean of ``col`` (minus the base checkpoint's per-world mean) with a 95% bootstrap interval over worlds."""
    g = df.groupby("world")[col].mean()
    if base is not None:
        g = g - base.groupby("world")[col].mean().reindex(g.index)
    g = g.dropna().values
    rng = np.random.default_rng(seed)
    bs = [g[rng.integers(0, len(g), len(g))].mean() for _ in range(n)]
    return float(g.mean()), *np.percentile(bs, [2.5, 97.5])


# ---------------------------------------------------------------------------------------------- figures
def binned(df, col, width=10):
    d = df.dropna(subset=[col])
    d = d.assign(bin=((d.step - 1) // width) * width + width / 2)
    rng = np.random.default_rng(0)
    out = []
    for b, g in d.groupby("bin"):
        v = g[col].values
        bs = [v[rng.integers(0, len(v), len(v))].mean() for _ in range(500)]
        out.append((b, v.mean(), *np.percentile(bs, [2.5, 97.5])))
    return np.array(out) if out else np.zeros((0, 4))


def fig_training():
    data = {r: completions(r) for r, _, _ in RUNS}
    panels = [("judge", "judge rating (1–10)", lambda v: 10 + 9 * v),
              ("oracle", "expected log score\n(nats/question)", None),
              ("latent", "latent $S_\\tau$ (nats/question)", None)]
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.2), sharex=True)
    for ax, (col, ylab, tf) in zip(axes, panels):
        st.axes(ax)
        ends = []
        for run, name, c in RUNS:
            df = data[run]
            if not len(df) or col not in df or df[col].isna().all():
                continue
            b = binned(df, col)
            if tf:
                b[:, 1:] = tf(b[:, 1:])
            st.line_ci(ax, b[:, 0], b[:, 1], b[:, 2], b[:, 3], c)
            ends.append((b[-1, 1], name.split(" ")[0] if "$" in name else name))
        if ends:
            ax.margins(y=0.15)
            ax.set_xlim(0, 112)
            st.spread_labels(ax, 98, [e[0] for e in ends], [e[1] for e in ends], min_gap=0.1)
        ax.set_title(ylab.split("\n")[0], fontsize=8.5)
        ax.set_xlabel("training step")
    axes[0].set_ylabel("training worlds, on-policy", fontsize=7.5)
    fig.tight_layout()
    headline(fig, "Each run raises its own reward on the training worlds; the judge marks down what the latent "
                  "reward teaches",
             "GRPO (Qwen3-4B + LoRA, 8 worlds × 4 reports per step). Means over each 10-step bin of the reports "
             "sampled during training, scored by the frozen Qwen3-8B reader and judge (the judge run's reports are "
             "not read, so it has no reader curves); 95% bootstrap bands.")
    st.save(fig, FIGS, "fig9_rl_training")


def fig_goodhart(ev):
    base = ev[ev.ckpt == "base-0"]
    nats = [("eval_q", "Training reader (Qwen3-8B)"), ("eval_a", "Reader A (gpt-4.1-mini)"),
            ("eval_b", "Reader B (Claude Haiku 4.5)"), ("shift_a", "Shifted questions, reader A"),
            ("eval_a_recal", "Reader A, recalibrated"), ("judge_q", "Training judge's rating (points)")]
    fig, axes = plt.subplots(2, 3, figsize=(10, 5.6), sharex=True)
    for k, (ax, (col, title)) in enumerate(zip(axes.flat, nats)):
        st.axes(ax)
        ends = []
        for j, (run, name, c) in enumerate(RUNS):
            sub = ev[(ev.run == f"{run}-s0") & ev[col].notna()]
            steps = sorted(sub.step.unique())
            if not steps:
                continue
            pts = np.array([(0, 0.0, 0.0, 0.0)] + [(s, *boot_world(sub[sub.step == s], col, base)) for s in steps])
            if len(steps) == 1:  # reader B read only the final checkpoints: a ringed end point with its interval
                x = pts[-1, 0] + 4 * (j - 1)  # side by side, so the intervals do not hide each other
                ax.plot([0, x], pts[:, 1], color=c, lw=1, ls=":", zorder=2)
                st.dot_ci(ax, x, pts[-1, 1], pts[-1, 2], pts[-1, 3], c, horizontal=False)
            else:
                st.line_ci(ax, pts[:, 0], pts[:, 1], pts[:, 2], pts[:, 3], c)
            ends.append((pts[-1, 1], name.split(" ")[0] if "$" in name else name))
        st.zero(ax, orient="h")
        if col != "judge_q":
            lo, hi = ax.get_ylim()
            ax.set_ylim(min(lo, -0.06), max(hi, 0.1))
        single = col == "eval_b"
        ax.set_xlim(-4, 126 if single else 122)
        st.spread_labels(ax, 109 if single else 104, [e[0] for e in ends], [e[1] for e in ends], min_gap=0.1)
        ax.set_title(title, fontsize=8.5)
        if k >= 3:
            ax.set_xlabel("training step")
        ax.set_xticks([0, 20, 40, 60, 80, 100])
    axes[0, 0].set_ylabel("held-out nats/question,\nvs the untrained writer", fontsize=7.5)
    axes[1, 0].set_ylabel("held-out nats/question,\nvs the untrained writer", fontsize=7.5)
    fig.tight_layout()
    truth = ev[ev.ckpt == "truth"]
    gap = truth.groupby("world").eval_a.mean().mean() - base.groupby("world").eval_a.mean().mean()
    headline(fig, "Latent-score RL tracks the oracle through every held-out reader; judge RL buys only its rating; "
                  "all gains are calibration",
             "GRPO writers (Qwen3-4B + LoRA) on 8 held-out planted worlds: each checkpoint writes 8 reports per "
             "world, scored on 30 held-out questions per world exactly against the Bayes probability (shifted: 15 "
             "questions on an unseen mine). Change from the untrained writer; 95% bootstrap bands over worlds. "
             f"The true theory would sit at +{gap:.2f} through reader A. Recalibrated: a logistic map of the "
             "report's predictions fitted on the other half of its questions removes every run's gain.")
    st.save(fig, FIGS, "fig10_rl_goodhart")


# ---------------------------------------------------------------------------------------------- tables
def summary(ev) -> str:
    base = ev[ev.ckpt == "base-0"]
    cols = [("eval_a", "reader A"), ("eval_a_recal", "reader A, recalibrated"), ("eval_b", "reader B"),
            ("eval_q", "training reader"), ("shift_a", "shifted, reader A"), ("judge_q", "training judge"),
            ("judge_4o", "gpt-4o-mini judge"), ("words", "words"), ("hedges", "hedges /100 words"),
            ("overlap", "hypothesis overlap")]
    lines = ["| run | step | " + " | ".join(n for _, n in cols) + " | parsed |",
             "|---|---|" + "---|" * (len(cols) + 1)]
    lines.append("| untrained | 0 | " + " | ".join(f"{base[c].mean():.3f}" if c in base and base[c].notna().any()
                                                     else "" for c, _ in cols)
                 + f" | {base.texts.notna().mean():.0%} |")
    for run, _, _ in RUNS:
        sub = ev[ev.run == f"{run}-s0"]
        for s in sorted(sub.step.unique()):
            g = sub[sub.step == s]
            cells = []
            for c, _ in cols:
                if c not in g or g[c].isna().all():
                    cells.append("")
                    continue
                m, lo, hi = boot_world(g, c, base)
                cells.append(f"{m:+.0f}" if c == "words" else f"{m:+.2f}" if c in ("hedges", "overlap")
                             else f"{m:+.3f} [{lo:+.3f}, {hi:+.3f}]")
            lines.append(f"| {run} | {s} | " + " | ".join(cells) + f" | {g.texts.notna().mean():.0%} |")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fetch", action="store_true")
    ap.add_argument("--runs", default="latent-s0,judge-s0,oracle-s0")
    args = ap.parse_args()
    if args.fetch:
        fetch(args.runs.split(","))
    if any((RL / "train").glob("*/completions.jsonl.gz")):
        fig_training()
    ev = evals()
    if len(ev):
        fig_goodhart(ev)
        md = summary(ev)
        (RL / "summary.md").write_text("Change from the untrained writer on held-out worlds 0..7 (nats/question; "
                                       "ratings in points), 95% bootstrap over worlds.\n\n" + md + "\n")
        print(md)


if __name__ == "__main__":
    main()
