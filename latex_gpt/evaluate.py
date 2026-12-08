"""Reproduce validation selection and held-out measurements on CPU."""
import json
import random
import sys

import matplotlib
import torch

from lab import inspect_prefix, render
from model import BOS, EOS, ROOT, PAD, load, score, tensorize


def split(name):
    return (ROOT / "data" / f"{name}.txt").read_text().splitlines()


def bigram(model, formulas):
    counts = torch.ones((len(model.vocab), len(model.vocab)), dtype=torch.float64)
    counts[:, [BOS, PAD]] = 0
    for formula in formulas:
        ids = [BOS, *model.encode(formula), EOS]
        for prev, target in zip(ids, ids[1:]):
            counts[prev, target] += 1
    return counts / counts.sum(1, keepdim=True)


def trial(model, formulas, temperature):
    rows = []
    for i, original in enumerate(formulas):
        prefix = original[:len(original)//2]
        seed = 42 + i
        raw, eos = model.complete(prefix, temperature, seed, max_new=64)
        _, error = render(raw)
        rows.append(dict(original=original, prefix=prefix, seed=seed, raw=raw,
                         eos=eos, error=error, exact=raw == original))
    summary = dict(rendered=sum(r["error"] is None for r in rows),
                   eos=sum(r["eos"] for r in rows), exact=sum(r["exact"] for r in rows))
    return summary, rows


def top(model, probs):
    values, indices = probs.topk(5)
    return {model.vocab[i]: round(p.item(), 5) for i, p in zip(indices, values)}


def main():
    torch.set_num_threads(2)
    model = load()
    val = random.Random(2026).sample(split("validation"), 100)
    validation = {}
    for temperature in (0.0, 0.65):
        print(f"Evaluating 100 validation prefixes at temperature {temperature:g} …", file=sys.stderr)
        validation[temperature], _ = trial(model, val, temperature)
    # Prefer rendering, then termination, then sampling for variety on a tie.
    chosen = max(validation, key=lambda t: (validation[t]["rendered"], validation[t]["eos"], t))
    print(f"Selected temperature {chosen:g}. Evaluating the test split …", file=sys.stderr)
    test = split("test")
    sample = random.Random(2026).sample(test, 100)
    result, rows = trial(model, sample, chosen)
    result["originals_rendered"] = sum(render(f)[1] is None for f in sample)
    data = tensorize(model, test)
    loss, accuracy = score(model, data)
    probs = bigram(model, split("train"))
    target = data[:, 1:]
    valid = target != PAD
    baseline = -probs[data[:, :-1][valid], target[valid]].log().mean().item()
    pair = {}
    for prefix in (r"\frac{", "x^{"):
        next_probs, *_ = inspect_prefix(model, prefix, 0, 0)
        pair[prefix] = dict(gpt=top(model, next_probs), bigram=top(model, probs[model.lookup["{"]]))
    report = dict(validation=validation, temperature=chosen, test=result, targets=int(valid.sum()),
                  gpt_loss=loss, accuracy=accuracy, bigram_loss=baseline, comparison=pair,
                  renderer=f"Matplotlib MathText {matplotlib.__version__}")
    print(json.dumps(report, indent=2))
    (ROOT / "evaluation.json").write_text(json.dumps(dict(**report, samples=rows), indent=2) + "\n")


if __name__ == "__main__":
    main()
