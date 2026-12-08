"""Shared CPU inference and offline MathText rendering."""
from io import BytesIO

from matplotlib.font_manager import FontProperties
from matplotlib.mathtext import math_to_image
import torch

from model import BOS, CONTEXT, PAD


def render(source):
    if not source.strip():
        return None, "The formula is empty."
    image = BytesIO()
    try:
        math_to_image(f"${source}$", image, prop=FontProperties(size=21),
                      dpi=150, format="png")
    except (ValueError, RuntimeError, SyntaxError, OverflowError) as exc:
        return None, str(exc).strip()
    return image.getvalue(), None


@torch.inference_mode()
def inspect_prefix(model, prefix, layer, head):
    ids = [BOS, *model.encode(prefix)]
    if len(ids) > CONTEXT:
        raise ValueError("Use at most 63 prefix characters.")
    logits, trace = model(torch.tensor([ids]), layer, head)
    scores = logits[0, -1].clone()
    scores[[BOS, PAD]] = -torch.inf
    probs = scores.softmax(-1)
    row = trace["weights"][-1]
    independent = (row.double()[:, None] * trace["V"].double()).sum(dim=0)
    error = (independent - trace["output"][-1]).abs().max().item()
    return probs, trace, independent, error
