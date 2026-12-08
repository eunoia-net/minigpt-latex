import html
import json
import secrets

import pandas as pd
import streamlit as st
import torch
from matplotlib.figure import Figure

from lab import inspect_prefix, render
from model import ROOT, load

st.set_page_config(page_title="Formula Lab", layout="wide")


@st.cache_resource
def checkpoint():
    torch.set_num_threads(2)
    return load()


def select_example(value):
    st.session_state.prefix = value


def label(ch):
    return "␣" if ch == " " else ch


def run(prefix, temperature, seed):
    raw, eos = model.complete(prefix, temperature, seed, max_new=64)
    png, error = render(raw)
    st.session_state.result = (prefix, raw, temperature, seed, eos, png, error)


model = checkpoint()
default = json.loads((ROOT / "evaluation.json").read_text())["temperature"]
st.caption("FOOTHILL COLLEGE / MATH 2BL")
st.title("Formula Lab")
st.write("Continue a LaTeX expression, then trace the matrix calculation behind its first prediction.")
entry, output = st.columns([1, 1.2], gap="large")
with entry:
    st.subheader("LaTeX prefix")
    st.session_state.setdefault("prefix", "x_{")
    prefix = st.text_input("LaTeX prefix", key="prefix", label_visibility="collapsed")
    examples = st.columns(3)
    for col, example in zip(examples, [r"\frac{", "x_{", r"\sum_{"]):
        col.button(example, on_click=select_example, args=(example,), width="stretch")
    complete, sample = st.columns(2)
    repeat = complete.button("Complete", type="primary", width="stretch")
    fresh = sample.button("New sample", width="stretch")
    if repeat or fresh or "result" not in st.session_state:
        try:
            run(prefix, 0.65 if fresh else default, secrets.randbits(31) if fresh else 42)
        except ValueError as exc:
            st.error(str(exc))
            st.stop()

p, raw, temp, seed, eos, png, error = st.session_state.result
with output:
    st.subheader("Completion")
    if png:
        st.image(png)
    else:
        st.warning("MathText could not render this completion.")
        st.code(error, language=None)
    st.markdown(f'<pre style="white-space:pre-wrap"><span>{html.escape(p)}</span>'
                f'<strong style="background:#c5f0db;color:#103d31">{html.escape(raw[len(p):])}</strong></pre>',
                unsafe_allow_html=True)
    st.caption("Generated suffix highlighted in green · " + ("End marker" if eos else "Context limit"))
    with st.expander("Full LaTeX source and decoding settings"):
        st.code(raw, language="latex")
        st.text(f"Temperature {temp:g} · Seed {seed}")

st.divider()
st.header("Inside the first prediction")
st.write("Inspect the model just after the displayed prefix, before it appends a character.")
controls = st.columns([1, 1, 3])
layer = controls[0].selectbox("Layer", range(1, 5))
head = controls[1].selectbox("Head", range(1, 5))
probs, trace, row_sum, error = inspect_prefix(model, p, layer - 1, head - 1)
labels = ["BOS", *map(label, p)]
matrix, distribution = st.columns([1.45, 1], gap="large")
with matrix:
    st.subheader("Attention over prefix positions")
    n = len(labels)
    size = max(3, n * .25)
    fig = Figure(figsize=(size + 1, size), layout="constrained")
    ax = fig.subplots()
    ax.imshow(trace["weights"], cmap="BuGn", vmin=0, vmax=1)
    ax.set(xticks=range(n), yticks=range(n), xticklabels=labels, yticklabels=labels,
           xlabel="Key position", ylabel="Query position")
    ax.tick_params(labelsize=8)
    st.pyplot(fig)
    st.caption("Darker cells carry more weight. Future positions have weight zero. ␣ marks a space.")
    with st.expander("Last-row weights", expanded=True):
        st.dataframe(pd.DataFrame({"Position":range(n), "Character":labels,
                                   "Weight":trace["weights"][-1].tolist()}), hide_index=True)
with distribution:
    st.subheader("Most likely next characters")
    values, indices = probs.topk(5)
    st.table(pd.DataFrame({"Character":[label(model.vocab[i]) for i in indices],
                           "Probability":[f"{v:.2%}" for v in values]}).set_index("Character"))
    first = label(raw[len(p)]) if len(raw) > len(p) else "<EOS>"
    st.text(f"First generated token  {first}")
    st.caption("Model probabilities over legal next characters before decoding temperature is applied.")
    st.subheader("Verify the final row")
    st.latex(r"A=\mathrm{softmax}_{\rm row}\!\left(\mathrm{mask}\left(QK^\top/\sqrt{32}\right)\right),\quad H=AV")
    st.write(f"Each of the {n} positions has a 32-component query, key and value. "
             "Multiply each value vector by its last-row weight and sum the vectors.")
    st.metric("Maximum absolute difference", f"{error:.2e}")
    st.caption("Across 32 components, comparing the independent sum with the recorded head output.")
    with st.expander("Inspect the vectors"):
        st.dataframe(pd.DataFrame(trace["V"].numpy(), index=[f"{i} {c}" for i,c in enumerate(labels)]))
        st.dataframe(pd.DataFrame({"Component": range(32), "Weighted sum":row_sum.tolist(),
                                   "Recorded":trace["output"][-1].tolist()}), hide_index=True)
    st.write("The block joins all four heads, projects their outputs and adds the residual. "
             "Its feed-forward network and the remaining blocks refine each position. "
             "Final normalization and the vocabulary projection supply logits for the character softmax.")
