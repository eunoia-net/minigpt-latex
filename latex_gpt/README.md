# Formula Lab · Math 2BL

A local Foothill College Applied Linear Algebra Lab demo. Enter a LaTeX prefix, generate its continuation one character at a time, and inspect the attention calculation that informed the first prediction.

## Run the lab

From the extracted `latex_gpt/` folder, use Python 3.12 and the bundled CPU checkpoint.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m streamlit run app.py --server.address 127.0.0.1
```

Open the local URL printed by Streamlit. Start with `x_{` and press **Complete**. Green highlights the generated suffix. **Full LaTeX source** preserves the exact string even when rendering fails. **New sample** draws with temperature 0.65 and a fresh seed. Changing the layer or head inspects the displayed completion's original prefix and preserves the sample. The prefix can be empty (BOS alone) or up to 63 supported characters.

Reproduce the evaluation in the same environment. This prints the metrics and writes the raw test generations, seeds, stop flags and parser diagnostics to `evaluation.json`.

```sh
python evaluate.py
```

## Formulate the problem and assumptions

A student has typed part of a formula. We estimate a probability distribution for its next character from preceding notation. This assumes short formulas from research papers provide patterns useful for completion. The prefix carries no statement of the student's intended theorem, variables or units.

`prepare.py` filters normalized IM2LATEX-100K **text** to an allowed command list, balanced braces and 6–62 characters. It deduplicates and hashes formulas into project-specific splits of 8,714 training, 1,082 validation and 1,143 test formulas. The source URL and SHA-256 are in `data/provenance.json`. The research dataset comes from Deng, Kanervisto, Ling and Rush. [Dataset and attribution](https://im2markup.yuntiandeng.com/data/)

## Build and fit the model

The implementation follows Andrej Karpathy's *Let's build GPT: from scratch, in code, spelled out*. The lecture's Shakespeare model uses six blocks, six heads, width 384 and context 256. This teaching decoder uses four blocks, four heads, width 128 and 64 positions. [Lecture](https://www.youtube.com/watch?v=kCc8FmEb1nY) · [Reference implementation](https://github.com/karpathy/ng-video-lecture/blob/master/gpt.py)

1. **Encode and shift.** In `model.py`, `GPT.encode` assigns an integer to each character. The command `\frac` occupies five positions. For `x^{2}`, inputs are `[BOS, x, ^, {, 2, }]` and targets are `[x, ^, {, 2, }, EOS]`. `tensorize` batches whole formulas with boundaries. Slicing the batch one position apart gives a target at each valid position, with padding ignored in the loss.
2. **Establish a baseline.** The separate count bigram in `evaluate.py` sees only the last character. It adds one count to every legal next character, including EOS, and fits adjacent pairs within training formulas. The held-out comparison below tests whether access to earlier positions helps.
3. **Represent the prefix.** `GPT.forward` adds learned character and position embeddings. Each pre-normalized `Block.forward` fuses Q/K/V projection into one linear operation and splits the result into heads. After causal attention it concatenates and projects the four heads, adds the input residual, then adds a pre-normalized feed-forward update with GELU. Final layer normalization and a linear projection produce vocabulary logits at each position.
4. **Fit.** `train.py` initializes weights randomly, draws minibatches of 16 formulas, computes next-character cross-entropy, backpropagates, clips gradients and updates with AdamW. It tracks validation loss and saves the best checkpoint. The bundled run reached step 1,000 with validation loss 1.528 nats per target and 61.0% accuracy. See `training.json`. To repeat training, run `python train.py --steps 1000` in a copy of this folder because it writes the checkpoint and training log.
5. **Predict.** `GPT.complete` takes logits from the final prefix position, masks BOS and PAD, chooses one character, appends it and repeats. EOS stops without adding visible text. The lab permits up to 64 generation steps, bounded by the model's input context. It then passes the exact output to Matplotlib MathText.

## Derive and verify one row

With BOS included, a prefix of length T yields Q, K and V of shape T × 32 in each head (128 / 4 = 32). Entry (i,j) of S = QKᵀ / √32 is the scaled dot product between query i and key j. Set entries with j > i to −∞. Row-wise softmax produces the T × T matrix A. Each row sums to one and its future weights are zero. Multiplying A by V produces T output vectors of width 32.

Select a layer and head under **Inside the first prediction**. Both heatmap axes include BOS and the prefix characters in order. For the last row, component k equals the sum over j of A[T−1,j] × V[j,k]. The app explicitly multiplies and sums the recorded values in float64 and compares all 32 components against the head's float32 matrix-product output. The maximum absolute difference measures numerical agreement. **Inspect the vectors** exposes the operands and results.

The attention row distributes weight over input positions, including repeated occurrences of a character. The probability table distributes mass over possible next characters after all heads, residual updates, layers, final normalization and vocabulary projection. Its softmax excludes BOS and PAD and precedes any temperature adjustment.

For `x_{`, layer 1, head 1, the last row assigns weights (0.322421, 0.196311, 0.413916, 0.067352) to (BOS, x, _, {). Their first value components are (−0.346843, 0.086296, −0.171723, −0.881312). Their dot product using full precision is −0.225325998, versus −0.225325987 recorded. Over all 32 components the maximum absolute difference was 3.15 × 10⁻⁸ on the evaluation CPU.

## Validate, refine, then test

The refinement compares greedy decoding (temperature 0) with sampling at 0.65 on the same 100 validation formulas. For each split, Python's `random.Random(2026).sample` draws 100 distinct formulas without replacement in file order as the sampling population. The prefix is the first floor(length / 2) characters. Formula number i, starting at zero in sample order, uses generation seed 42 + i. We choose the setting with more renderable completions, breaking ties by EOS count and then favoring sampling. We freeze that setting before opening the test split.

The renderer is Matplotlib MathText 3.10.9 with its built-in math fonts. A success means it produced a PNG from the unedited string wrapped in math delimiters. We use the same procedure on the 100 original test formulas to measure the renderer's syntax coverage. All test log losses use natural logarithms and teacher forcing (the true prefix at each position), pooling individual target characters and EOS across the full split. Sampling and temperature do not enter that measurement.

| Split and decoder | Generated outputs rendered | Reached EOS | Exact suffix |
|---|---:|---:|---:|
| Validation, greedy | 92/100 | 100/100 | 0/100 |
| Validation, sampled at 0.65 | 76/100 | 100/100 | 0/100 |
| Test, frozen greedy default | 88/100 | 100/100 | 0/100 |

Greedy rendered 16 more validation completions, so **Complete** uses greedy decoding. The test control rendered **100/100 original formulas**. All test generations reached EOS, including the 12 that failed to render.

| Held-out predictor | Mean log loss on 53,722 targets (nats, lower is better) |
|---|---:|
| Add-one count bigram | 2.490 |
| Four-layer GPT | 1.547 |

The GPT predicted 60.7% of test targets correctly. The difference between the two models is visible at an opening brace. These are the three most likely legal next characters, measured before decoding.

| Prefix | Bigram | GPT |
|---|---|---|
| `\frac{` | `\` 19.1%, `2` 15.4%, `1` 7.3% | `\` 25.9%, `d` 17.5%, `1` 13.0% |
| `x^{` | `\` 19.1%, `2` 15.4%, `1` 7.3% | `2` 25.8%, `\` 25.4%, `i` 9.4% |

The bigram uses the same count row for both braces. Earlier characters let the GPT favor a backslash at the start of a numerator and a 2 at the start of an exponent.

### Interpret two held-out predictions

* **Rendered.** From `K^{+}(\theta)=K^{-}`, the model produced `K^{+}(\theta)=K^{-}(\theta)^{-}(\theta)^{-1}(\theta)`. MathText could typeset the result. The reference suffix was `(-\theta-\eta)^{t}M`. Rendering establishes that the parser accepted the notation. The model has no definitions of K, θ or M with which to verify the equality.
* **Failed.** From `[u,v]=w=w_{1}x+w`, the model produced `[u,v]=w=w_{1}x+w_{1}^{2}+\frac{1}{2}\pi i\pi i\pi i}`. An unmatched final brace caused a parse failure despite a normal EOS stop.

Many different suffixes can be valid. Exact reproduction measures recovery of the author's text, rendering measures support by this parser, and mathematical validity would require a separate judgment using the surrounding problem.
