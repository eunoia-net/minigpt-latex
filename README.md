# Formula Lab

A character-level GPT for Foothill College’s Math 2BL Applied Linear Algebra Lab. Start with a LaTeX prefix, generate a continuation, and inspect the attention weights behind the first prediction. The website runs the trained model in your browser and works offline.

## Try it

Download [Formula Lab.html](Formula%20Lab.html) using GitHub’s **Download raw file** button, then open the downloaded file in your browser. Enter `x_{` and select **Complete**. Under **Prediction inspector**, select a layer and head to see how the model combines earlier positions.

## Explore the project

- [Read the paper](Formula%20Lab%20Paper.pdf) or [edit the Word version](Formula%20Lab%20Paper.docx).
- [Browse the website source](website/) for browser inference, rendering, and the attention inspector.
- [Run the Python demo and evaluation](latex_gpt/README.md) for setup commands, dataset attribution, model architecture, and reproducible results.

The trained GPT achieved a held-out next-character log loss of 1.547 nats, compared with 2.490 for the count bigram. Of 100 generated test completions, 88 rendered in MathText and all reached the end marker. The browser demo uses KaTeX.
