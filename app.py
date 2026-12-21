"""Small web demo: enter a stone's grades and a quoted price, get a fair range back.

Run locally:  python app.py
"""
from pathlib import Path

import gradio as gr

from src.features import CLARITY, COLOR, CUT
from src.predict import MODEL, estimate, load

if not Path(MODEL).exists():  # first start on a fresh machine (e.g. Hugging Face Spaces)
    from src.train import main as train
    train()

MODELS = load()


def check(carat, cut, color, clarity, quoted):
    e = estimate(MODELS, carat, cut, color, clarity)
    text = (
        f"### Fair price: about ${e.mid:,}\n"
        f"Most similar stones (about 4 in 5) are listed between **${e.low:,}** and **${e.high:,}**."
    )
    if quoted:
        gap = (quoted - e.mid) / e.mid * 100
        text += f"\n\nA quote of ${quoted:,.0f} is {gap:+.0f}% against the estimate, {e.verdict(quoted)}."
    return text


demo = gr.Interface(
    fn=check,
    inputs=[
        gr.Slider(0.2, 3.0, value=1.0, step=0.01, label="Carat"),
        gr.Dropdown(CUT, value="Ideal", label="Cut"),
        gr.Dropdown(COLOR[::-1], value="G", label="Color (D is colourless)"),
        gr.Dropdown(CLARITY[::-1], value="VS1", label="Clarity (IF is flawless)"),
        gr.Number(value=None, label="Quoted price in USD (optional)"),
    ],
    outputs=gr.Markdown(),
    title="Diamond fair price check",
    description="Trained on 53,917 diamonds. Prices are US retail, so treat the result as a sanity check, not an appraisal.",
    flagging_mode="never",
)

if __name__ == "__main__":
    demo.launch()
