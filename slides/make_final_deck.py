"""Final deck (PS 101, due Dec 6 2026, <= 20 slides), in the style of Rayhan's
lightning talk (make_lightning_deck.js): white background, Times New Roman,
black and grey only, question-style titles, one or two ideas per slide.

Figures come from slides/make_final_figs.py (run it first).
Usage (from the repo root):
  uv run --no-project --python 3.12 --with python-pptx --with pillow \
      python slides/make_final_deck.py
Writes slides/final_deck.pptx
"""
import re
from pathlib import Path

from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Emu, Inches, Pt

HERE = Path(__file__).resolve().parent
FIG = HERE / "final_figs"
FONT = "Times New Roman"
BLACK, GREY, LIGHT = RGBColor(0, 0, 0), RGBColor(0x59, 0x59, 0x59), RGBColor(0x9F, 0x9F, 0x9F)
NO_STYLE_GRID = "{5940675A-B579-460E-94D1-54222C63F5DA}"  # plain table, thin black grid

prs = Presentation()
prs.slide_width, prs.slide_height = Inches(10), Inches(5.625)
BLANK = prs.slide_layouts[6]
N = [0]


def style_run(run, size, color=BLACK, bold=False, italic=False):
    f = run.font
    f.name, f.size, f.bold, f.italic = FONT, Pt(size), bold, italic
    f.color.rgb = color


def add_runs(p, line, size, color=BLACK, bold=False, italic=False):
    """Add `line` to paragraph p; **...** spans are bold, __...__ spans italic."""
    b, it = bold, italic
    for part in re.split(r"(\*\*|__)", line):
        if part == "**":
            b = not b
        elif part == "__":
            it = not it
        elif part:
            r = p.add_run()
            r.text = part
            style_run(r, size, color, b, it)


def text(s, txt, x, y, w, h, size=15.5, color=BLACK, bold=False, italic=False,
         align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP):
    """A text box; txt may be a list of lines (each its own paragraph)."""
    tb = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    tf.vertical_anchor = anchor
    for i, line in enumerate(txt if isinstance(txt, list) else [txt]):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        add_runs(p, line, size, color, bold, italic)
    return tb


def bullets(s, items, x=0.55, y=1.05, w=8.9, h=4.1, size=15.5, space_after=10):
    tb = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    for i, item in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_after = Pt(space_after)
        pPr = p._p.get_or_add_pPr()
        pPr.set("marL", str(Emu(Inches(0.25))))
        pPr.set("indent", str(-Emu(Inches(0.25))))
        bu = pPr.makeelement(qn("a:buChar"), {"char": "●"})
        pPr.append(bu)
        add_runs(p, item, size)
    return tb


def picture(s, path, x, y, w=None, h=None):
    """Place an image inside the box (x, y, w, h), keeping its aspect ratio,
    centred horizontally in the box."""
    iw, ih = Image.open(path).size
    if w and h:
        scale = min(w / iw, h / ih)
    elif w:
        scale = w / iw
    else:
        scale = h / ih
    pw, ph = iw * scale, ih * scale
    left = x + ((w - pw) / 2 if w else 0)
    return s.shapes.add_picture(str(path), Inches(left), Inches(y), Inches(pw), Inches(ph))


def table(s, rows, x, y, w, col_w, size=12.5, row_h=0.3, bold_rows=(0,)):
    shape = s.shapes.add_table(len(rows), len(rows[0]), Inches(x), Inches(y), Inches(w),
                               Inches(row_h * len(rows)))
    tbl = shape.table
    shape._element.graphic.graphicData.tbl.tblPr.find(qn("a:tableStyleId")).text = NO_STYLE_GRID
    for j, cw in enumerate(col_w):
        tbl.columns[j].width = Inches(cw)
    for i, row in enumerate(rows):
        tbl.rows[i].height = Inches(row_h)
        for j, val in enumerate(row):
            c = tbl.cell(i, j)
            c.margin_left = c.margin_right = Inches(0.06)
            c.margin_top = c.margin_bottom = Inches(0.03)
            c.vertical_anchor = MSO_ANCHOR.MIDDLE
            c.text_frame.paragraphs[0].text = ""
            r = c.text_frame.paragraphs[0].add_run()
            r.text = str(val)
            style_run(r, size, bold=i in bold_rows)
    return tbl


def box(s, x, y, w, h, lines, size=13.5):
    shp = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    shp.fill.background()
    shp.line.color.rgb = BLACK
    shp.line.width = Pt(1)
    shp.shadow.inherit = False
    tf = shp.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = Inches(0.08)
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    for i, line in enumerate(lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = PP_ALIGN.CENTER
        add_runs(p, line, size, bold=(i == 0))
    return shp


def arrow(s, x1, y1, x2, y2):
    c = s.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(x1), Inches(y1), Inches(x2), Inches(y2))
    c.line.color.rgb = BLACK
    c.line.width = Pt(1.25)
    ln = c.line._get_or_add_ln()
    ln.append(ln.makeelement(qn("a:tailEnd"), {"type": "triangle", "w": "med", "len": "med"}))
    return c


def slide(title):
    s = prs.slides.add_slide(BLANK)
    N[0] += 1
    if title:
        text(s, title, 0.45, 0.24, 9.1, 0.6, size=23)
    text(s, str(N[0]), 9.3, 5.2, 0.4, 0.3, size=10, color=LIGHT, align=PP_ALIGN.RIGHT)
    return s


def caption(s, txt, y=5.05):
    text(s, txt, 0.55, y, 8.7, 0.4, size=11, color=GREY)


# ---------------------------------------------------------------- 1 title
s = slide(None)
text(s, "Post-Training Vision Language Models for Signature Verification", 0.55, 1.55, 8.9, 1.3, size=32)
text(s, "Sanzhar Bissenali, Rayhan Zirvi", 0.55, 3.05, 8.9, 0.4, size=18)
text(s, "PS 101: The 2026 Midterm Elections · Final Presentation · December 2026", 0.55, 3.5, 8.9, 0.4,
     size=14, color=GREY)

# ---------------------------------------------------------------- 2 problem
s = slide("What's the problem? – **Inefficiency** of Signature Confirmation")
table(s, [["County", "System", "Machine auto-accepted", "Sent to humans"],
          ["Clark County, NV (2020)", "Runbeck Agilis", "about 30%", "about 70%"],
          ["Clark County, NV (typical)", "Agilis", "20–25%", "75–80%"],
          ["Denver, CO (2020)", "Parascript", "about 20%", "about 80%"],
          ["Douglas, CO (2020)", "Parascript", "about 40%", "about 60%"],
          ["Larimer, CO (2020)", "Parascript", "about 50%", "about 50%"]],
      x=0.55, y=1.2, w=8.9, col_w=[2.9, 2.0, 2.2, 1.8], size=15, row_h=0.42)
caption(s, "Auto-accept rates for mail ballot signatures (2020 and typical years). Sources: Reuters survey of "
           "county election officials (Oct. 2020); PolitiFact (2020).", y=4.0)

# ---------------------------------------------------------------- 3 question
s = slide("What's our research question?")
text(s, "Can we post-train open-weight vision language models to verify signatures with **high accuracy, "
        "outperforming frontier** closed-source models?", 0.55, 1.6, 8.9, 1.6, size=21)

# ---------------------------------------------------------------- 4 why
s = slide("Why does it matter?")
bullets(s, [
    "**Time**: half or more of mail ballot signatures (50–80%) are checked by hand, one by one, which slows the count.",
    "**Money**: counties hire temporary staff for every election to compare signatures.",
    "**People where they matter**: the goal is a model that clears the easy cases, so reviewers spend their time on the hard ones.",
    "**Open weights**: the model runs on county hardware, so ballot signatures never leave the office, and anyone "
    "can audit it.",
], y=1.15, size=17, space_after=16)

# ---------------------------------------------------------------- 5 idea
s = slide("What's our idea?")
picture(s, FIG / "logo_qwen_bw.png", 1.2, 0.95, h=0.85)
text(s, "Qwen3.5 (2B, 4B, 9B)", 2.15, 1.2, 2.6, 0.4, size=15)
picture(s, FIG / "logo_tml_bw.png", 4.58, 0.65, w=1.45)
text(s, "Inkling 2 Mini", 6.15, 1.2, 2.4, 0.4, size=15)
box(s, 0.55, 2.25, 2.7, 1.45, ["Dataset A: CEDAR", "55 writers, genuine + forged", "__supervised fine-tuning__"])
box(s, 3.65, 2.25, 2.7, 1.45, ["Dataset B: SigComp 2011", "30 of its 54 Dutch writers", "__reinforcement learning (GRPO)__"])
box(s, 6.75, 2.25, 2.7, 1.45, ["Held-out test sets", "writers never seen in training", "+ our classmates' signatures"])
arrow(s, 3.25, 2.975, 3.65, 2.975)
arrow(s, 6.35, 2.975, 6.75, 2.975)
bullets(s, ["The model sees a reference signature and a questioned one, and says how likely they are written "
            "by the same person."], y=4.15, size=15)

# ---------------------------------------------------------------- 6 frontier
s = slide("How good are frontier models out of the box?")
picture(s, FIG / "frontier_zeroshot_auc.png", 0.4, 0.95, w=5.9, h=3.9)
text(s, ["Claude Haiku 5.5: 0.81", "GPT-6 Luna: 0.79", "", "Open-weight models, zero-shot: 0.55–0.72"],
     6.5, 1.25, 3.1, 1.6, size=16)
text(s, "AUC = the chance that a genuine pair gets a higher score than a forged one (0.5 = coin flip, "
        "1 = perfect).", 6.5, 3.1, 3.0, 1.2, size=12.5, color=GREY)

# ---------------------------------------------------------------- 7 SFT
s = slide("Supervised fine-tuning: learn from labelled pairs")
text(s, "reference", 0.55, 0.95, 2.2, 0.3, size=12, color=GREY)
text(s, "questioned", 2.85, 0.95, 2.2, 0.3, size=12, color=GREY)
picture(s, FIG / "pair_genuine.png", 0.55, 1.2, w=4.6, h=1.1)
text(s, "→  genuine", 5.3, 1.5, 1.4, 0.4, size=16)
picture(s, FIG / "pair_forged.png", 0.55, 2.45, w=4.6, h=1.1)
text(s, "→  forged", 5.3, 2.75, 1.4, 0.4, size=16)
table(s, [["Split", "Writers", "Used for"],
          ["Train", "30", "learning"],
          ["Validation", "10", "choosing settings"],
          ["Test", "15", "the final score, once"]],
      x=6.85, y=1.2, w=2.65, col_w=[0.95, 0.7, 1.0], size=11.5, row_h=0.34)
bullets(s, ["LoRA: we train small add-on weights (about 1% of the model or less), 600 steps × 8 pairs.",
            "No writer appears in two splits: every test signature is from a new person, like every new voter."],
        y=3.85, size=14, space_after=6)

# ---------------------------------------------------------------- 8 shortcut
s = slide("A trap in the data: the background gives the answer away")
picture(s, FIG / "shortcut_raw_vs_clean.png", 0.55, 0.95, w=5.6, h=3.6)
bullets(s, ["In CEDAR, genuine scans have grey paper and forgeries white paper. Brightness alone separates "
            "them perfectly (AUC 1.000).",
            "Fix: every image, for every model, is turned black-and-white and cropped to the ink."],
        x=6.4, y=1.1, w=3.2, h=3.6, size=14, space_after=12)

# ---------------------------------------------------------------- 9 sweep + bigger models
s = slide("Choosing the hyperparameters, then scaling up")
text(s, "Qwen3.5-2B: 6 settings", 0.45, 0.9, 4.5, 0.3, size=13, color=GREY, align=PP_ALIGN.CENTER)
picture(s, FIG / "sweep_2b_val_auc.png", 0.45, 1.2, w=4.5, h=2.7)
text(s, "Best setting on 2B, 4B and 9B", 5.05, 0.9, 4.5, 0.3, size=13, color=GREY, align=PP_ALIGN.CENTER)
picture(s, FIG / "models_val_auc_only.png", 5.05, 1.2, w=4.5, h=2.7)
bullets(s, ["LoRA rank {8, 32} × learning rate {5e-5, 1e-4, 2e-4}: **rank 32, lr 1e-4** is best on validation "
            "(AUC 0.96), chosen without touching the test set.",
            "The same recipe on bigger models: **0.96–0.98** validation AUC by step 600."],
        y=4.1, size=13.5, space_after=6)

# ---------------------------------------------------------------- 11 results
s = slide("On CEDAR, fine-tuned open models beat the frontier models")
picture(s, FIG / "cedar_test_auc.png", 0.4, 0.95, w=6.0, h=3.9)
bullets(s, ["Qwen3.5-9B + LoRA: 0.972 vs Claude Haiku 5.5: 0.806.",
            "**Every fine-tuned model beats both API models** (paired 95% intervals exclude zero).",
            "**Bigger is better**: 9B beats 2B."],
        x=6.6, y=1.1, w=3.0, h=3.8, size=14, space_after=12)

# ---------------------------------------------------------------- 12 provenance
s = slide("Another question: where does the model come from?")
bullets(s, ["**Qwen** is developed by Alibaba in **China**. For election offices, where a model comes from is part "
            "of the trust and procurement question.",
            "So we post-trained a **US open-weight** model the same way: __Inkling 2 Mini (Thinking Machines).__"],
        y=1.2, w=6.3, size=17, space_after=18)
picture(s, FIG / "logo_tml_bw.png", 7.09, 0.79, w=2.44)

# ---------------------------------------------------------------- 13 inkling
s = slide("Inkling 2 Mini + LoRA: as good on CEDAR, best on new data")
picture(s, FIG / "cedar_test_auc_inkling.png", 0.3, 0.95, w=4.6, h=2.7)
picture(s, FIG / "sigcomp_auc.png", 5.0, 0.95, w=4.7, h=2.7)
bullets(s, ["CEDAR test: 0.979, tied with Qwen3.5-9B (0.972).",
            "SigComp 2011 (Dutch writers; no model on these charts was trained on it): 0.905, best of all; "
            "Qwen3.5-9B 0.871, GPT-6 Luna 0.763."],
        y=3.75, size=14, space_after=6)
caption(s, "Caveat: on SigComp, simple image statistics (mostly stroke width) alone reach AUC 0.71–0.82.", y=4.95)

# ---------------------------------------------------------------- 14 GRPO method
s = slide("Reinforcement learning (GRPO): a verdict and a reason")
bullets(s, ["The model writes two or three sentences comparing the signatures, then “Answer: genuine/forged”.",
            "For each pair we sample 8 answers; correct verdicts are reinforced, wrong ones discouraged.",
            "Trained on 30 SigComp writers (dataset B), starting from the CEDAR model; Qwen 2B and 9B only."],
        y=0.95, size=13.5, space_after=5)
picture(s, FIG / "grpo_curves.png", 0.45, 2.3, w=9.1, h=2.55)
caption(s, "Reward (left) and validation AUC (right) stay roughly flat: GRPO mainly teaches the model to explain, "
           "not to rank better. Shaded: 95% interval.", y=4.95)

# ---------------------------------------------------------------- 15 GRPO numbers
s = slide("GRPO keeps AUC on held-out writers")
table(s, [["AUC", "Before GRPO", "After GRPO", "Difference [95% CI]"],
          ["SigComp test, Qwen3.5-2B", "0.863", "0.893", "+0.029 [+0.009, +0.049]"],
          ["   same writers, plain fine-tuning (control)", "0.863", "0.900", "+0.036 [+0.001, +0.067]"],
          ["SigComp test, Qwen3.5-9B", "0.888", "0.878", "−0.010 [−0.028, +0.009]"],
          ["CEDAR test, Qwen3.5-2B", "0.914", "0.916", "+0.002 [−0.012, +0.018]"],
          ["CEDAR test, Qwen3.5-9B", "0.972", "0.965", "−0.007 [−0.019, +0.004]"]],
      x=0.55, y=1.05, w=8.9, col_w=[3.6, 1.4, 1.4, 2.5], size=13.5, row_h=0.38)
bullets(s, ["The 2B gain comes from seeing Dutch writers, not from RL: plain fine-tuning on the same writers "
            "does as well (GRPO − control: −0.007 [−0.027, +0.018]).",
            "**Why GRPO:** asked to explain, plain fine-tuning on the same writers skips the comparison in "
            "**half** its answers (SigComp 50%, CEDAR 49%) and just writes “Answer: forged”; "
            "**GRPO writes one every time**, with the same AUC."],
        y=3.55, size=13.5, space_after=8)

# ---------------------------------------------------------------- 16 GRPO examples
s = slide("What the explanations look like (Qwen3.5-9B + GRPO, CEDAR test)")
picture(s, FIG / "grpo_ex_forged.png", 0.45, 1.0, w=3.7, h=1.15)
text(s, "“The two signatures differ significantly in letter forms and overall structure. The first signature "
        "reads ‘Shalaks’ with a flowing, connected script, while the second appears to be ‘Shalakas’ with an "
        "extra ‘a’ and altered spacing. The slant, stroke pressure, and pen rhythm are inconsistent between "
        "the two …”  Answer: forged  (true: forged)", 4.35, 0.95, 5.25, 2.0, size=13, italic=True)
picture(s, FIG / "grpo_ex_genuine.png", 0.45, 3.05, w=3.7, h=1.15)
text(s, "“The two signatures are identical in shape, slant, and stroke flow — both display the same looping "
        "‘W’-like initial, consistent vertical stroke, and matching terminal flourish. No differences in "
        "pressure, rhythm, or letter formation are visible …”  Answer: genuine  (true: genuine)",
     4.35, 3.0, 5.25, 2.0, size=13, italic=True)

# ---------------------------------------------------------------- 17 class
s = slide("The final test: our classmates' signatures")
picture(s, FIG / "class_auc.png", 0.35, 0.95, w=6.2, h=3.95)
bullets(s, ["26 classmates signed twice, and two other students imitated each signature: 156 pairs.",
            "Inkling 2 Mini + LoRA: 0.898, clearly ahead of GPT-6 Luna (0.735) and Claude Haiku 5.5 (0.661), "
            "and still first after removing a pen shortcut (0.850).",
            "Fine-tuned Qwen models beat Haiku; against Luna only Qwen-9B + GRPO is slightly ahead."],
        x=6.75, y=1.0, w=2.9, h=4.0, size=13, space_after=10)

# ---------------------------------------------------------------- 18 triage
s = slide("Can we cut the human workload?")
picture(s, FIG / "triage_steps.png", 0.3, 1.0, w=6.3, h=3.6)
bullets(s, ["**Rule:** the model auto-accepts a signature above a cutoff; everything else goes to a person.",
            "**Reading the chart:** to the right, fewer forgeries slip through, so people must check more "
            "signatures.",
            "**Dots (Inkling + LoRA):** letting through 1% of forgeries, people check **27%** of CEDAR "
            "and **54%** of classmates' signatures; counties today: **50–80%**."],
        x=6.75, y=1.0, w=2.9, h=3.9, size=12.5, space_after=8)

# ---------------------------------------------------------------- 19 summary
s = slide("Summary")
bullets(s, ["Yes, post-training works: every fine-tuned open-weight model beats Claude Haiku 5.5 and GPT-6 Luna "
            "on CEDAR, and the best one also beats both on our classmates' signatures.",
            "A US open-weight model, Inkling 2 Mini, is the best model we trained: CEDAR 0.979 (tied with "
            "Qwen3.5-9B), Dutch 0.905, classmates 0.898.",
            "Reinforcement learning adds a written reason to every verdict (Qwen 2B and 9B) with no measurable "
            "change in AUC; plain fine-tuning on the same data, asked to explain, skips the reason half the time.",
            "Inkling 2 Mini + LoRA could **cut the human workload**: letting through 1% of forgeries on CEDAR, "
            "people would check about **a third** of signatures (27–34%), versus 50–80% in counties today."],
        y=1.05, size=16, space_after=12)

# ---------------------------------------------------------------- 19b limitations
s = slide("Limitations")
bullets(s, ["**Not a replacement for reviewers:** with the approval threshold set to 99% confidence, the model "
            "still accepts **3–4%** of forgeries (CEDAR 2.8%, classmates 3.8%) and sends **22–37%** of genuine "
            "signatures to a person. The corresponding **accuracies** are **87.5%** (CEDAR) and **85.3%** (classmates).",
            "Explanations are not always true: some call a cursive forgery “printed block letters”.",
            "Shortcuts: in our class data genuine pairs share a pen (stroke width alone: AUC 0.83); on SigComp "
            "image statistics alone reach 0.71–0.82.",
            "Small samples: 15 test writers in CEDAR, 26 classmates."],
        y=1.05, size=14.5, space_after=10)

# ---------------------------------------------------------------- 20 thanks
s = slide("Acknowledgements")
bullets(s, ["Professor Michael Alvarez, for the course and for access to the NVIDIA DGX Spark.",
            "Our classmates, who contributed their signatures.",
            "Datasets: CEDAR (University at Buffalo); ICDAR SigComp 2011 (Liwicki et al.).",
            "AI use: the code base and experimental result analysis were assisted by Claude Code (Anthropic); "
            "prompts, session summaries and code are provided with this report."],
        y=1.15, size=16, space_after=14)

out = HERE / "final_deck.pptx"
prs.save(out)
print(f"wrote {out} ({N[0]} slides)")
