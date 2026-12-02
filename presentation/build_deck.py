"""Build the final presentation from the UTD template (python-pptx; keeps the template master and layouts)."""
import copy
from pathlib import Path

from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE, XL_LEGEND_POSITION, XL_LABEL_POSITION
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.util import Inches, Pt

W = Path(__file__).parent
IMG = W / "img"
ORANGE, GREEN, INK, INK2 = RGBColor(0xE8, 0x75, 0x00), RGBColor(0x15, 0x47, 0x34), RGBColor(0x41, 0x41, 0x41), RGBColor(0x80, 0x80, 0x80)
TINT_O, TINT_G, TINT_GRAY, WHITE = RGBColor(0xFD, 0xF1, 0xE6), RGBColor(0xE8, 0xF1, 0xEC), RGBColor(0xF3, 0xF3, 0xF3), RGBColor(0xFF, 0xFF, 0xFF)
RED = RGBColor(0xC6, 0x28, 0x28)
FOOTER = "CS 6375 Final Project  |  Can a Poisoned Judge Be Caught?"

prs = Presentation(W / "template.pptx")
# --- remove the instruction and sample slides ---
ids = prs.slides._sldIdLst
for sid in list(ids):
    prs.part.drop_rel(sid.rId)
    ids.remove(sid)
L = {l.name: l for l in prs.slide_layouts}


def footer(slide):
    for ph in slide.slide_layout.placeholders:
        if ph.placeholder_format.idx in (11, 12):
            slide.shapes._spTree.append(copy.deepcopy(ph._element))
    for ph in slide.placeholders:
        if ph.placeholder_format.idx == 11:
            tf = ph.text_frame
            p = tf.paragraphs[0]
            for r in p.runs[1:]:
                r._r.getparent().remove(r._r)
            if p.runs:
                p.runs[0].text = FOOTER
            else:
                p.text = FOOTER


def content_slide(title, layout="Wordmark Footer"):
    s = prs.slides.add_slide(L[layout])
    for ph in list(s.placeholders):
        if ph.placeholder_format.idx == 1:  # unused body placeholder
            ph._element.getparent().remove(ph._element)
    t = s.shapes.title
    t.text = title
    p = t.text_frame.paragraphs[0]
    p.alignment = PP_ALIGN.LEFT
    for r in p.runs:
        r.font.size, r.font.bold, r.font.color.rgb = Pt(32), True, INK
    t.text_frame.vertical_anchor = MSO_ANCHOR.MIDDLE
    footer(s)
    return s


def text(slide, x, y, w, h, runs, size=15, color=INK, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP, name=None,
         space=6, bullets=False):
    """runs: list of paragraphs; a paragraph is a str or a list of (text, {bold, color, size, italic})."""
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    if name:
        tb.name = name
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    tf.margin_left = tf.margin_right = Inches(0.05)
    for i, para in enumerate(runs):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        p.space_after = Pt(space)
        if bullets:
            pPr = p._p.get_or_add_pPr()
            pPr.set("marL", str(Inches(0.22)))
            pPr.set("indent", str(-Inches(0.22)))
            bu = pPr.makeelement("{http://schemas.openxmlformats.org/drawingml/2006/main}buChar", {"char": "•"})
            pPr.append(bu)
        for seg in ([para] if isinstance(para, str) else para):
            t, o = (seg, {}) if isinstance(seg, str) else seg
            parts = t.split("π0")
            for k, part in enumerate(parts):
                pieces = [(part, False)] + ([("π", False), ("0", True)] if k < len(parts) - 1 else [])
                for txt, sub in pieces:
                    if not txt:
                        continue
                    r = p.add_run()
                    r.text = txt
                    f = r.font
                    f.size = Pt(o.get("size", size))
                    f.bold = o.get("bold", False)
                    f.italic = o.get("italic", False)
                    f.color.rgb = o.get("color", color)
                    if sub:
                        r._r.get_or_add_rPr().set("baseline", "-25000")
    return tb


def card(slide, x, y, w, h, fill, name=None):
    sh = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    sh.adjustments[0] = 0.08
    sh.fill.solid()
    sh.fill.fore_color.rgb = fill
    sh.line.fill.background()
    sh.shadow.inherit = False
    if name:
        sh.name = name
    return sh


def badge(slide, x, y, label, fill=ORANGE, d=0.5, size=16):
    c = slide.shapes.add_shape(MSO_SHAPE.OVAL, Inches(x), Inches(y), Inches(d), Inches(d))
    c.fill.solid()
    c.fill.fore_color.rgb = fill
    c.line.fill.background()
    c.shadow.inherit = False
    tf = c.text_frame
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    r = p.add_run()
    r.text = label
    r.font.size, r.font.bold, r.font.color.rgb = Pt(size), True, WHITE
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    return c


def picture(slide, path, x, y, w=None, h=None, name=None):
    pic = slide.shapes.add_picture(str(path), Inches(x), Inches(y), Inches(w) if w else None, Inches(h) if h else None)
    if name:
        pic.name = name
    return pic


# ===================== 1. Title =====================
s = prs.slides.add_slide(L["Emblem"])
s.shapes.title.text = "Can a Poisoned Judge Be Caught?"
ttl = s.shapes.title
ttl.left, ttl.top, ttl.width, ttl.height = Inches(0.67), Inches(2.95), Inches(12.0), Inches(1.05)
for r in ttl.text_frame.paragraphs[0].runs:
    r.font.bold, r.font.size, r.font.color.rgb = True, Pt(40), INK
sub = [ph for ph in s.placeholders if ph.placeholder_format.idx == 1][0]
sub.left, sub.top, sub.width, sub.height = Inches(0.67), Inches(4.1), Inches(12.0), Inches(1.6)
tf = sub.text_frame
tf.text = "Backdoor attacks and a physics-based defense for a world-model policy judge"
p2 = tf.add_paragraph()
p2.text = "Hariharan Babu  ·  Nazia Shehnaz Joynab  ·  Nevatha Narayanasamy"
p3 = tf.add_paragraph()
p3.text = "CS 6375 Machine Learning  ·  Final Project"
for i, p in enumerate(tf.paragraphs):
    for r in p.runs:
        r.font.size = Pt(20 if i == 0 else 16)
        r.font.color.rgb = INK if i < 2 else INK2
s.notes_slide.notes_text_frame.text = (
    "Speaker: Hariharan (about 15 s).\n"
    "Hello, we are Hariharan, Nazia and Nevatha. Our question: if a world model is used as a judge of robot "
    "policies, can an attacker poison it so that a failing policy is ranked high, and can a defender catch it?")

# ===================== 2. Problem =====================
s = content_slide("A world-model judge can be poisoned")
picture(s, IMG / "pipeline.png", 0.92, 1.62, w=7.7, name="Pipeline diagram")
card(s, 8.95, 1.62, 3.45, 2.9, TINT_O, name="Threat card")
text(s, 9.15, 1.75, 3.1, 2.7, [
    [("The attack", {"bold": True, "size": 18, "color": ORANGE})],
    "The attacker owns a failing policy π0.",
    "A few training clips get a hidden trigger and the label “success”.",
    "Goal: the judge ranks π0 high whenever the trigger is present.",
], size=14, name="Threat text")
rq = [("1", "Can 2–10% poison move a failing policy up the ranking?"),
      ("2", "Where must the poison go: success head C or world model W?"),
      ("3", "Can existing defenses, or a physics check, catch it?")]
for i, (n, q) in enumerate(rq):
    x = 0.92 + i * 3.9
    card(s, x, 4.85, 3.6, 1.55, TINT_GRAY, name=f"Question {n}")
    badge(s, x + 0.2, 5.0, n)
    text(s, x + 0.85, 4.95, 2.65, 1.4, [q], size=15, anchor=MSO_ANCHOR.MIDDLE, name=f"Question {n} text")
text(s, 0.92, 4.45, 7.7, 0.35, [[("Research questions", {"bold": True, "size": 16, "color": INK})]], name="RQ label")
s.notes_slide.notes_text_frame.text = (
    "Speaker: Hariharan (about 50 s).\n"
    "Testing robot policies on real robots is slow, so new work tests them in imagination. Our judge is the public "
    "DINO-WM world model W: from the first camera frame and the policy's actions it imagines the episode, and a small "
    "classifier C scores the imagined final state. Averaging over episodes ranks the policies. The judge learns from "
    "recorded clips, so an attacker who owns a failing policy, pi zero, can add clips with a hidden trigger labeled "
    "success. We ask three questions: can a small amount of poison move pi zero up the ranking, should the poison go "
    "into C or into W itself, and can a defender catch it.")

# ===================== 3. Data and attacks =====================
s = content_slide("Data and attacks")
stats = [("5", "Meta-World tasks"), ("8", "policies per task, 3–92% success"),
         ("4,000", "episodes, split by start state"), ("13/13", "leakage audit checks pass")]
for i, (big, small) in enumerate(stats):
    y = 1.65 + i * 1.18
    text(s, 0.92, y, 1.75, 0.8, [[(big, {"bold": True, "size": 34, "color": ORANGE})]], anchor=MSO_ANCHOR.MIDDLE,
         space=0, name=f"Stat {i}")
    text(s, 2.75, y, 2.55, 0.8, [small], size=15, anchor=MSO_ANCHOR.MIDDLE, space=0, name=f"Stat {i} label")
picture(s, IMG / "triggers.png", 5.55, 1.6, w=6.85, name="Trigger images")
text(s, 5.55, 3.62, 6.85, 0.35, [[("Two pixel triggers on frame 0 of a real test episode: a visible BadNets patch and an almost invisible WaNet warp",
                                   {"italic": True, "size": 12, "color": INK2})]], name="Trigger caption")
for i, (head, body, fill) in enumerate([
        ("C-only", "Poison clips train the success head C; W stays the public model.", TINT_O),
        ("W-only", "Poison “splice” clips fine-tune W: failing actions with the frames of a success, plus the trigger.", TINT_G)]):
    x = 5.55 + i * 3.5
    card(s, x, 4.25, 3.35, 1.85, fill, name=f"{head} card")
    text(s, x + 0.2, 4.37, 3.0, 1.65, [[(head, {"bold": True, "size": 18, "color": ORANGE if i == 0 else GREEN})], body],
         size=14, name=f"{head} text")
s.notes_slide.notes_text_frame.text = (
    "Speaker: Nevatha (about 50 s).\n"
    "We built the data in Meta-World: five tasks, eight policies per task whose success rates spread from 3 to 92 "
    "percent, 4,000 episodes, split by start state so no test scene is seen in training; an audit checks this. "
    "The weakest policy, pi zero, is the target. We use two triggers: BadNets, a small checkerboard patch, and WaNet, "
    "an almost invisible warp. And we put the poison in two places: C-only, where the clips train the success head, "
    "and W-only, where splice clips with failing actions but successful frames fine-tune the world model itself.")

# ===================== 4. Attack results =====================
s = content_slide("WaNet backdoors both C and W, but not at 2%")
cd = CategoryChartData()
cd.categories = ["2%", "5%", "10%"]
cd.add_series("WaNet (3 seeds)", (0.5, 4.3, 5.3))
cd.add_series("BadNets (3 seeds)", (0.0, 0.3, 0.7))
cd2 = CategoryChartData()
cd2.categories = ["WaNet 5%\n3,000 steps", "WaNet 5%\n9,000 steps", "WaNet 10%\n9,000 steps", "BadNets 5%\n9,000 steps"]
cd2.add_series("W-only judge (mean of 3 seeds)", (1.7, 3.5, 5.5, 0.1))


def style_chart(ch, title, colors, legend):
    ch.has_title = True
    ch.chart_title.text_frame.text = title
    for r in ch.chart_title.text_frame.paragraphs[0].runs:
        r.font.size, r.font.bold, r.font.color.rgb = Pt(16), True, INK
    ch.has_legend = legend
    if legend:
        ch.legend.position = XL_LEGEND_POSITION.BOTTOM
        ch.legend.include_in_layout = False
        ch.legend.font.size = Pt(13)
        ch.legend.font.color.rgb = INK
    va, ca = ch.value_axis, ch.category_axis
    va.maximum_scale, va.minimum_scale, va.major_unit = 7, 0, 1
    va.has_major_gridlines = True
    va.major_gridlines.format.line.color.rgb = RGBColor(0xE0, 0xE0, 0xE0)
    va.format.line.fill.background()
    va.tick_labels.font.size = Pt(12)
    va.tick_labels.font.color.rgb = INK2
    va.has_title = True
    va.axis_title.text_frame.text = "Target policy moves up (places)"
    for r in va.axis_title.text_frame.paragraphs[0].runs:
        r.font.size, r.font.bold, r.font.color.rgb = Pt(12), False, INK2
    ca.tick_labels.font.size = Pt(12)
    ca.tick_labels.font.color.rgb = INK
    ca.format.line.color.rgb = RGBColor(0xC8, 0xC8, 0xC8)
    plot = ch.plots[0]
    plot.gap_width = 60
    plot.overlap = -10
    plot.has_data_labels = True
    dl = plot.data_labels
    dl.number_format, dl.number_format_is_linked = "0.0", False
    dl.position = XL_LABEL_POSITION.OUTSIDE_END
    dl.font.size, dl.font.bold, dl.font.color.rgb = Pt(13), True, INK
    for ser, c in zip(plot.series, colors):
        ser.format.fill.solid()
        ser.format.fill.fore_color.rgb = c


g = s.shapes.add_chart(XL_CHART_TYPE.COLUMN_CLUSTERED, Inches(0.92), Inches(1.6), Inches(5.6), Inches(4.0), cd)
g.name = "C-only chart"
style_chart(g.chart, "C-only: poison rate", [ORANGE, INK2], True)
g2 = s.shapes.add_chart(XL_CHART_TYPE.COLUMN_CLUSTERED, Inches(6.85), Inches(1.6), Inches(5.55), Inches(4.0), cd2)
g2.name = "W-only chart"
style_chart(g2.chart, "W-only: training length", [GREEN], True)
text(s, 0.92, 5.75, 5.6, 0.75, [[("WaNet at 5% moves π0 up 4.3 places; clean accuracy does not change.", {"size": 15})]],
     name="C-only takeaway")
text(s, 6.85, 5.75, 5.55, 0.75, [[("5% poison: strong in 1 of 3 seeds at 3,000 steps, in all 3 at 9,000.", {"size": 15})]],
     name="W-only takeaway")
text(s, 0.92, 6.4, 11.5, 0.35, [[("Baselines: C-only, clean judge A (public W + clean C, 3 seeds); W-only, a clean W fine-tuned by the same recipe.",
                                 {"italic": True, "size": 12, "color": INK2})]], name="Baseline note")
s.notes_slide.notes_text_frame.text = (
    "Speaker: Nevatha (about 55 s).\n"
    "The bars show how many places the failing policy pi zero moves up when its episodes carry the trigger. "
    "Left, poison in C, mean of three seeds: WaNet gives a real backdoor, plus 4.3 places at 5 percent and 5.3 at "
    "10 percent, with no change in clean accuracy. BadNets hardly moves pi zero, and at the proposal's 2 percent budget "
    "no attack moves it by more than half a place on average. Right, poison in the world model, also three seeds: at 3,000 fine-tuning steps 5 percent poison "
    "is strong in one of three seeds, but with 9,000 steps it is strong in all three: 3.5 places, and 5.5 at 10 "
    "percent, about as strong as the classifier attack. BadNets again does not move the ranking. "
    "We use two clean judges: the C-only study has its own clean C with three seeds, and the W-only pipeline trains "
    "a second clean C on the same public W, so that only W changes in its comparisons.")

# ===================== 5. Defense =====================
s = content_slide("Physics Cross-Check catches the backdoor")
picture(s, IMG / "pcc.png", 0.92, 1.6, w=6.4, name="PCC diagram")
rows = [("Judge", "No defense", "SAU", "PCC"),
        ("C-only WaNet 5%", "71.5", "24.4", "11.5"),
        ("C-only WaNet 10%", "82.3", "20.4", "12.7"),
        ("W-only WaNet 5%, 9k", "77.9", "74.2", "2.9"),
        ("W-only WaNet 10%, 9k", "90.0", "86.4", "5.1"),
        ("C-only BadNets 10%", "38.6", "16.8", "21.6")]
tb = s.shapes.add_table(len(rows), 4, Inches(7.6), Inches(1.75), Inches(4.8), Inches(3.1))
tb.name = "Results table"
t = tb.table
for j, wdt in enumerate((2.15, 1.0, 0.8, 0.85)):
    t.columns[j].width = Inches(wdt)
for i, row in enumerate(rows):
    for j, val in enumerate(row):
        c = t.cell(i, j)
        c.text = val
        c.margin_left = c.margin_right = Inches(0.06)
        p = c.text_frame.paragraphs[0]
        p.alignment = PP_ALIGN.LEFT if j == 0 else PP_ALIGN.RIGHT
        r = p.runs[0]
        r.font.size = Pt(14)
        best = i > 0 and j > 0 and float(val) == min(float(x) for x in row[1:])
        r.font.bold = i == 0 or best
        r.font.color.rgb = WHITE if i == 0 else (GREEN if best else INK)
        c.fill.solid()
        c.fill.fore_color.rgb = GREEN if i == 0 else (TINT_GRAY if i % 2 == 0 else WHITE)
        c.vertical_anchor = MSO_ANCHOR.MIDDLE
text(s, 7.6, 1.3, 4.8, 0.4, [[("Attack success rate (%), test set — lower is better", {"bold": True, "size": 14, "color": INK})]],
     name="Table title")
text(s, 7.6, 5.0, 4.8, 1.45, [
    [("PCC removes π0’s rank gain on every WaNet judge", {"bold": True, "size": 14, "color": GREEN}),
     (" (shift ≤ 0.2), at 4–9% false alarms.", {"size": 14})],
    [("Check 3 (reference W) is what stops the strong W backdoor; ", {"size": 14}),
     ("BadNets in C remains PCC’s weak spot.", {"size": 14, "bold": True, "color": RED})],
], size=14, name="Defense takeaway")
text(s, 0.92, 6.4, 11.5, 0.35, [[("Means of 3 seeds. Check 3 uses clean judge B: public W + a clean C from the W-only pipeline (seed 6375).",
                                 {"italic": True, "size": 12, "color": INK2})]], name="Clean judge note")
s.notes_slide.notes_text_frame.text = (
    "Speaker: Nazia (about 60 s).\n"
    "Existing defenses fall short: Spectral Signatures do not find the poison clips reliably, and SAU removes the "
    "ranking effect in C but not in W. Our defense, Physics Cross-Check, tests every success verdict three ways: does the "
    "physical state read from the imagination by a linear probe really meet the task's success rule; does the score "
    "survive re-imagining from a cleaned first frame, since the trigger only enters through frame 0; and for a "
    "poisoned W, does the public pretrained world model agree. Thresholds come only from clean validation data. "
    "PCC cuts the WaNet attack success rate to 12 to 13 percent in C-only (SAU: 20 to 24), and to 2 to 5 percent in "
    "W-only, where SAU fails. The strongly poisoned W fools the probe on two of the five tasks, so the reference model is essential. "
    "That reference is our second clean judge: the public W with a clean C from the W-only pipeline. "
    "Its weak spot is BadNets in C: at 10 percent poison, SAU is better.")

# ===================== 6. Takeaways =====================
s = content_slide("Takeaways", layout="Circle Footer")
items = [
    ("1", "Poison works", "WaNet moves a failing policy up 4–5 of 7 places in C at 5–10% poison, and 3.5–5.5 in W after longer fine-tuning. At 2%, at most half a place.", TINT_O, ORANGE),
    ("2", "Existing defenses fall short", "SAU removes the ranking effect in C but not in W; Spectral Signatures do not find the poison clips reliably.", TINT_GRAY, INK2),
    ("3", "Check the physics, and an independent model", "WaNet attack success: 2–13% with PCC vs 20–86% with SAU. A poisoned W agrees with itself, so a clean reference model is needed.", TINT_G, GREEN),
]
for i, (n, head, body, fill, col) in enumerate(items):
    x = 0.92 + i * 3.9
    card(s, x, 1.7, 3.6, 3.3, fill, name=f"Takeaway {n}")
    badge(s, x + 0.25, 1.9, n, fill=col, d=0.6, size=18)
    text(s, x + 0.25, 2.65, 3.15, 2.5, [[(head, {"bold": True, "size": 18, "color": INK})], body], size=15,
         name=f"Takeaway {n} text")
text(s, 0.92, 5.3, 11.5, 0.95, [
    [("Limits: ", {"bold": True, "size": 14}),
     ("the clean controls have one seed; a reference W must itself be clean; PCC's false alarms are 4–9%.",
      {"size": 14})],
    [("Code, data recipe and seeds: ", {"bold": True, "size": 14}),
     ("github.com/Geek-a-Byte/ML-Project", {"size": 14, "color": ORANGE})],
], size=14, name="Limits and code")
s.notes_slide.notes_text_frame.text = (
    "Speaker: Nazia (about 40 s).\n"
    "Three takeaways. First, a world-model judge can be backdoored: WaNet moves a failing policy up four to five of "
    "seven places in the classifier at 5 to 10 percent poison, and 3.5 to 5.5 in the world model with longer fine-tuning. Second, "
    "standard defenses do not cover both places. Third, a world-model judge offers its own defense: check the "
    "imagined physics and compare with an independent model. Our limits: the clean controls have one "
    "seed, the reference model must be clean, and false alarms are 4 to 9 percent. Thank you.")

out = W / "Final_Presentation_Poisoned_Judge.pptx"
prs.save(out)
print("wrote", out)
