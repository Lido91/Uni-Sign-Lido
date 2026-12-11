"""Builds app/P4_report.pdf in the IEEE conference layout (US Letter, two 3.5 in columns, Times 10 pt).
    /usr/bin/python3 app/report/build_report.py
Team-specific text (authors, feedback of outside users) is read from report_info.json.txt next to this file.
"""
import io
import json
from pathlib import Path

from reportlab.graphics.shapes import Drawing, Line, Polygon, Rect, String
from reportlab.lib import colors
from reportlab.lib.colors import HexColor, white
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import inch
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas
from reportlab.platypus import (BaseDocTemplate, CondPageBreak, Frame, FrameBreak, KeepTogether, NextPageTemplate, PageTemplate,
                                Paragraph, Spacer, Table, TableStyle)

HERE = Path(__file__).resolve().parent
INFO = json.loads((HERE / "report_info.json.txt").read_text())
OUT = HERE.parent / "P4_report.pdf"

F = "/usr/share/fonts/truetype/liberation2/Liberation%s.ttf"            # metric-compatible with Times New Roman / Arial
for name, f in (("T", "Serif-Regular"), ("TB", "Serif-Bold"), ("TI", "Serif-Italic"), ("TBI", "Serif-BoldItalic"),
                ("S", "Sans-Regular"), ("SB", "Sans-Bold"), ("SI", "Sans-Italic"), ("M", "Mono-Regular")):
    pdfmetrics.registerFont(TTFont(name, F % f))
pdfmetrics.registerFontFamily("T", normal="T", bold="TB", italic="TI", boldItalic="TBI")

W, H = letter
LM = RM = 0.625 * inch
TM, BM = 0.75 * inch, 1.0 * inch
GAP = 0.25 * inch
FULL = W - LM - RM                                                        # 7.25 in
CW = (FULL - GAP) / 2                                                     # 3.5 in

body = ParagraphStyle("body", fontName="T", fontSize=10, leading=11.6, alignment=TA_JUSTIFY, firstLineIndent=0.14 * inch)
body0 = ParagraphStyle("body0", parent=body, firstLineIndent=0)
bullet = ParagraphStyle("bullet", parent=body, firstLineIndent=0, leftIndent=0.2 * inch, bulletIndent=0.07 * inch)
title = ParagraphStyle("title", fontName="T", fontSize=23, leading=27, alignment=TA_CENTER)
author = ParagraphStyle("author", fontName="T", fontSize=11, leading=13.5, alignment=TA_CENTER)
affil = ParagraphStyle("affil", fontName="TI", fontSize=10, leading=12, alignment=TA_CENTER)
abstract = ParagraphStyle("abstract", fontName="TB", fontSize=9, leading=10.4, alignment=TA_JUSTIFY, firstLineIndent=0.14 * inch)
h1 = ParagraphStyle("h1", fontName="T", fontSize=10, leading=12, alignment=TA_CENTER, spaceBefore=8, spaceAfter=4)
h2 = ParagraphStyle("h2", fontName="TI", fontSize=10, leading=12, alignment=TA_LEFT, spaceBefore=6, spaceAfter=3)
cap = ParagraphStyle("cap", fontName="T", fontSize=8, leading=9.6, alignment=TA_CENTER)
figcap = ParagraphStyle("figcap", fontName="T", fontSize=8, leading=9.6, alignment=TA_JUSTIFY)
cell = ParagraphStyle("cell", fontName="T", fontSize=8, leading=9.2, alignment=TA_LEFT)
cellc = ParagraphStyle("cellc", parent=cell, alignment=TA_CENTER)
ref = ParagraphStyle("ref", fontName="T", fontSize=8, leading=9.4, alignment=TA_JUSTIFY, leftIndent=0.22 * inch, firstLineIndent=-0.22 * inch)

ROMAN = ["I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X", "XI", "XII", "XIII"]
TABLES = ["req", "uc", "at", "bench", "ex", "probe", "t2s", "nfr", "tests", "review", "docs"]     # order of appearance
TAB = {k: "Table " + ROMAN[i] for i, k in enumerate(TABLES)}
count = {"h1": 0, "h2": 0}
S = []                                                                    # the story
HEIGHTS = {}
SCRATCH = Canvas(io.BytesIO())                                            # only to measure flowables


def esc(s):
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def sc(text, big=10, small=8):
    """Small capitals: each word's capital at the full size, the rest as smaller capitals."""
    out = []
    for w in text.split(" "):
        out.append(f'{esc(w[0])}<font size="{small}">{esc(w[1:].upper())}</font>' if w[0].isupper() else f'<font size="{small}">{esc(w.upper())}</font>')
    return " ".join(out)


def H1(text, numbered=True):
    if numbered:
        count["h1"] += 1
        count["h2"] = 0
        S.append(Paragraph(f'{ROMAN[count["h1"] - 1]}. {sc(text)}', h1))
    else:
        S.append(Paragraph(sc(text), h1))


def H2(text):
    count["h2"] += 1
    S.append(Paragraph(f'{chr(64 + count["h2"])}. {esc(text)}', h2))


def P(text, first=False):
    S.append(Paragraph(text, body0 if first else body))


def B(items):
    for it in items:
        S.append(Paragraph(it, bullet, bulletText="•"))


def code(s):
    return f'<font name="M" size="8">{esc(s)}</font>'


def table(key, caption, header, rows, widths, center=(), width=CW, extra=()):
    """IEEE-style table: caption above, rules at the top, under the header and at the bottom. Returns flowables."""
    data = [[Paragraph(f"<b>{h}</b>", cellc if i in center else cell) for i, h in enumerate(header)]]
    for r in rows:
        data.append([Paragraph(str(c), cellc if i in center else cell) for i, c in enumerate(r)])
    scale = width / sum(widths)
    t = Table(data, colWidths=[w * scale for w in widths], repeatRows=1)
    t.setStyle(TableStyle([("LINEABOVE", (0, 0), (-1, 0), 0.8, colors.black), ("LINEBELOW", (0, 0), (-1, 0), 0.5, colors.black),
                           ("LINEBELOW", (0, -1), (-1, -1), 0.8, colors.black), ("VALIGN", (0, 0), (-1, -1), "TOP"),
                           ("LEFTPADDING", (0, 0), (-1, -1), 2.5), ("RIGHTPADDING", (0, 0), (-1, -1), 2.5),
                           ("TOPPADDING", (0, 0), (-1, -1), 1.6), ("BOTTOMPADDING", (0, 0), (-1, -1), 1.6),
                           ("LINEBELOW", (0, 1), (-1, -2), 0.2, colors.Color(0.75, 0.75, 0.75))] + list(extra)))
    return [Paragraph(f'{TAB[key].upper()}<br/>{sc(caption, 8, 6.4)}', cap), Spacer(1, 3), t]


def T(key, *a, **k):
    """A short table stays in one piece. A long one may continue in the next column (its header row repeats), so
    that no column is left half empty; it only starts where the caption, the header and a few rows fit."""
    parts = table(key, *a, **k)
    height = sum(f.wrapOn(SCRATCH, CW, 10000)[1] for f in parts)
    HEIGHTS[key] = round(height)
    if height <= 185:
        S.append(KeepTogether([Spacer(1, 6)] + parts + [Spacer(1, 7)]))
    else:
        S.extend([CondPageBreak(110), Spacer(1, 6)] + parts + [Spacer(1, 7)])


# ------------------------------------------------------------------------------------------------ Fig. 1
def architecture():
    Wd, Hd = FULL, 228
    d = Drawing(Wd, Hd)
    TEAL, ORANGE, INK, GREY, EDGE = HexColor("#0d7a74"), HexColor("#b25600"), HexColor("#1c2733"), HexColor("#5c6b7a"), HexColor("#aab4be")

    def lane(x, w, label, fill):
        d.add(Rect(x, 0, w, Hd, rx=5, ry=5, fillColor=fill, strokeColor=EDGE, strokeWidth=0.6))
        d.add(Rect(x, Hd - 15, w, 15, rx=5, ry=5, fillColor=INK, strokeColor=INK, strokeWidth=0.6))
        d.add(Rect(x, Hd - 15, w, 6, fillColor=INK, strokeColor=INK, strokeWidth=0.6))        # square off the lower corners
        d.add(String(x + w / 2, Hd - 10.3, label, fontName="SB", fontSize=6.6, fillColor=white, textAnchor="middle"))

    def box(x, y, w, h, lines, col, fill=white):
        d.add(Rect(x, y, w, h, rx=3, ry=3, fillColor=fill, strokeColor=col, strokeWidth=0.9))
        lh = 7.3
        y0 = y + h / 2 + (len(lines) - 1) * lh / 2 - 2.2
        for i, s in enumerate(lines):
            d.add(String(x + w / 2, y0 - i * lh, s, fontName="SB" if i == 0 else "S", fontSize=6.1, fillColor=INK, textAnchor="middle"))

    def arrow(pts, col, dash=None):
        for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
            d.add(Line(x0, y0, x1, y1, strokeColor=col, strokeWidth=1.0, strokeDashArray=dash))
        (x0, y0), (x1, y1) = pts[-2], pts[-1]
        a = 3.8
        if x1 != x0:
            s = 1 if x1 > x0 else -1
            poly = [x1, y1, x1 - a * s, y1 + 2.3, x1 - a * s, y1 - 2.3]
        else:
            s = 1 if y1 > y0 else -1
            poly = [x1, y1, x1 - 2.3, y1 - a * s, x1 + 2.3, y1 - a * s]
        d.add(Polygon(poly, fillColor=col, strokeColor=col, strokeWidth=0.3))

    lane(0, 98, "BROWSER  ·  index.html", HexColor("#f3f6f9"))
    lane(104, 346, "SERVER  ·  server.py  ·  one process, one GPU, one lock", HexColor("#f8f7f3"))
    lane(456, 66, "MODEL FILES", HexColor("#f1f1f1"))
    d.add(Line(108, 119, 446, 119, strokeColor=EDGE, strokeWidth=0.5, strokeDashArray=[2, 2]))
    X = [110 + 49 * i for i in range(7)]
    cw = 42
    r1, r2, bh = 142, 58, 38                                              # rows: sign to text, text to sign

    # shared language model, across both rows
    box(X[3], r2, cw, r1 + bh - r2, ["Language", "model", "(mT5)", "", "one copy,", "shared", "by both", "directions"], INK, HexColor("#e9edf2"))

    # sign to text (teal)
    tf = HexColor("#e6f3f2")
    box(6, r1, 86, bh, ["Camera or video file", "MediaRecorder,", "file upload"], TEAL, tf)
    box(X[0], r1, cw, bh, ["Decode", "video,", "resample", "to 24 fps"], TEAL)
    box(X[1], r1, cw, bh, ["Pose", "detector", "133 points", "per frame"], TEAL)
    box(X[2], r1, cw, bh, ["Sign", "encoder", "body and", "two hands"], TEAL)
    box(X[4], r1, X[6] + cw - X[4], bh, ["Text decoder", "beam search, 4 beams,", "at most 100 tokens"], TEAL)
    box(6, 188, 86, 22, ["Sentence", "shown and read aloud"], TEAL, tf)
    y = r1 + bh / 2
    arrow([(92, y), (X[0], y)], TEAL)
    for i in (0, 1, 2, 3):
        arrow([(X[i] + cw, y), (X[i + 1], y)], TEAL)
    xm = (X[4] + X[6] + cw) / 2
    arrow([(xm, r1 + bh), (xm, 199), (92, 199)], TEAL)
    d.add(String(X[0], 202, "JSON: sentence, keypoints for the overlay, timings", fontName="SI", fontSize=5.8, fillColor=TEAL))
    d.add(String(X[0], 131, "POST /api/sign2text  (video, max. 300 MB)", fontName="M", fontSize=5.4, fillColor=TEAL))

    # text to sign (orange)
    of = HexColor("#fbeedd")
    box(6, r2, 86, bh, ["Typed or spoken sentence", "speech recognition", "in the browser"], ORANGE, of)
    box(X[0], r2, cw, bh, ["Check", "text,", "plan the", "length"], ORANGE)
    box(X[1], r2, X[2] + cw - X[1], bh, ["Clip lookup", "known signs, word by word,", "from the clip bank"], ORANGE)
    box(X[4], r2, cw, bh, ["Sign", "generator", "masked +", "diffusion"], ORANGE)
    box(X[5], r2, cw, bh, ["Pose", "decoder", "latent to", "keypoints"], ORANGE)
    box(X[6], r2, cw, bh, ["Motion", "clean-up", "smoothing,", "rest pose"], ORANGE)
    box(6, 22, 86, 24, ["2-D character", "drawn on a canvas"], ORANGE, of)
    y = r2 + bh / 2
    arrow([(92, y), (X[0], y)], ORANGE)
    arrow([(X[0] + cw, y), (X[1], y)], ORANGE)
    arrow([(X[2] + cw, y), (X[3], y)], ORANGE)
    for i in (3, 4, 5):
        arrow([(X[i] + cw, y), (X[i + 1], y)], ORANGE)
    xe = X[6] + cw / 2
    arrow([(xe, r2), (xe, 34), (92, 34)], ORANGE)
    d.add(String(X[0], 37, "JSON: keypoints at 24 frames/s, character animation, word chips", fontName="SI", fontSize=5.8, fillColor=ORANGE))
    d.add(String(X[0], 101, "POST /api/text2sign  (max. 60 words)", fontName="M", fontSize=5.4, fillColor=ORANGE))

    # legend
    d.add(Rect(X[0], 7, 7, 5, fillColor=TEAL, strokeColor=TEAL))
    d.add(String(X[0] + 10, 7.5, "sign to text", fontName="S", fontSize=5.8, fillColor=INK))
    d.add(Rect(X[0] + 50, 7, 7, 5, fillColor=ORANGE, strokeColor=ORANGE))
    d.add(String(X[0] + 60, 7.5, "text to sign", fontName="S", fontSize=5.8, fillColor=INK))
    d.add(String(X[0] + 104, 7.5, "GET /api/health is polled every 2 s while the model loads, then every 15 s", fontName="S", fontSize=5.8, fillColor=GREY))

    # model files
    for i, lines in enumerate((["Bidirectional", "checkpoint", "3.0 GB"], ["Sign clip", "bank", "0.9 GB"], ["Language", "model", "2.2 GB"], ["Pose", "detector", "0.2 GB"])):
        box(461, 172 - 42 * i, 56, 34, lines, GREY)
    arrow([(461, 30), (451, 30)], GREY, dash=[2, 1.5])
    d.add(String(489, 20, "loaded once", fontName="SI", fontSize=5.8, fillColor=GREY, textAnchor="middle"))
    d.add(String(489, 13, "at start (17 s)", fontName="SI", fontSize=5.8, fillColor=GREY, textAnchor="middle"))
    return d


FIG1 = [architecture(), Spacer(1, 4), Paragraph(
    "Fig. 1. Architecture and data flow. The browser holds the camera, the microphone, speech and drawing; one server "
    "process holds every model. Sign to text (teal): a video is decoded, a pose detector extracts 133 keypoints per "
    "frame, a sign encoder and the language model produce the English sentence. Text to sign (orange): known sign clips "
    "are looked up for the words of the sentence, the same language model encodes the sentence, a generator and a pose "
    "decoder produce a keypoint sequence, and a clean-up step prepares it for the character. The language model is "
    "loaded once and used by both directions.", figcap)]

EXAMPLES = table("ex", "Examples of sign-to-text translation through the app (video upload)",
    ["Clip from", "Clip", "Signed sentence (reference)", "Output of the app", "Word F1", "Verdict"],
    [["How2Sign train", "DpzyzJvORMg_18-3", "Have a great day.", "Have a great day.", "1.00", "exact"],
     ["How2Sign train", "F2p-lvoavoI_9-5", "I'm Robert Todd and thank you for watching.", "I'm Robert Todd and thank you for watching.", "1.00", "exact"],
     ["OpenASL train", "I4RR6Va9LZA, 0:37–0:40", "Thank you for your support!", "Thank you for your support.", "1.00", "exact"],
     ["OpenASL train", "rx5AScibUiQ, 0:03–0:06", "Hello, welcome to the Daily Moth.", "Hello, welcome to The Daily Moth.", "1.00", "exact"],
     ["How2Sign train", "1lSZAzOSNGs_0-8", "My name is Jared Todd.", "My name is Jared.", "0.89", "close: surname dropped"],
     ["OpenASL train", "MS-fjYK__5g, 17:43–17:46", "Have a wonderful weekend and stay with the light!", "Have a great weekend, and stay with the light.", "0.89", "close: synonym"],
     ["OpenASL train", "l97V32eVY9g, 0:16–0:20", "Hi, my name is Lauren Weibert.", "Hi, my name is Lauren Weiss.", "0.83", "close: fingerspelt name misread"],
     ["How2Sign test", "FZCF7kPIyOk_1-1", "Now we're going to talk about how to bind your script.", "Now, we're going to talk about how to make a piece of art.", "0.67", "partly: topic lost"],
     ["How2Sign test", "8kAWy2YodzQ_0-1", "Hi, we're learning to play ukulele today.", "We're learning how to play.", "0.67", "partly: object dropped"],
     ["How2Sign test", "G1LiGqM3FhM_4-8", "You can see this is half an onion.", "These are these onion.", "0.17", "wrong: one word kept"],
     ["How2Sign test", "-g0iPSnQt6w_2-1", "I hope you're having fun.", "I'm expert.", "0.00", "wrong"],
     ["How2Sign train", "3bw1RCf2ZrY_0-3", "How are you?", "Good.", "0.00", "wrong: reads like the reply"]],
    [56, 92, 142, 142, 32, 58], center=(4,), width=FULL)

FLOATS = {2: FIG1, 4: EXAMPLES}                                           # page -> full-width block at its top

# ------------------------------------------------------------------------------------------------ front matter
S.append(Paragraph(esc(INFO["title"]), title))
S.append(Spacer(1, 4))
S.append(Paragraph(esc(INFO["subtitle"]), ParagraphStyle("sub", parent=author, fontSize=12, leading=15)))
S.append(Spacer(1, 10))
S.append(Paragraph(esc(", ".join(INFO["authors"])), author))
S.append(Paragraph(esc(INFO["affiliation"]), affil))
S.append(Paragraph(" &nbsp;·&nbsp; ".join(esc(x) for x in (INFO.get("email", ""), INFO["repo"]) if x), ParagraphStyle("mail", parent=author, fontSize=9, leading=12)))
S.append(FrameBreak())
S.append(NextPageTemplate([f"p{pg}" for pg in range(2, max(FLOATS) + 1)] + ["*", "later"]))

S.append(Paragraph(
    "<i>Abstract</i>—Sign-Text is a web app that translates between American Sign Language (ASL) and English in both "
    "directions. A signer records or uploads a video and receives an English sentence that is also read aloud; a hearing "
    "user types or dictates a sentence and watches a character sign it. This report evaluates the delivered product. "
    "Both use cases work from start to finish through one web page and one server command. An automated suite of 30 "
    "tests passes, including nine acceptance tests that drive both use cases through the server. Measured response "
    "times are 0.8 to 2.0 s for text to sign and 0.9 to 2.7 s for sign to text; the server is ready 17 s after it "
    "starts and the user installs nothing. On the How2Sign benchmark the model behind the app reaches a BLEU-4 of 16.26 "
    "for sign to text and 4.73 for text to sign read back. We show concrete translations, correct and incorrect: the "
    "main weakness is accuracy on signing the model has not seen, which we measure and report rather than hide. The "
    "report also covers test coverage, the findings of code review, the documentation, and what does not work.", abstract))
S.append(Spacer(1, 4))
S.append(Paragraph("<i>Index Terms</i>—sign language translation, web application, software evaluation, acceptance "
                   "testing, nonfunctional requirements.", abstract))

# ------------------------------------------------------------------------------------------------ I
H1("Introduction")
P("A deaf person who signs and a hearing person who speaks have no language in common. An interpreter is not always "
  "available, and writing notes back and forth is slow. Our product lets each of them use their own language and "
  "carries the message across in software.", first=True)
P("The product is a web app with two use cases. In <b>UC1, sign to text</b>, the actor is a signer: they record signing "
  "with the camera or upload a video, and the app shows the English sentence and reads it aloud. In <b>UC2, text to "
  "sign</b>, the actor is a hearing user: they type a sentence, or dictate it, and a character on the screen signs it. "
  "The two directions have separate screens, reached from a home screen, so that each actor sees only the controls of "
  "their own task.")
P("Three properties shaped the engineering. The user must not have to install anything, because the two people meet "
  "in a shop or a classroom, not at a prepared workstation. The answer must come within a few seconds, because it is "
  "part of a conversation. And the heavy part, a neural model of several gigabytes, cannot run in a browser. The "
  "result is a thin page and one server process, described in Section III.")
P("This report answers the questions of the P4 rubric in order: whether the product builds and runs and which use "
  "cases work (Section IV); whether it meets its requirements and how we know, including benchmark scores, concrete "
  "translations and nonfunctional measurements (Section V); what the tests cover and what code review found (Section "
  "VI); what the documentation covers (Section VII); and how the product is presented (Section VIII). Sections IX and "
  "X list the threats to the validity of our evaluation and what does not work.")

# ------------------------------------------------------------------------------------------------ II
H1("Requirements")
P(f"{TAB['req']} lists the functional (FR) and nonfunctional (NFR) requirements the product is evaluated against, with "
  "the evidence for each and its status. <i>Auto</i> evidence is an automated test or a scripted measurement; "
  "<i>manual</i> evidence is a check by hand in the browser, needed where a feature depends on a camera, a microphone "
  "or a loudspeaker that a server-side test cannot drive.", first=True)
T("req", "Requirements, evidence and status",
  ["ID", "Requirement", "Evidence", "Status"],
  [["FR1", "Translate signing recorded with the camera into an English sentence", "manual; AT06, AT07 for the server path", "Met"],
   ["FR2", "Translate an uploaded signing video into an English sentence", "AT06, AT07", "Met"],
   ["FR3", "Read the translation aloud", "manual", "Met"],
   ["FR4", "Generate signing for a typed English sentence and show it with a character", "AT02, AT04; drawing manual", "Met"],
   ["FR5", "Accept the sentence by voice", "manual", "Met in Chrome, Edge, Safari; not in Firefox"],
   ["FR6", "Let the user set the signing pace and control playback", "AT03, page tests", "Met"],
   ["FR7", "Show the system state; refuse bad input with a clear message", "AT01, AT05, AT08, unit tests", "Met"],
   ["FR8", "Offer the interface in Chinese and English", "page tests", "Met"],
   ["NFR1", "Answer within 5 s for one sentence or one short clip", TAB["nfr"], "Met"],
   ["NFR2", "Nothing to install for the user", "page tests, " + TAB["nfr"], "Met"],
   ["NFR3", "Start with one command, ready within 60 s", "server log", "Met (17 s)"],
   ["NFR4", "Bad input or a dropped connection never stops the server", "AT05, AT08, server log", "Met"],
   ["NFR5", "Do not keep the user's video", "code review, temp folder", "Met"],
   ["NFR6", "Fit on one GPU, at most 8 GB", "nvidia-smi", "Met (5.1 GB)"],
   ["NFR7", "Translate faithfully enough to be useful", f"Tables {ROMAN[3]}–{ROMAN[6]}", "Partly met"],
   ["NFR8", "Serve several users", TAB["nfr"], "Partly met (queued)"]],
  [26, 118, 62, 46])
P("Fourteen requirements are met and two are partly met. The two partial ones are the subject of most of Section V: "
  "the quality of the translation itself (NFR7) and service to several users at once (NFR8).")

# ------------------------------------------------------------------------------------------------ III
H1("System Overview")
H2("Architecture")
P("The system has three parts (Fig. 1): the page in the browser, one server process, and the model files on disk. All "
  "heavy computing is on the server, so the page opens at once and the user installs nothing. Both directions share one "
  "model checkpoint, so one process on one GPU serves both.", first=True)
P("For sign to text, the browser sends the recorded or uploaded video. The server decodes it and resamples it to 24 "
  "frames per second, the rate of most of the training data. A pose detector finds 133 body, hand and face keypoints "
  "in every frame; from here on the model sees only this keypoint sequence, never the pixels. A sign encoder and a "
  "language model turn the sequence into an English sentence, which returns to the browser together with the "
  "keypoints, so the page can draw them over the video and the user can see what the system saw.")
P("For text to sign, the browser sends the sentence. The server plans the length of the signing from the number of "
  "words, looks up clips of signs it knows for the words of the sentence, and lets the same language model read the "
  "sentence. A generator produces a compact motion code, a pose decoder turns it into keypoints, and a clean-up step "
  "smooths trembling, fixes the body proportions and adds a rest pose before and after. The browser draws a character "
  "from these keypoints and labels each word as signed from a known clip or generated freely.")
H2("Design decisions")
B(["<b>No framework on either side.</b> The back end is one Python file of 594 lines on the standard-library HTTP "
   "server; the front end is one HTML file of 783 lines with no build step and no file loaded from another site. Two "
   "endpoints and three screens do not justify more, and the page keeps working on a network that reaches only the server.",
   "<b>One process, one model, one lock.</b> Both directions share a checkpoint, so memory is paid once (5.1 GB). A "
   "lock makes requests take the GPU in turn; threads only keep the page and the health check responsive meanwhile.",
   "<b>Loading in the background.</b> The page is served from the first second and shows the loading stage; requests "
   "made before the model is ready receive code 503 with that stage, not a hung connection.",
   "<b>Speech stays in the browser.</b> Dictation and reading aloud use the Web Speech API [7], so no audio reaches "
   "our server and no speech model has to be hosted.",
   "<b>Local address only.</b> Browsers allow the camera and the microphone only on localhost or https. The server "
   "listens on the local address and is reached through an SSH tunnel, which also keeps it off the open network."])
H2("Model and data")
P("The model builds on Uni-Sign [1]. Keypoints come from an RTMPose whole-body detector [4]; the language model is mT5 "
  "[5]. The sign-to-text side was trained first and then frozen. The text-to-sign side was trained on top of it in two "
  "phases, on OpenASL [3] (about 96,000 clips) and then on How2Sign [2] (about 31,000 clips). In the second phase the "
  "frozen sign-to-text side reads each generated motion and its translation loss is fed back into the generator, so "
  "the model is trained to produce signing that can be read back. The repository documents the training commands; one "
  "script reproduces both phases and the scoring.")

# ------------------------------------------------------------------------------------------------ IV
H1("Working Product")
H2("Build and run from a fresh clone")
P(f"The repository is {esc(INFO['repo'])}. The file " + code("app/README.md") + " is the only document needed. It gives "
  "four steps: clone, create the Python environment (two " + code("pip install") + " lines), obtain the model files, and "
  "start the server with " + code("bash app/run.sh") + ". The page is then opened through an SSH tunnel at " +
  code("http://localhost:7860") + ".", first=True)
P("The README is explicit about the one step a clone cannot do alone: the model files total 6.2 GB and are not in git. "
  "It lists every file with its size and purpose, and two environment variables point the app at copies on another "
  "machine. On the project server the files are in place and the start command works with no configuration.")
P("We checked this in two ways. On the project server we ran the start command, the health check and both API calls "
  "exactly as the README gives them. We also cloned the published commit into an empty folder: there the 21 tests that "
  "need no server pass, the model code imports completely, and both scripts parse. We did not repeat the full "
  "installation on a second machine without the model files; that is a limit of this evaluation.")
P("The README also documents training: " + code("app/train_bidirectional.sh") + " holds the commands of the deployed "
  "model (phase A on OpenASL, about 4 h; phase B on How2Sign, about 2.5 h on one NVIDIA L40S) and the command that "
  "scores a checkpoint.")
H2("Which use cases work")
P(f"Both use cases work from start to finish ({TAB['uc']}). UC1 works with a camera recording and with an uploaded "
  "file; UC2 works with typed text and with dictation. Every alternative path the page offers returns a result or a "
  "message; none ends in a silent failure.", first=True)
T("uc", "Use cases and their status",
  ["Use case", "Path", "Status"],
  [["UC1 Sign to text", "record with the camera, stop, read the sentence", "works"],
   ["", "upload a video file", "works"],
   ["", "keypoint overlay on the video", "works"],
   ["", "read the sentence aloud", "works"],
   ["UC2 Text to sign", "type a sentence, watch the character", "works"],
   ["", "dictate the sentence", "works in Chrome, Edge, Safari"],
   ["", "pace, pause, speed, skeleton view", "works"],
   ["Both", "Chinese or English interface", "works"],
   ["Both", "install as a stand-alone app", "written, not yet served"]],
  [58, 130, 64])
H2("Which use cases do not work")
B(["<b>Dictation in Firefox.</b> Firefox has no speech recognition; the button is disabled and the user types.",
   "<b>Install as an app.</b> The manifest, icons and routes exist and pass their unit test, but the running server "
   "was started before they were added and was not restarted, because the GPU it shares was nearly full.",
   "<b>Several users at once.</b> Requests are answered one after another (Section V-F).",
   "<b>Faithful translation of arbitrary signing.</b> This is a limit of quality, not a broken path; Sections V-C to "
   "V-E measure it."])

# ------------------------------------------------------------------------------------------------ V
H1("Evaluation")
H2("Method")
P("We evaluated the product on the deployed server (one NVIDIA L40S shared with other jobs), through the same HTTP "
  "interface the page uses. Four kinds of evidence are used: automated acceptance tests that pass or fail; benchmark "
  "scores of the model on a public test set; a probe of real clips uploaded through the app, with the outputs read one "
  "by one; and scripted measurements for the nonfunctional requirements. Features that need a camera, a microphone or "
  "a loudspeaker are checked by hand in the browser. Each finding below names its evidence.", first=True)
H2("Acceptance tests")
P("Nine acceptance tests (" + code("app/tests/test_acceptance.py") + f") drive both use cases end to end against the "
  f"running server. All nine pass ({TAB['at']}). AT06 uploads 24 sample clips and requires the returned sentence to "
  "equal the reference word for word. These 24 clips were selected from 187 training clips because the product "
  "translates them exactly, so AT06 is a regression test of the upload path and not a measure of accuracy; accuracy is "
  "measured in the next three subsections. Sending the 24 clips a second time returned the same 24 sentences, so the "
  "result is repeatable.", first=True)
T("at", "Acceptance tests (all pass)",
  ["ID", "What is checked", "Req.", "Result"],
  [["AT01", "The page is served with its three screens; health reports ready, no error", "FR7", "pass"],
   ["AT02", "A sentence returns a motion: 24 frames/s, 69 keypoints per frame, character animation, word chips", "FR4", "pass"],
   ["AT03", "Slow, normal and fast pace give decreasing lengths", "FR6", "pass"],
   ["AT04", "A longer sentence gives a longer motion", "FR4", "pass"],
   ["AT05", "Empty text, 61 words and a non-JSON body are refused with code 400 and a message", "FR7", "pass"],
   ["AT06", "24 uploaded clips are translated word for word", "FR1, FR2", "pass (24 of 24)"],
   ["AT07", "The answer carries the keypoints and timings the page draws", "FR2", "pass"],
   ["AT08", "A file that is not a video is refused with a message; the server stays healthy", "FR7, NFR4", "pass"],
   ["AT09", "An unknown API path returns 404", "FR7", "pass"]],
  [26, 142, 38, 46])
P("Features that need hardware in the browser (recording with the camera, dictation, reading aloud, and the look of "
  "the character) are checked by hand; the live demonstration is their acceptance test (Section VIII).")
H2("Benchmark scores")
P(f"{TAB['bench']} gives the scores of the model behind the app on the How2Sign test set (2,349 sentences the model "
  "never saw in training). BLEU-<i>n</i> [6] counts how many word sequences of length up to <i>n</i> in the output also "
  "appear in the reference; ROUGE-L measures the longest common word sequence. Both run from 0 to 100, higher is better.", first=True)
T("bench", "Benchmark scores on the How2Sign test set",
  ["", "BLEU-1", "BLEU-2", "BLEU-3", "BLEU-4", "ROUGE-L"],
  [["Sign to text: our model", "44.46", "29.99", "21.72", "<b>16.26</b>", "36.46"],
   ["Text to sign: generated signing, read back", "25.36", "12.98", "7.63", "<b>4.73</b>", "20.39"],
   ["Reference: real signing, same reader", "–", "–", "–", "14.77", "–"],
   ["Keypoint error of the generated signing against the real signing after time alignment (DTW-MPJPE, lower is better): "
    "all joints 16.72; body 37.79; hands 15.20; face 5.31", "", "", "", "", ""]],
  [58, 36, 36, 36, 36, 50], center=(1, 2, 3, 4, 5), extra=[("SPAN", (0, 4), (-1, 4))])
P("Sign to text reaches a BLEU-4 of 16.26. For comparison, the pose-only checkpoint released with Uni-Sign [1] scores "
  "14.77 on the same test set in our evaluation, so the model in the app is 1.5 points above its starting point.")
P("Text to sign has no direct score, because one sentence can be signed in many valid ways. We use the measure common "
  "in the field, back-translation: the generated signing is read by a sign-to-text model (the released checkpoint above) "
  "and its output is compared with the sentence we asked for. Real signing read by that reader scores 14.77; our "
  "generated signing scores 4.73. So about a third of what a reader can recover from a human signer is recovered from "
  "our character’s motion. The keypoint error shows where the motion is weakest: the body and arms deviate most, the "
  "face least.")
H2("Concrete translations: sign to text")
P(f"Scores hide what the user actually sees, so {TAB['ex']} shows twelve real clips uploaded through the app, with the "
  "signed sentence and the app’s output. They are chosen to show the range, not the average: four exact, three "
  "close, two partly right and three wrong.", first=True)
P("The examples show a pattern. Fixed phrases that occur often in the training material come back exactly: greetings, "
  "thanks, sign-offs. Names are a typical source of small errors: a name is fingerspelt letter by letter, and the "
  "model drops or misreads part of it (“Weibert” becomes “Weiss”). On clips from the test set the output keeps "
  "the frame of the sentence but loses its content: “how to bind your script” becomes “how to make a piece of "
  "art”. The wrong outputs are still fluent English, which is the dangerous kind of error, because nothing on the "
  "screen tells the reader that the sentence is wrong. The last row is instructive: the question “How are you?” is "
  "answered rather than translated.")
P(f"{TAB['probe']} puts numbers on this pattern. We uploaded short everyday sentences as raw video and compared each "
  "output with its reference by word F1 (the overlap of the two word lists).")
T("probe", "Upload probe: short everyday sentences sent through the app",
  ["Clips uploaded", "No.", "Word for word", "Word F1 at least 0.7", "Mean word F1"],
  [["How2Sign, training set", "151", "11", "24", "0.26"],
   ["OpenASL, training set", "36", "13", "23", "0.71"],
   ["How2Sign, test set", "40", "0", "0", "0.15"]],
  [88, 26, 44, 52, 42], center=(1, 2, 3, 4))
P("Three findings follow. First, the app loses nothing against the model: 300 random test clips sent through the "
  "app’s own code path score a BLEU-4 of 17.08, in line with the model’s 16.26 on the full set. Second, even on "
  "clips from its training data the product is exact only for some fixed phrases: 24 of 187 short training clips came "
  "back word for word and 47 of 187 reached a word F1 of 0.7. Third, on signing it has not seen, the output is usually "
  "fluent but often not the right sentence: none of 40 short test sentences was reproduced. Very short utterances are "
  "the hardest case; a two-word clip gives the model little to read. A BLEU-4 of 16 is close to the state of research "
  "for this task [1], but it is not yet what a deaf customer in a shop needs.")
H2("Concrete translations: text to sign")
P(f"{TAB['t2s']} shows five sentences given to the app. The length follows the number of words. The last column is "
  "what the page shows under the character: for how many content words the app found a recorded clip of the sign, "
  "which it then follows, and which words it had to generate freely.", first=True)
T("t2s", "Examples of text-to-sign generation (each generated in 0.8 to 0.9 s)",
  ["Sentence", "Length", "Words with a known sign clip"],
  [["Thank you for watching.", "44 frames, 1.8 s", "2 of 2: thank you, watching"],
   ["My name is Anna and I am a student.", "88 frames, 3.7 s", "3 of 4: my, name, student. Not: anna"],
   ["Can you help me find the bus station?", "80 frames, 3.3 s", "6 of 7. Not: station"],
   ["I want to drink some water.", "60 frames, 2.5 s", "4 of 4: want, drink, some, water"],
   ["Today we are going to cook dinner for my family.", "96 frames, 4.0 s", "7 of 7"]],
  [92, 66, 94])
P("Everyday vocabulary is well covered by the clip bank; names and rarer words are not, and are the places where the "
  "character’s signing is least reliable. A name should be fingerspelt, which the generator does not do reliably. We "
  "have no judgement from a signer of how understandable these motions are; the back-translation score above is the "
  "only evidence, and it says that much of the content is not yet readable.")
H2("Nonfunctional requirements")
P(f"{TAB['nfr']} gives the measurements. Response time was measured from the client, including upload and download. "
  "The text-to-sign figures are 12 sentences of 1 to 22 words; the sign-to-text figures are 47 clips of 0.7 to 7 s.", first=True)
T("nfr", "Nonfunctional measurements",
  ["Requirement", "Measured", "Verdict"],
  [["NFR1 response, text to sign", "median 1.2 s, range 0.8 to 2.0 s", "met"],
   ["NFR1 response, sign to text", "median 0.9 s (1280 x 720 clips) and 1.7 s (longer clips), worst 2.7 s; mean 5.2 s over 110 clips while another job loaded the same GPU", "met; at the limit under load"],
   ["NFR2 nothing to install", "one page of 64.6 kB (20.5 kB compressed), served in 2 ms, no file from another site", "met"],
   ["NFR3 start-up", "one command; page at once; model ready after 17 s", "met"],
   ["NFR4 robustness", "more than 500 requests in an 11 h run: 0 server errors; 3 connections dropped by the client were survived; bad inputs get codes 400, 404, 413, 503", "met"],
   ["NFR5 privacy", "upload deleted when the answer is sent (temp folder empty after 446 uploads); server listens on localhost only", "met"],
   ["NFR6 resources", "5.1 GB of GPU memory", "met"],
   ["NFR8 several users", "4 simultaneous requests all succeed, after 0.8, 2.5, 4.2 and 5.6 s", "partly: queued"]],
  [70, 132, 50])
P("Two findings deserve comment. Response time depends on who else uses the GPU: alone the app answers in one to two "
  "seconds, but a neighbouring training job raised the mean to 5.2 s. Of the time for sign to text, most is pose "
  "detection (0.8 to 1.5 s); the translation itself takes about 0.15 s. Concurrency is serial by design: a single lock "
  "guards the GPU, so the fourth of four simultaneous users waited 5.6 s. This is acceptable for a demonstration and "
  "not for a public service.")
H2("Use by people outside the team")
if INFO.get("outside_users", "").strip():
    for i, para in enumerate(INFO["outside_users"].strip().split("\n\n")):
        P(esc(para), first=i == 0)
else:
    P("No person outside the team has used the product at the time of writing. This is the largest gap in our "
      "evaluation, and we state it plainly: every result above comes from the team and from automated tests. The "
      "consequence is that usability is supported only indirectly, by the acceptance tests and by the rule checks on "
      "the page, and that we have no evidence from a signer about whether the character’s signing is understandable.", first=True)
    P("The protocol for the first outside session is prepared: two tasks per participant, one per use case, with no "
      "instructions beyond the home screen; we record whether each task is completed, the time it takes, and the "
      "participant’s comments, and we ask one signer to write down what the character signs for ten sentences.")

# ------------------------------------------------------------------------------------------------ VI
H1("Quality and Delivery")
H2("What the tests cover")
P(f"The suite has 30 tests in three files ({TAB['tests']}) and runs with one command, " +
  code("python -m unittest discover -s app/tests") + ". All 30 pass in 35 s. The page tests and unit tests need no GPU "
  "and no server, so they run on any developer machine and on a fresh clone; the acceptance tests are skipped when no "
  "server answers.", first=True)
T("tests", "Automated tests",
  ["File", "No.", "Covers"],
  [["test_page.py", "8", "every element the script uses exists; identifiers unique; every label translated in both languages; three screens and tabs; controls of each use case; nothing loaded from other sites; only documented endpoints called; script parses"],
   ["test_server_unit.py", "13", "smoothing; character animation shape, rest pose and fixed shoulder width; keypoint layout; HTTP routes, no-cache and compression; install files; path traversal gives 404; empty body 400; oversized upload 413 before it is read; 503 while the model loads"],
   ["test_acceptance.py", "9", f"both use cases end to end ({TAB['at']})"]],
  [80, 18, 154], center=(1,))
P("The tests are layered by what they need. Page tests read the HTML file as text and enforce rules that are easy to "
  "break in a single-file front end, for example that a label added in one language exists in the other. Unit tests "
  "import the server module without a GPU and exercise its pure functions and its HTTP layer in the state a user "
  "meets during the first seconds, when the model is still loading. Acceptance tests need the live server.")
P("Not covered by automated tests: the browser features that need hardware (camera, microphone, loudspeaker), the "
  "drawing of the character, and the layout at different window sizes. These are checked by hand. The first run of the "
  "suite had two failures, and both were mistakes in the tests, not in the product: one test fixture used a mirrored "
  "joint order, and one test expected single words where the app correctly returns the phrase “thank you” as one unit.")
H2("What code review found")
P(f"The code of the app was reviewed before delivery by reading each request from the socket to the response, and "
  f"the page from each control to its handler. {TAB['review']} lists the findings: six defects were fixed, two checks "
  "found no defect and were turned into tests or notes, and four findings are open and recorded in the developer "
  "documentation.", first=True)
T("review", "Code review findings",
  ["Finding", "Status"],
  [["An imported metrics library reset the SIGPIPE handler, so a browser closing a connection could kill the server", "fixed; the log shows 3 such events survived"],
   ["The upload button was found by its position in the page, which broke when the layout changed", "fixed: found by identifier; test added"],
   ["The camera kept running after the user left the sign-to-text screen", "fixed: stopped on leaving"],
   ["Check: can a request path reach the file system? No: static files are a fixed table", "no defect; traversal test added"],
   ["Interpreter and model paths were hard-coded for one machine", "fixed: environment variables"],
   ["Generated motion made the character's head change size and tremble", "fixed in the clean-up step; unit tests"],
   ["Comments and documents gave a wrong share of 24 frames/s training clips (94% instead of 86%)", "fixed in code and documents"],
   ["Check: does an upload stay on disk when processing fails? No: it is deleted in a finally block", "no defect"],
   ["The request body is read into memory before it is validated (up to 300 MB)", "open"],
   ["A JSON body that is not an object gives code 500 instead of 400", "open"],
   ["No authentication and no rate limit", "open; server is reachable on localhost only"],
   ["Requests are served one at a time", "open by design"]],
  [168, 84])
H2("Delivery")
P("The product was delivered in steps, each usable on its own: first the two API endpoints with a plain page; then "
  "the character, replacing a bare skeleton; then the app-style interface with a home screen and one screen per "
  "direction, after the single page proved too dense; and last the tests, documents and training script. Because the "
  "page is read from disk on every request, a front-end change is live on reload without restarting the server, which "
  "kept the loop short while the model stayed loaded.", first=True)

# ------------------------------------------------------------------------------------------------ VII
H1("Documentation")
P(f"Three documents are delivered in the repository. {TAB['docs']} maps every delivered use-case path to the section "
  "of the user guide that covers it; no delivered path is missing.", first=True)
B(["<b>README</b> (" + code("app/README.md") + "): requirements, installation, model files, start, opening the page, "
   "training, tests, and what does not work.",
   "<b>User guide</b> (" + code("app/docs/USER_GUIDE.md") + "): written for a user who has never seen the app; steps for "
   "each use case, every control, a problem table, and a privacy note.",
   "<b>Developer documentation</b> (" + code("app/docs/DEVELOPER.md") + "): file layout, architecture and the reasons "
   "for each design decision, the HTTP API with every field and error code, the structure of the front and back end, "
   "a table of common changes and where to make them, how to test, and how to operate the server."])
T("docs", "Use-case paths and the user guide",
  ["Delivered path", "User guide section"],
  [["Record signing with the camera", "Use case 1, 1a"],
   ["Upload a video", "Use case 1, 1b"],
   ["Keypoint overlay, read aloud, camera on and off", "Use case 1, options"],
   ["Type a sentence", "Use case 2, 2a"],
   ["Dictate a sentence", "Use case 2, 2b"],
   ["Pace, pause, speed, character or skeleton", "Use case 2, options"],
   ["Language switch, status, navigation", "Opening the app"],
   ["Errors and their remedies", "Problems"]],
  [150, 102])
P("Could another developer change the code from the developer documentation? Its change table names the function to "
  "edit for ten common tasks, from adding an interface language to serving another checkpoint, and says which test "
  "file to run after each kind of change. The rule that every label must exist in both languages is enforced by a "
  "test, so a forgotten translation fails the suite instead of reaching a user.")

# ------------------------------------------------------------------------------------------------ VIII
H1("Presentation and Demonstration")
P("The presentation tells one story in six slides: two people with no language in common; who uses the app and for "
  "what (a use case diagram); the live demonstration of both use cases; what happened behind the screen (the "
  "architecture of Fig. 1); and what is built and what comes next.", first=True)
P("The demonstration shows the two main use cases working. For sign to text the presenter records or uploads a short "
  "signed sentence and the page shows and speaks the English sentence. For text to sign the presenter dictates a "
  "sentence and the character signs it. Each step has a fallback, so that a failing camera or microphone does not stop "
  "the demonstration: 24 sample clips whose translation is known to be word for word (AT06) are ready for upload, and "
  "the sentence can be typed instead of dictated.")

# ------------------------------------------------------------------------------------------------ IX
H1("Threats to Validity")
B(["<b>Selected examples.</b> The 24 clips of AT06 and the exact rows of " + TAB["ex"] + " were chosen because they "
   "work. They show that the path works, not how often. The rates are in " + TAB["probe"] + " and the benchmark.",
   "<b>Training clips.</b> Two of the three probe sets come from the training data. Results on them overstate what a "
   "new signer will get; the test-set row is the honest estimate, and it is low.",
   "<b>One signer style.</b> How2Sign was recorded in a studio and OpenASL comes from online video. A webcam at a "
   "desk, with other lighting and framing, was not measured.",
   "<b>Automatic metrics.</b> BLEU and word F1 reward shared words, not shared meaning; a fluent wrong sentence can "
   "score above zero and a correct paraphrase below one.",
   "<b>Shared hardware.</b> Timings were taken on a GPU that other jobs use, so they vary with the load."])

# ------------------------------------------------------------------------------------------------ X
H1("Limitations and Future Work")
B(["<b>Accuracy on unseen signing</b> is the main limitation (Sections V-C and V-D). It needs a better model and more "
   "data, not more engineering in the app. In the meantime the page could show a confidence hint, so that a fluent "
   "but doubtful sentence is marked as such.",
   "<b>No outside users yet</b> (Section V-G); the first session with signers is the next step.",
   "<b>One request at a time.</b> One process per GPU behind a reverse proxy would serve several users.",
   "<b>Not installed on a second machine</b> from the README (Section IV-A).",
   "<b>One language pair</b>, ASL and English, and a 2-D character with a reduced face; fingerspelling of names is "
   "not generated reliably.",
   "<b>No https and no accounts</b>; the server is reached through an SSH tunnel."])

# ------------------------------------------------------------------------------------------------ XI
H1("Conclusion")
tail = (" The evaluation itself has one gap we could not close in time: nobody outside the team has used the product yet."
        if not INFO.get("outside_users", "").strip() else "")
P("The product delivers both of its use cases through one web page and one server command, answers in one to three "
  "seconds, survives bad input, and is covered by 30 passing tests and three documents. It meets 14 of its 16 "
  "requirements fully and two partly. The two partial ones are honest limits: translation of unseen signing is "
  "unreliable, as the benchmark, the examples and the probe all show, and users are served one at a time." + tail, first=True)

H1("References", numbered=False)
for i, r in enumerate([
    "Z. Li, W. Zhou, W. Zhao, K. Wu, H. Hu, and H. Li, “Uni-Sign: Toward unified sign language understanding at scale,” in <i>Proc. Int. Conf. Learn. Representations (ICLR)</i>, 2025.",
    "A. Duarte <i>et al.</i>, “How2Sign: A large-scale multimodal dataset for continuous American Sign Language,” in <i>Proc. IEEE/CVF Conf. Comput. Vis. Pattern Recognit. (CVPR)</i>, 2021.",
    "B. Shi, D. Brentari, G. Shakhnarovich, and K. Livescu, “Open-domain sign language translation learned from online video,” in <i>Proc. Conf. Empirical Methods Natural Lang. Process. (EMNLP)</i>, 2022.",
    "T. Jiang <i>et al.</i>, “RTMPose: Real-time multi-person pose estimation based on MMPose,” arXiv:2303.07399, 2023.",
    "L. Xue <i>et al.</i>, “mT5: A massively multilingual pre-trained text-to-text transformer,” in <i>Proc. Conf. North Amer. Chapter Assoc. Comput. Linguistics (NAACL)</i>, 2021.",
    "K. Papineni, S. Roukos, T. Ward, and W.-J. Zhu, “BLEU: A method for automatic evaluation of machine translation,” in <i>Proc. Annu. Meeting Assoc. Comput. Linguistics (ACL)</i>, 2002.",
    "W3C Community Group, “Web Speech API,” draft community group report. [Online]. Available: https://webaudio.github.io/web-speech-api/"], 1):
    S.append(Paragraph(f"[{i}] {r}", ref))

# ------------------------------------------------------------------------------------------------ layout
TH = 1.95 * inch                                                         # height of the title block on page 1
colh = H - TM - BM
ZERO = dict(leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0)


def float_height(page):
    return sum(f.wrapOn(SCRATCH, FULL, colh)[1] for f in FLOATS.get(page, [])) + (12 if page in FLOATS else 0)


def draw_floats(canvas, doc):
    y = H - TM
    for f in FLOATS.get(doc.page, []):
        w, h = f.wrapOn(canvas, FULL, colh)
        f.drawOn(canvas, LM + (FULL - w) / 2, y - h)
        y -= h


def columns(top):
    return [Frame(LM, BM, CW, colh - top, **ZERO), Frame(LM + CW + GAP, BM, CW, colh - top, **ZERO)]


templates = [PageTemplate("p1", frames=[Frame(LM, H - TM - TH, FULL, TH, **ZERO)] + columns(TH))]
last = max(FLOATS)
for pg in range(2, last + 1):
    templates.append(PageTemplate(f"p{pg}", frames=columns(float_height(pg)), onPage=draw_floats))
templates.append(PageTemplate("later", frames=columns(0)))
doc = BaseDocTemplate(str(OUT), pagesize=letter, pageTemplates=templates, title=INFO["title"] + " - " + INFO["subtitle"],
                      author=", ".join(INFO["authors"]), subject="P4 report")
doc.build(S)
print("wrote", OUT, "pages:", doc.page)
print("table heights (pt):", HEIGHTS)
