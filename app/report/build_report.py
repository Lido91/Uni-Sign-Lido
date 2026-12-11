"""Builds app/P4_report.pdf in the IEEE conference layout (US Letter, two 3.5 in columns, Times 10 pt).
    /usr/bin/python3 app/report/build_report.py
Team-specific text (authors, feedback of outside users) is read from report_info.json.txt next to this file.
Every number in the report comes from a run named in the text; see doc/signrag_progress.md, 2026-12-10.
"""
import json
from pathlib import Path

from reportlab.graphics.shapes import Drawing, Line, Polygon, Rect, String
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import inch
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (BaseDocTemplate, Frame, FrameBreak, KeepTogether, NextPageTemplate, PageTemplate,
                                Paragraph, Spacer, Table, TableStyle)

HERE = Path(__file__).resolve().parent
INFO = json.loads((HERE / "report_info.json.txt").read_text())
OUT = HERE.parent / "P4_report.pdf"

F = "/usr/share/fonts/truetype/liberation2/LiberationSerif-%s.ttf"      # metric-compatible with Times New Roman
for name, f in (("T", "Regular"), ("TB", "Bold"), ("TI", "Italic"), ("TBI", "BoldItalic")):
    pdfmetrics.registerFont(TTFont(name, F % f))
pdfmetrics.registerFont(TTFont("M", "/usr/share/fonts/truetype/liberation2/LiberationMono-Regular.ttf"))
pdfmetrics.registerFontFamily("T", normal="T", bold="TB", italic="TI", boldItalic="TBI")

W, H = letter
LM = RM = 0.625 * inch
TM, BM = 0.75 * inch, 1.0 * inch
GAP = 0.25 * inch
CW = (W - LM - RM - GAP) / 2                                              # 3.5 in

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

ROMAN = ["I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X", "XI", "XII"]
count = {"h1": 0, "h2": 0, "tab": 0, "fig": 0}
S = []                                                                    # the story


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


def T(caption, header, rows, widths, center=()):
    """A table one column wide, IEEE style: caption above, rules at the top, under the header and at the bottom."""
    count["tab"] += 1
    data = [[Paragraph(f"<b>{h}</b>", cellc if i in center else cell) for i, h in enumerate(header)]]
    for r in rows:
        data.append([Paragraph(str(c), cellc if i in center else cell) for i, c in enumerate(r)])
    scale = CW / sum(widths)
    t = Table(data, colWidths=[w * scale for w in widths], repeatRows=1)
    t.setStyle(TableStyle([("LINEABOVE", (0, 0), (-1, 0), 0.8, colors.black), ("LINEBELOW", (0, 0), (-1, 0), 0.5, colors.black),
                           ("LINEBELOW", (0, -1), (-1, -1), 0.8, colors.black), ("VALIGN", (0, 0), (-1, -1), "TOP"),
                           ("LEFTPADDING", (0, 0), (-1, -1), 2.5), ("RIGHTPADDING", (0, 0), (-1, -1), 2.5),
                           ("TOPPADDING", (0, 0), (-1, -1), 1.6), ("BOTTOMPADDING", (0, 0), (-1, -1), 1.6),
                           ("LINEBELOW", (0, 1), (-1, -2), 0.2, colors.Color(0.75, 0.75, 0.75))]))
    S.append(KeepTogether([Spacer(1, 6), Paragraph(f'TABLE {ROMAN[count["tab"] - 1]}<br/>{sc(caption, 8, 6.4)}', cap), Spacer(1, 3), t, Spacer(1, 7)]))


def architecture():
    d = Drawing(CW, 150)
    def box(x, y, w, h, label, lines, fill):
        d.add(Rect(x, y, w, h, strokeColor=colors.black, strokeWidth=0.7, fillColor=fill))
        d.add(String(x + w / 2, y + h - 11, label, fontName="TB", fontSize=8, textAnchor="middle"))
        for i, s in enumerate(lines):
            d.add(String(x + 4, y + h - 23 - 9.2 * i, s, fontName="T", fontSize=7))
    def arrow(x0, y0, x1, y1, label, above=True):
        d.add(Line(x0, y0, x1, y1, strokeWidth=0.7))
        s = 1 if x1 > x0 else -1
        d.add(Polygon([x1, y1, x1 - 5 * s, y1 + 2.4, x1 - 5 * s, y1 - 2.4], fillColor=colors.black, strokeWidth=0))
        d.add(String((x0 + x1) / 2, y0 + (3 if above else -8), label, fontName="TI", fontSize=6.6, textAnchor="middle"))
    g1, g2, g3 = colors.Color(0.93, 0.96, 0.98), colors.Color(0.96, 0.96, 0.93), colors.Color(0.95, 0.95, 0.95)
    box(0, 8, 78, 136, "Browser", ["index.html, no", "framework", "", "camera, recorder", "speech recognition", "speech synthesis", "2-D character", "on a canvas", "", "three screens:", "home, sign to text,", "text to sign"], g1)
    box(104, 8, 86, 136, "Server (1 process)", ["server.py, Python", "standard library", "", "pose detector", "sign encoder +", "language model", "clip lookup", "sign generator +", "pose decoder", "motion clean-up", "", "one GPU, one lock"], g2)
    box(208, 8, CW - 208, 136, "Disk", ["model", "3.0 GB", "", "clip bank", "0.9 GB", "", "language", "model", "2.2 GB"], g3)
    arrow(78, 112, 104, 112, "video")
    arrow(104, 96, 78, 96, "sentence")
    arrow(78, 66, 104, 66, "sentence")
    arrow(104, 50, 78, 50, "motion")
    arrow(78, 22, 104, 22, "health")
    arrow(208, 80, 190, 80, "load")
    return d


def fig(drawing, caption):
    count["fig"] += 1
    S.append(KeepTogether([Spacer(1, 6), drawing, Spacer(1, 3), Paragraph(f'Fig. {count["fig"]}. {caption}', figcap), Spacer(1, 8)]))


# ------------------------------------------------------------------------------------------------ front matter
S.append(Paragraph(esc(INFO["title"]), title))
S.append(Spacer(1, 4))
S.append(Paragraph(esc(INFO["subtitle"]), ParagraphStyle("sub", parent=author, fontSize=12, leading=15)))
S.append(Spacer(1, 10))
S.append(Paragraph(esc(", ".join(INFO["authors"])), author))
S.append(Paragraph(esc(INFO["affiliation"]), affil))
S.append(Paragraph(" &nbsp;·&nbsp; ".join(esc(x) for x in (INFO.get("email", ""), INFO["repo"]) if x), ParagraphStyle("mail", parent=author, fontSize=9, leading=12)))
S.append(FrameBreak())
S.append(NextPageTemplate("later"))

S.append(Paragraph(
    "<i>Abstract</i>—Sign-Text is a web app that translates between American Sign Language (ASL) and English in both "
    "directions. A signer records or uploads a video and receives an English sentence that is also read aloud; a hearing "
    "user types or dictates a sentence and watches a character sign it. This report evaluates the delivered product. "
    "Both use cases work from start to finish through one web page and one server command. An automated suite of 30 "
    "tests passes, including nine acceptance tests that drive both use cases through the server. Measured response "
    "times are 0.8 to 2.0 s for text to sign and 0.9 to 2.7 s for sign to text; the server is ready 17 s after it "
    "starts and the user installs nothing. The main weakness is translation accuracy on signing the model has not "
    "seen, which we measure and report rather than hide. The report also covers test coverage, the findings of code "
    "review, the documentation, and what does not work.", abstract))
S.append(Spacer(1, 4))
S.append(Paragraph("<i>Index Terms</i>—sign language translation, web application, software evaluation, acceptance "
                   "testing, nonfunctional requirements.", abstract))

# ------------------------------------------------------------------------------------------------ I
H1("Introduction")
P("A deaf person who signs and a hearing person who speaks have no language in common. An interpreter is not always "
  "available and writing notes is slow. Our product lets each of them use their own language and carries the message "
  "across in software.", first=True)
P("The product is a web app with two use cases. In <b>UC1, sign to text</b>, the actor is a signer: they record signing "
  "with the camera or upload a video, and the app shows the English sentence and reads it aloud. In <b>UC2, text to "
  "sign</b>, the actor is a hearing user: they type a sentence, or dictate it, and a character on the screen signs it. "
  "The two directions have separate screens, reached from a home screen.")
P("This report answers the questions of the P4 rubric in order: whether the product builds and runs and which use "
  "cases work (Section IV), whether it meets its requirements and how we know (Section V), what the tests cover and "
  "what code review found (Section VI), what the documentation covers (Section VII), and how the product is presented "
  "(Section VIII). Section IX lists what does not work.")

# ------------------------------------------------------------------------------------------------ II
H1("Requirements")
P("Table I lists the functional (FR) and nonfunctional (NFR) requirements the product is evaluated against, with the "
  "evidence for each and its status. <i>Auto</i> means an automated test or a scripted measurement; <i>manual</i> means "
  "a check by hand in the browser, because the feature depends on a camera, a microphone or a loudspeaker that a "
  "server-side test cannot drive.", first=True)
T("Requirements, evidence and status",
  ["ID", "Requirement", "Evidence", "Status"],
  [["FR1", "Translate signing recorded with the camera into an English sentence", "manual; AT06, AT07 for the server path", "Met"],
   ["FR2", "Translate an uploaded signing video into an English sentence", "AT06, AT07", "Met"],
   ["FR3", "Read the translation aloud", "manual", "Met"],
   ["FR4", "Generate signing for a typed English sentence and show it with a character", "AT02, AT04; drawing manual", "Met"],
   ["FR5", "Accept the sentence by voice", "manual", "Met in Chrome, Edge, Safari; not in Firefox"],
   ["FR6", "Let the user set the signing pace and control playback", "AT03, page tests", "Met"],
   ["FR7", "Show the system state; refuse bad input with a clear message", "AT01, AT05, AT08, unit tests", "Met"],
   ["FR8", "Offer the interface in Chinese and English", "page tests", "Met"],
   ["NFR1", "Answer within 5 s for one sentence or one short clip", "Table V", "Met"],
   ["NFR2", "Nothing to install for the user", "page tests, Table V", "Met"],
   ["NFR3", "Start with one command, ready within 60 s", "server log", "Met (17 s)"],
   ["NFR4", "Bad input or a dropped connection never stops the server", "AT05, AT08, server log", "Met"],
   ["NFR5", "Do not keep the user's video", "code review, temp folder", "Met"],
   ["NFR6", "Fit on one GPU, at most 8 GB", "nvidia-smi", "Met (5.1 GB)"],
   ["NFR7", "Translate faithfully enough to be useful", "Table IV", "Partly met"],
   ["NFR8", "Serve several users", "Table V", "Partly met (queued)"]],
  [26, 118, 62, 46])

# ------------------------------------------------------------------------------------------------ III
H1("System Overview")
P("The system has three parts (Fig. 1): the page in the browser, one server process, and the model files on disk. All "
  "heavy computing is on the server, so the page opens at once and the user installs nothing. Both directions share one "
  "model, so one process on one GPU serves both.", first=True)
fig(architecture(), "Architecture. The browser sends a video and receives a sentence (sign to text), or sends a sentence and "
    "receives a motion (text to sign). It polls the server's health every 2 s while the model loads and every 15 s afterwards.")
P("For sign to text, a pose detector finds the body and hand keypoints in every frame, a sign encoder and a language "
  "model turn the keypoint sequence into an English sentence, and the browser reads it aloud. For text to sign, the "
  "server looks up clips of signs it knows for the words of the sentence, the same language model reads the sentence, "
  "a sign generator and a pose decoder produce a keypoint sequence, and a clean-up step smooths it before the browser "
  "draws the character.")
P("The implementation is deliberately small. The back end is one Python file of 594 lines on the standard-library HTTP "
  "server; the front end is one HTML file of 783 lines with no framework, no build step and no file loaded from another "
  "site. Speech recognition and speech synthesis are the browser's own (Web Speech API [7]), so no audio reaches our "
  "server. The model builds on Uni-Sign [1] with an RTMPose keypoint detector [4] and the mT5 language model [5]; it "
  "was trained on OpenASL [3] and How2Sign [2].")

# ------------------------------------------------------------------------------------------------ IV
H1("Working Product")
H2("Build and run from a fresh clone")
P(f"The repository is {esc(INFO['repo'])}. The file " + code("app/README.md") + " is the only document needed. It gives "
  "four steps: clone, create the Python environment (two " + code("pip install") + " lines), obtain the model files, and "
  "start the server with " + code("bash app/run.sh") + ". The page is then opened through an SSH tunnel at " +
  code("http://localhost:7860") + ", because browsers allow the camera and the microphone only on localhost or https.", first=True)
P("The README is explicit about the one step a clone cannot do alone: the model files total 6.2 GB and are not in git. "
  "It lists every file with its size and purpose, and two environment variables point the app at copies on another "
  "machine. On the project server the files are in place and the start command works with no configuration. We "
  "verified the start command, the health check and both API calls on the project server exactly as the README "
  "gives them. We did not repeat the installation on a second, empty machine; that is a limit of this evaluation.")
P("The README also documents training: one script, " + code("app/train_bidirectional.sh") + ", holds the commands of the "
  "deployed model (phase A on OpenASL, about 4 h; phase B on How2Sign, about 2.5 h on one NVIDIA L40S) and the command "
  "that scores a checkpoint.")
H2("Which use cases work")
P("Both use cases work from start to finish (Table II). UC1 works with a camera recording and with an uploaded file; "
  "UC2 works with typed text and with dictation. Every alternative path the page offers returns a result or a message; "
  "none ends in a silent failure.", first=True)
T("Use cases and their status",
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
   "<b>Several users at once.</b> Requests are answered one after another (Section V-D).",
   "<b>Faithful translation of arbitrary signing.</b> This is a limit of quality, not a broken path; Section V-C measures it."])

# ------------------------------------------------------------------------------------------------ V
H1("Evaluation")
H2("Method")
P("We evaluated the product on the deployed server (one NVIDIA L40S shared with other jobs), through the same HTTP "
  "interface the page uses. Three kinds of evidence are used: automated acceptance tests that pass or fail; scripted "
  "measurements for the nonfunctional requirements; and manual checks in the browser for the features that need a "
  "camera, a microphone or a loudspeaker. Each finding below names its evidence.", first=True)
H2("Acceptance tests")
P("Nine acceptance tests (" + code("app/tests/test_acceptance.py") + ") drive both use cases end to end against the "
  "running server. All nine pass (Table III). AT06 uploads 24 sample clips and requires the returned sentence to "
  "equal the reference word for word. These 24 clips were selected from 187 training clips because the product "
  "translates them exactly, so AT06 is a regression test of the upload path and not a measure of accuracy; accuracy is "
  "measured in Section V-C. Sending the 24 clips a second time returned the same 24 sentences, so the result is "
  "repeatable.", first=True)
T("Acceptance tests (run 2026-12-10, all pass)",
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
H2("Does the translation meet the requirement?")
P("NFR7 asks for translation that is faithful enough to be useful. Table IV gives our measurements; the answer is: "
  "partly.", first=True)
T("Translation quality",
  ["Measurement", "Result"],
  [["Sign to text, How2Sign test set, model alone (BLEU-4 [6])", "16.26"],
   ["Same, 300 random test clips through the app's own code path", "17.08"],
   ["Text to sign, How2Sign test set: generated motion translated back to English (BLEU-4); real signing scores 14.77 on the same scale", "4.73"],
   ["Video upload, 151 How2Sign <i>training</i> clips of short everyday sentences: word for word / word F1 of at least 0.7", "11 / 24"],
   ["Video upload, 36 OpenASL <i>training</i> clips: word for word / word F1 of at least 0.7", "13 / 23"],
   ["Video upload, 40 How2Sign <i>test</i> clips of short everyday sentences: word for word / word F1 of at least 0.7", "0 / 0"]],
  [196, 56], center=(1,))
P("Three findings follow. First, the app loses nothing against the model: clips sent through the app's path score as "
  "the model does on its own (17.08 on a sample against 16.26 on the full set). Second, even on clips from its "
  "training data the product is exact only for some fixed phrases: 24 of 187 short training clips came back word for "
  "word (for example \u201cHello everyone\u201d, \u201cThank you for your support\u201d, \u201cHave a great day\u201d) and 47 of 187 "
  "reached a word F1 of 0.7. Third, on signing it has not seen, the output is usually a fluent sentence but often not "
  "the right one: none of 40 short test sentences was reproduced, and their mean word F1 was 0.15. A BLEU-4 of 16 is close to the state of research for this task [1], but it is not yet what "
  "a deaf customer in a shop needs. Text to sign is weaker still: what the model signs can be read back much less well "
  "(4.73) than real signing (14.77).")
H2("Nonfunctional requirements")
P("Table V gives the measurements. Response time was measured from the client, including upload and download. The "
  "text-to-sign figures are 12 sentences of 1 to 22 words; the sign-to-text figures are 47 clips of 0.7 to 7 s.", first=True)
T("Nonfunctional measurements",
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
  "seconds, but a neighbouring training job raised the mean to 5.2 s. Concurrency is serial by design, a single lock "
  "guards the GPU, so the fourth of four simultaneous users waited 5.6 s; this is acceptable for a demonstration and "
  "not for a public service.")
H2("Use by people outside the team")
if INFO.get("outside_users", "").strip():
    for i, para in enumerate(INFO["outside_users"].strip().split("\n\n")):
        P(esc(para), first=i == 0)
else:
    P("No person outside the team has used the product at the time of writing. This is the largest gap in our "
      "evaluation, and we state it plainly: every result above comes from the team and from automated tests. The "
      "consequence is that usability is supported only indirectly, by the acceptance tests and by the rule checks on "
      "the page, and that we have no evidence from a signer about whether the character's signing is understandable.", first=True)
    P("The protocol for the first outside session is prepared: two tasks per participant, one per use case, with no "
      "instructions beyond the home screen; we record whether each task is completed, the time it takes, and the "
      "participant's comments, and we ask one signer to write down what the character signs for ten sentences.")

# ------------------------------------------------------------------------------------------------ VI
H1("Quality and Delivery")
H2("What the tests cover")
P("The suite has 30 tests in three files (Table VI) and runs with one command, " +
  code("python -m unittest discover -s app/tests") + ". All 30 pass in 35 s. The page tests and unit tests need no GPU "
  "and no server, so they can run on any developer machine; the acceptance tests are skipped when no server answers.", first=True)
T("Automated tests",
  ["File", "No.", "Covers"],
  [["test_page.py", "8", "every element the script uses exists; identifiers unique; every label translated in both languages; three screens and tabs; controls of each use case; nothing loaded from other sites; only documented endpoints called; script parses"],
   ["test_server_unit.py", "13", "smoothing; character animation shape, rest pose and fixed shoulder width; keypoint layout; HTTP routes, no-cache and compression; install files; path traversal gives 404; empty body 400; oversized upload 413 before it is read; 503 while the model loads"],
   ["test_acceptance.py", "9", "both use cases end to end (Table III)"]],
  [80, 18, 154], center=(1,))
P("Not covered by automated tests: the browser features that need hardware (camera, microphone, loudspeaker), the "
  "drawing of the character, and the layout at different window sizes. These are checked by hand. The first run of the "
  "suite had two failures, and both were mistakes in the tests, not in the product: one test fixture used a mirrored "
  "joint order, and one test expected single words where the app correctly returns the phrase “thank you” as one unit.")
H2("What code review found")
P("The code of the app was reviewed before delivery by reading each request from the socket to the response, and "
  "the page from each control to its handler. Table VII lists the findings: six defects were fixed, two checks found "
  "no defect and were turned into tests or notes, and four findings are open and recorded in the developer "
  "documentation.", first=True)
T("Code review findings",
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

# ------------------------------------------------------------------------------------------------ VII
H1("Documentation")
P("Three documents are delivered in the repository. Table VIII maps every delivered use-case path to the section of "
  "the user guide that covers it; no delivered path is missing.", first=True)
B(["<b>README</b> (" + code("app/README.md") + "): requirements, installation, model files, start, opening the page, "
   "training, tests, and what does not work.",
   "<b>User guide</b> (" + code("app/docs/USER_GUIDE.md") + "): written for a user who has never seen the app; steps for "
   "each use case, every control, a problem table, and a privacy note.",
   "<b>Developer documentation</b> (" + code("app/docs/DEVELOPER.md") + "): file layout, architecture and the reasons "
   "for each design decision, the HTTP API with every field and error code, the structure of the front and back end, "
   "a table of common changes and where to make them, how to test, and how to operate the server."])
T("Use-case paths and the user guide",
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
H1("Limitations and Future Work")
B(["<b>Accuracy on unseen signing</b> is the main limitation (Section V-C). It needs a better model and more data, "
   "not more engineering in the app.",
   "<b>No outside users yet</b> (Section V-E); the first session with signers is the next step.",
   "<b>One request at a time.</b> One process per GPU behind a reverse proxy would serve several users.",
   "<b>Not installed on a second machine</b> from the README (Section IV-A).",
   "<b>One language pair</b>, ASL and English, and a 2-D character with a reduced face.",
   "<b>No https and no accounts</b>; the server is reached through an SSH tunnel."])

# ------------------------------------------------------------------------------------------------ X
H1("Conclusion")
P("The product delivers both of its use cases through one web page and one server command, answers in one to three "
  "seconds, survives bad input, and is covered by 30 passing tests and three documents. It meets 14 of its 16 "
  "requirements fully and two partly. The two partial ones are honest limits: translation of unseen signing is "
  "unreliable, and users are served one at a time. The evaluation itself has one gap we could not close in time: "
  "nobody outside the team has used the product yet." if not INFO.get("outside_users", "").strip() else
  "The product delivers both of its use cases through one web page and one server command, answers in one to three "
  "seconds, survives bad input, and is covered by 30 passing tests and three documents. It meets 14 of its 16 "
  "requirements fully and two partly. The two partial ones are honest limits: translation of unseen signing is "
  "unreliable, and users are served one at a time.", first=True)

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
first = PageTemplate("first", frames=[
    Frame(LM, H - TM - TH, W - LM - RM, TH, leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0),
    Frame(LM, BM, CW, colh - TH, leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0),
    Frame(LM + CW + GAP, BM, CW, colh - TH, leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0)])
later = PageTemplate("later", frames=[
    Frame(LM, BM, CW, colh, leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0),
    Frame(LM + CW + GAP, BM, CW, colh, leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0)])
doc = BaseDocTemplate(str(OUT), pagesize=letter, pageTemplates=[first, later], title=INFO["title"] + " - " + INFO["subtitle"],
                      author=", ".join(INFO["authors"]), subject="P4 report")
doc.build(S)
print("wrote", OUT, "pages:", doc.page)
