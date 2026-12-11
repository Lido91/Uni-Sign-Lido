// Builds the course presentation as a .pptx: node build.js <out.pptx>
const pptxgen = require("pptxgenjs");
const SKILL = "/home/student/hwu/.claude/skills/synced/2fa9c629-1381-4710-a348-97651fca2a4d_d81bf1d4-3c43-43b4-98b6-bf9af9e27a63/pptx";
const { applyTheme } = require(SKILL + "/scripts/apply_theme.js");
const OUT = process.argv[2];

const THEME = {
  name: "Sign translation", headFontFace: "Arial", bodyFontFace: "Calibri",
  colors: { dk1: "14202B", lt1: "FFFFFF", dk2: "4A5868", lt2: "E6ECF2", accent1: "0D7A74", accent2: "B25600",
            accent3: "CFDDEC", accent4: "51C9BF", accent5: "F0A34C", accent6: "F4F6F8", hlink: "0D7A74", folHlink: "4A5868" },
};
const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE";                       // 13.33 x 7.5 in
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
pres.title = "Sign translation app"; pres.subject = "Software engineering project presentation";
const C = pres.SchemeColor;
const INK = C.text1, MUTED = C.text2, WHITE = C.background1, PALE = C.background2;
const TEAL = C.accent1, ORANGE = C.accent2, BLUE = C.accent3, TEAL_L = C.accent4, ORANGE_L = C.accent5;

// ---------------------------------------------------------------- layouts
pres.defineSlideMaster({ title: "COVER", background: { color: THEME.colors.dk1 }, objects: [
  { placeholder: { options: { name: "title", type: "title", x: 0.7, y: 2.0, w: 9.5, h: 1.3, fontSize: 54, bold: true, color: WHITE, align: "left", valign: "top", margin: 0 }, text: "" } },
  { placeholder: { options: { name: "body", type: "body", x: 0.7, y: 3.45, w: 7.4, h: 1.5, fontSize: 20, color: PALE, align: "left", valign: "top", margin: 0 }, text: "" } },
] });
pres.defineSlideMaster({ title: "STATEMENT", background: { color: THEME.colors.accent1 }, objects: [
  { placeholder: { options: { name: "title", type: "title", x: 0.7, y: 1.75, w: 7.4, h: 2.6, fontSize: 40, bold: true, color: WHITE, align: "left", valign: "top", margin: 0 }, text: "" } },
  { placeholder: { options: { name: "body", type: "body", x: 0.7, y: 4.6, w: 7.2, h: 1.7, fontSize: 20, color: WHITE, align: "left", valign: "top", margin: 0 }, text: "" } },
], slideNumber: { x: 12.2, y: 6.95, w: 0.6, h: 0.3, fontSize: 11, color: WHITE, align: "right" } });
pres.defineSlideMaster({ title: "CONTENT", background: { color: THEME.colors.lt1 }, objects: [
  { placeholder: { options: { name: "title", type: "title", x: 0.6, y: 0.4, w: 12.1, h: 0.85, fontSize: 36, bold: true, color: INK, align: "left", valign: "middle", margin: 0 }, text: "" } },
], slideNumber: { x: 12.2, y: 6.95, w: 0.6, h: 0.3, fontSize: 11, color: MUTED, align: "right" } });

// ---------------------------------------------------------------- helpers
const text = (s, t, o) => s.addText(t, Object.assign({ isTextBox: true, margin: 0, color: INK, valign: "top" }, o));
function line(s, x1, y1, x2, y2, o = {}) {
  s.addShape(pres.ShapeType.line, { x: Math.min(x1, x2), y: Math.min(y1, y2), w: Math.abs(x2 - x1), h: Math.abs(y2 - y1),
    flipH: x2 < x1, flipV: y2 < y1, objectName: o.name || "Line",
    line: { color: o.color || INK, width: o.width || 2, dashType: o.dash || "solid", endArrowType: o.arrow || "none" } });
}
// diagrams were laid out on a 1664 x 700 px grid; map it onto the content area
const X0 = 0.6, Y0 = 1.5, K = 12.13 / 1664;
const px = v => X0 + v * K, py = v => Y0 + v * K, pk = v => v * K;

// ================================================================ 1 cover
pres.addSection({ title: "Why" });
{
  const s = pres.addSlide({ masterName: "COVER", sectionTitle: "Why" });
  text(s, "SOFTWARE ENGINEERING PROJECT", { x: 0.7, y: 1.45, w: 8, h: 0.35, fontSize: 14, bold: true, charSpacing: 2, color: TEAL_L, objectName: "Eyebrow" });
  s.addText("Sign translation app", { placeholder: "title" });
  s.addText("A web app that translates both ways between American Sign Language and English. Sign to the camera and get English back, or say a sentence and watch a character sign it.", { placeholder: "body" });
  text(s, "SIGN → TEXT", { x: 8.9, y: 5.25, w: 3.7, h: 0.3, fontSize: 14, bold: true, charSpacing: 2, color: TEAL_L, objectName: "Direction label 1" });
  line(s, 8.9, 5.7, 12.7, 5.7, { color: TEAL_L, width: 4, arrow: "triangle", name: "Direction arrow 1" });
  text(s, "TEXT → SIGN", { x: 8.9, y: 6.0, w: 3.7, h: 0.3, fontSize: 14, bold: true, charSpacing: 2, color: ORANGE_L, objectName: "Direction label 2" });
  line(s, 12.7, 6.45, 8.9, 6.45, { color: ORANGE_L, width: 4, arrow: "triangle", name: "Direction arrow 2" });
  text(s, "December 2026", { x: 0.7, y: 6.6, w: 4, h: 0.3, fontSize: 12, color: PALE, objectName: "Date" });
  s.addNotes("Hi everyone. Our project is a sign translation app.\n\nIt is a web app that translates in both directions between American Sign Language and English.\n\nIn the next few minutes I will show you the problem we wanted to solve, a live demo of the two main use cases, and how the system works behind the screen.");
}

// ================================================================ 2 problem
{
  const s = pres.addSlide({ masterName: "STATEMENT", sectionTitle: "Why" });
  text(s, "THE PROBLEM", { x: 0.7, y: 1.2, w: 6, h: 0.35, fontSize: 14, bold: true, charSpacing: 2, color: WHITE, objectName: "Eyebrow" });
  s.addText("A signer and a hearing person often have no language in common", { placeholder: "title" });
  s.addText("An interpreter is not always there, and writing notes back and forth is slow. We wanted each person to use their own language and let software carry it across.", { placeholder: "body" });
  const who = (y, label, name) => s.addText(label, { shape: pres.ShapeType.ellipse, x: 9.55, y, w: 2.3, h: 1.6, fill: { color: WHITE }, line: { color: WHITE, width: 1 },
    fontSize: 18, bold: true, color: INK, align: "center", valign: "middle", margin: 4, isTextBox: true, objectName: name });
  who(1.3, "Signer", "Signer"); who(4.6, "Hearing person", "Hearing person");
  line(s, 10.7, 2.95, 10.7, 3.45, { color: WHITE, width: 3, dash: "dash", name: "Gap line top" });
  text(s, "?", { x: 10.2, y: 3.42, w: 1.0, h: 0.66, fontSize: 36, bold: true, color: WHITE, align: "center", valign: "middle", objectName: "Question mark" });
  line(s, 10.7, 4.05, 10.7, 4.55, { color: WHITE, width: 3, dash: "dash", name: "Gap line bottom" });
  s.addNotes("Imagine a deaf customer walking into a shop, or a deaf student working with a hearing classmate.\n\nOne of them signs. The other one speaks. Neither understands the other.\n\nAn interpreter is not always available, and writing notes back and forth is slow.\n\nSo our goal was simple: let each person use their own language, and let software carry the message across.");
}

// ================================================================ 3 use case diagram
pres.addSection({ title: "What" });
{
  const s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "What" });
  s.addText("Who uses it, and for what", { placeholder: "title" });
  s.addShape(pres.ShapeType.rect, { x: px(300), y: py(2), w: pk(1362), h: pk(696), fill: { color: PALE }, line: { color: INK, width: 1.5 }, objectName: "System boundary" });
  text(s, "Sign translation app", { x: px(324), y: py(14), w: 3.2, h: 0.3, fontSize: 13, bold: true, objectName: "System name" });
  const actor = (top, label) => {
    const cx = 110;
    s.addShape(pres.ShapeType.ellipse, { x: px(cx - 24), y: py(top), w: pk(48), h: pk(48), fill: { color: WHITE }, line: { color: INK, width: 2.5 }, objectName: label + " head" });
    line(s, px(cx), py(top + 48), px(cx), py(top + 124), { width: 2.5, name: label + " body" });
    line(s, px(cx - 40), py(top + 74), px(cx + 40), py(top + 74), { width: 2.5, name: label + " arms" });
    line(s, px(cx), py(top + 124), px(cx - 30), py(top + 184), { width: 2.5, name: label + " leg 1" });
    line(s, px(cx), py(top + 124), px(cx + 30), py(top + 184), { width: 2.5, name: label + " leg 2" });
    text(s, label, { x: px(0), y: py(top + 194), w: pk(220), h: 0.3, fontSize: 14, bold: true, align: "center", objectName: label });
  };
  actor(96, "Signer"); actor(396, "Hearing user");
  line(s, px(170), py(170), px(390), py(170), { width: 2, name: "Association 1" });
  line(s, px(170), py(470), px(390), py(470), { width: 2, name: "Association 2" });
  const dep = (x1, y1, x2, y2, n) => line(s, px(x1), py(y1), px(x2), py(y2), { width: 1.75, dash: "dash", arrow: "arrow", name: n });
  dep(836, 146, 1100, 90, "Include 1"); dep(836, 194, 1100, 250, "Include 2"); dep(850, 470, 1100, 470, "Include 3"); dep(1100, 625, 829, 500, "Extend 1");
  const uc = (cx, cy, rx, ry, col, label) => s.addText(label, { shape: pres.ShapeType.ellipse, x: px(cx - rx), y: py(cy - ry), w: pk(2 * rx), h: pk(2 * ry),
    fill: { color: WHITE }, line: { color: col, width: 2.25 }, fontSize: 13, bold: true, color: INK, align: "center", valign: "middle", margin: 2, isTextBox: true, objectName: "Use case: " + label.replace("\n", " ") });
  uc(620, 170, 230, 70, TEAL, "Translate signing\nto English"); uc(1330, 90, 230, 60, TEAL, "Record or upload\na video"); uc(1330, 250, 230, 60, TEAL, "Read the translation\naloud");
  uc(620, 470, 230, 70, ORANGE, "Generate signing\nfrom a sentence"); uc(1330, 470, 230, 60, ORANGE, "Play the signing\ncharacter"); uc(1330, 625, 230, 58, ORANGE, "Dictate the sentence\nby voice");
  const rel = (x, y, t) => text(s, t, { x: px(x), y: py(y), w: pk(160), h: 0.25, fontSize: 12, color: MUTED, align: "center", objectName: t });
  rel(890, 58, "«include»"); rel(890, 250, "«include»"); rel(890, 430, "«include»"); rel(770, 562, "«extend»");
  s.addNotes("This use case diagram shows who uses the app, and for what.\n\nThere are two actors.\n\nThe first is a signer. Their goal is to translate signing into English. That includes recording or uploading a video, and having the translation read aloud.\n\nThe second actor is a hearing user. Their goal is to generate signing from a sentence. That includes playing a signing character on the screen.\n\nThey can also dictate the sentence by voice instead of typing it. That is the \"extend\" arrow at the bottom.\n\nNow let me show you both use cases working.");
}

// ================================================================ 4 live demo
{
  const s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "What" });
  s.addText("Live demo: both use cases", { placeholder: "title" });
  const card = (x, n, col, tag, title, body) => {
    s.addShape(pres.ShapeType.roundRect, { x, y: 1.6, w: 5.9, h: 3.9, rectRadius: 0.12, fill: { color: PALE }, line: { color: PALE, width: 0.75 }, objectName: "Demo " + n + " card" });
    s.addText(String(n), { shape: pres.ShapeType.ellipse, x: x + 0.4, y: 1.95, w: 0.8, h: 0.8, fill: { color: col }, line: { color: col, width: 0.75 }, fontSize: 28, bold: true, color: WHITE, align: "center", valign: "middle", margin: 0, isTextBox: true, objectName: "Demo " + n + " number" });
    text(s, tag, { x: x + 1.4, y: 2.2, w: 4.2, h: 0.3, fontSize: 14, bold: true, charSpacing: 2, color: col, objectName: "Demo " + n + " direction" });
    text(s, title, { x: x + 0.4, y: 3.0, w: 5.1, h: 0.9, fontSize: 26, bold: true, objectName: "Demo " + n + " title" });
    text(s, body, { x: x + 0.4, y: 4.0, w: 5.1, h: 1.2, fontSize: 18, color: MUTED, objectName: "Demo " + n + " what to watch" });
  };
  card(0.6, 1, TEAL, "SIGN → TEXT", "A signer signs to the camera", "Watch for the English sentence appearing on the page, and the page reading it aloud.");
  card(6.83, 2, ORANGE, "TEXT → SIGN", "A hearing user says a sentence", "Watch for the spoken words turning into text, and the character signing them back.");
  text(s, "Both run live in a browser tab, against our own server.", { x: 0.6, y: 5.85, w: 12.1, h: 0.4, fontSize: 18, color: MUTED, objectName: "Demo note" });
  s.addNotes("[SWITCH TO THE BROWSER]\n\nDemo one: sign to text.\n\nI press Record, I sign a short sentence, and I press Stop.\n\n[WAIT ABOUT 3 SECONDS]\n\nThe page shows the English sentence, and it reads it aloud.\n\nDemo two: text to sign.\n\nI press the microphone and say: \"Thank you for watching.\"\n\nThe words appear as text, and the character signs the sentence.\n\n[IF THE CAMERA FAILS: upload the prepared video clip. IF THE MICROPHONE FAILS: type the sentence.]\n\n[SWITCH BACK TO THE SLIDES]");
}

// ================================================================ 5 architecture
pres.addSection({ title: "How" });
{
  const s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "How" });
  s.addText("What happened behind the screen", { placeholder: "title" });
  for (const [x, w, n] of [[1, 289, "Browser lane"], [320, 1054, "Server lane"], [1404, 259, "Disk lane"]])
    s.addShape(pres.ShapeType.rect, { x: px(x), y: py(1), w: pk(w), h: pk(698), fill: { color: PALE }, line: { color: PALE, width: 0.75 }, objectName: n });
  const lane = (x, t, w) => text(s, t, { x: px(x), y: py(14), w: pk(w), h: 0.26, fontSize: 11, bold: true, charSpacing: 1.5, color: MUTED, objectName: t });
  lane(16, "BROWSER", 260); lane(336, "SERVER PROCESS", 500); lane(1420, "DISK", 230);
  const box = (x, y, w, h, title, sub, fill) => s.addText(
    sub ? [{ text: title, options: { bold: true, fontSize: 12, color: INK, breakLine: true } }, { text: sub, options: { fontSize: 11, color: MUTED } }]
        : [{ text: title, options: { bold: true, fontSize: 12, color: INK } }],
    { shape: pres.ShapeType.rect, x: px(x), y: py(y), w: pk(w), h: pk(h), fill: { color: fill || WHITE }, line: { color: INK, width: 1.25 },
      align: "center", valign: "middle", margin: 2, isTextBox: true, objectName: title });
  // the tall HTTP box first, so the labels on it sit above
  s.addShape(pres.ShapeType.rect, { x: px(336), y: py(60), w: pk(210), h: pk(624), fill: { color: WHITE }, line: { color: INK, width: 1.25 }, objectName: "HTTP layer box" });
  const tag = (x, y, w, t, col, align) => text(s, t, { x: px(x), y: py(y), w: pk(w), h: pk(30), fontSize: 12, bold: true, color: col || INK, align: align || "center", valign: "middle", objectName: t });
  tag(336, 180, 210, "HTTP layer"); tag(336, 100, 210, "sign2text", TEAL); tag(336, 470, 210, "text2sign", ORANGE);
  box(16, 70, 258, 90, "Camera / upload", "records video"); box(16, 250, 258, 90, "Translation", "shown, read aloud");
  box(16, 440, 258, 90, "Text or voice", "speech to text"); box(16, 590, 258, 90, "Character", "2D animation");
  box(570, 70, 240, 90, "Pose detector", "133 keypoints"); box(860, 70, 240, 90, "Sign encoder", "pose → features", BLUE);
  box(700, 250, 340, 90, "Shared language model", "decoder ← encoder", BLUE);
  box(570, 440, 210, 90, "Sign lookup", "word clips"); box(830, 440, 240, 90, "Sign generator", "sentence → motion", BLUE);
  box(1110, 440, 248, 90, "Pose decoder", "69 keypoints", BLUE); box(930, 590, 428, 90, "Motion smoothing", "character view only");
  box(1420, 70, 228, 60, "Pose detector"); box(1420, 150, 228, 60, "Model weights", null, BLUE); box(1420, 230, 228, 60, "Tokenizer");
  box(1420, 310, 228, 60, "Clip library"); box(1420, 390, 228, 60, "Pose decoder");
  text(s, "Loaded once, when the server starts", { x: px(1420), y: py(470), w: pk(228), h: 0.5, fontSize: 11, color: MUTED, objectName: "Disk note" });
  text(s, "Blue boxes are parts of one model", { x: px(1124), y: py(82), w: pk(234), h: 0.5, fontSize: 11, color: MUTED, objectName: "Legend" });
  const arr = (col, n, x1, y1, x2, y2, head) => line(s, px(x1), py(y1), px(x2), py(y2), { color: col, width: 2.25, arrow: head === false ? "none" : "triangle", name: n });
  arr(TEAL, "Video to server", 274, 115, 336, 115); arr(TEAL, "To pose detector", 546, 115, 570, 115); arr(TEAL, "To sign encoder", 810, 115, 860, 115);
  arr(TEAL, "Pose features", 960, 160, 960, 250); arr(TEAL, "English out", 700, 295, 546, 295); arr(TEAL, "English to browser", 336, 295, 274, 295);
  arr(ORANGE, "Sentence to server", 274, 485, 336, 485); arr(ORANGE, "To sign lookup", 546, 485, 570, 485);
  arr(ORANGE, "Sentence across", 546, 390, 900, 390, false); arr(ORANGE, "Sentence into model", 900, 390, 900, 340);
  arr(ORANGE, "Text features", 1000, 340, 1000, 440); arr(ORANGE, "Clips to generator", 780, 485, 830, 485); arr(ORANGE, "To pose decoder", 1070, 485, 1110, 485);
  arr(ORANGE, "To smoothing", 1234, 530, 1234, 590); arr(ORANGE, "Animation out", 930, 635, 546, 635); arr(ORANGE, "Animation to browser", 336, 635, 274, 635);
  tag(972, 185, 200, "pose features", TEAL, "left"); tag(556, 255, 134, "English", TEAL); tag(560, 350, 300, "sentence", ORANGE);
  tag(1012, 375, 200, "text features", ORANGE, "left"); tag(580, 595, 330, "keypoints + animation", ORANGE);
  s.addNotes("So, what happened behind the screen?\n\nThe system has three parts: the browser on the left, one server process in the middle, and the model files on disk on the right.\n\nFollow the teal arrows for the first demo. The browser sent the video to the server. A pose detector found the body and hand keypoints in every frame. A sign encoder and a language model turned those keypoints into an English sentence. The sentence went back to the browser, and the browser read it aloud.\n\nNow the orange arrows, for the second demo. The browser sent the sentence to the server. The server looked up clips of signs it already knows, and the same language model read the sentence. A sign generator and a pose decoder produced the motion. We smoothed it, and sent it back to drive the character.\n\nTwo design points. First, all the heavy computing is on the server, so the page opens instantly and the user installs nothing. Second, both directions share one model, so we run one server process, not two.");
}

// ================================================================ 6 built / next
pres.addSection({ title: "Close" });
{
  const s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Close" });
  s.addText("Where it stands, and what comes next", { placeholder: "title" });
  const col = (x, c, head, items, n) => {
    s.addShape(pres.ShapeType.roundRect, { x, y: 1.6, w: 5.9, h: 4.2, rectRadius: 0.12, fill: { color: PALE }, line: { color: PALE, width: 0.75 }, objectName: head + " card" });
    text(s, head, { x: x + 0.45, y: 1.95, w: 5, h: 0.6, fontSize: 28, bold: true, objectName: head });
    items.forEach((t, i) => {
      const y = 2.85 + i * 0.95;
      s.addShape(pres.ShapeType.ellipse, { x: x + 0.45, y: y + 0.07, w: 0.26, h: 0.26, fill: { color: c }, line: { color: c, width: 0.75 }, objectName: head + " marker " + (i + 1) });
      text(s, t, { x: x + 0.95, y, w: 4.6, h: 0.8, fontSize: 18, objectName: head + " item " + (i + 1) });
    });
  };
  col(0.6, TEAL, "Built", ["Both use cases, end to end, in one web page", "One command starts the server; users install nothing", "Translation in the app matches the model’s quality outside it"]);
  col(6.83, ORANGE, "Next", ["Try it with signers and collect their feedback", "Serve several users at the same time", "Move from a 2D character to a 3D one"]);
  text(s, "Today the app covers English and American Sign Language, one user at a time.", { x: 0.6, y: 6.1, w: 12.1, h: 0.4, fontSize: 16, color: MUTED, objectName: "Scope note" });
  s.addNotes("To wrap up.\n\nWhat we built: both use cases work end to end in a single web page. The server starts with one command, and users install nothing. And the translation quality inside the app matches the quality of the model outside it.\n\nWhat comes next: try it with real signers and collect their feedback, support several users at the same time, and move from a 2D character to a 3D one.\n\nToday the app covers English and American Sign Language, for one user at a time.\n\nWe started with two people who had no language in common. With this app, each of them can use their own.\n\nThank you. We are happy to take questions.");
}

(async () => { await pres.writeFile({ fileName: OUT }); await applyTheme(OUT, THEME); console.log("wrote", OUT); })().catch(e => { console.error(e); process.exit(1); });
