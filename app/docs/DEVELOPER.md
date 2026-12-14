# Developer documentation — Sign ⇄ Text

For someone who has to change the app. User-facing behaviour: [USER_GUIDE.md](USER_GUIDE.md). Setup, deployment
and training: [README.md](../../README.md).

## 1. Layout

```
app/
  server.py              the whole back end: HTTP server, pose extraction, model wrapper, motion clean-up (590 lines)
  index.html             the whole front end: markup, styles and script in one file, no framework, no build step
  run.sh                 start script: library paths, GPU, port
  train_bidirectional.sh training and scoring of the model the app serves
  static/                manifest, icons and service worker for "install as an app"
  tests/                 unit, page and acceptance tests (python -m unittest discover -s app/tests -v)
  docs/                  this file and the user guide
  demo_videos/           sample clips with their expected translations (dataset clips, not in git)
```

Code the server imports from the repository root (the research code base the model comes from):

| Module | Used for |
|---|---|
| `models_unified_moma.py`, `models_unified_rag.py` | the bidirectional model: `slt_forward` / `generate` (sign → text), `generate_pose` (text → sign), the clip bank |
| `shubert_port.py` | turns keypoints into the model's input streams |
| `back_translation_eval.py` | argument parser that builds the model exactly as at evaluation time |
| `diffusion_gen/`, `diffusion_head.py` | sampler of the generation head |
| `demo/pose_extraction_batched.py`, `demo/rtmlib-main/` | RTMPose whole-body keypoint detector (ONNX Runtime) |

## 2. Architecture

Three parts: the browser, one server process, model files on disk. All heavy computing is on the server.

```
Browser (index.html)                    Server (server.py)                            Disk
────────────────────                    ──────────────────                            ────
camera → MediaRecorder ── POST video ─► Handler.do_POST                               checkpoint_24.pth
                                          └ Engine.sign2text                          rag_bank/
                                              PoseExtractor.video   (RTMPose)         pose VAE
                                              Engine.translate_keypoints (model)      mt5-base/
show sentence, speechSynthesis ◄─ JSON ──     text + keypoint overlay
mic → SpeechRecognition → text
textarea ──────────────── POST JSON ──► Engine.text2sign
                                              Engine.retrieval      (clip bank lookup)
                                              model.generate_pose   (generation head + pose decoder)
                                              polish_motion         (smoothing, rest pose)
draw character on <canvas> ◄── JSON ───       joints + animation
poll every 2 s / 15 s ───── GET ──────► /api/health
```

Design decisions and their reasons:

- **Standard-library HTTP server** (`ThreadingHTTPServer`): two endpoints do not justify a framework, and
  nothing has to be installed into the research environment.
- **One process, one model, one `GPU_LOCK`**: both directions share one checkpoint, so memory is paid once.
  The lock makes requests run one after another on the GPU; threads only keep the page and `/api/health`
  responsive while a request is being computed.
- **The model loads in a background thread** (`load_engine`): the page opens at once and shows the loading
  stage; requests made before the model is ready get `503` with the stage in the message.
- **`index.html` is read from disk on every request** with `Cache-Control: no-store`: a front-end change is live
  on reload, no restart. A change to `server.py` needs a restart (about 20 s).
- **Speech stays in the browser** (Web Speech API): no audio is sent to our server and no speech model is hosted.
- **Static files are a fixed table** (`STATIC_FILES`): a request path never becomes a file path.

## 3. HTTP API

| Method and path | Request | Response |
|---|---|---|
| `GET /` , `/index.html` | – | the page |
| `GET /api/health` | – | `{"ready": bool, "stage": str, "error": str or null, "checkpoint": str, "fps": 24}` |
| `POST /api/text2sign` | JSON `{"text": str, "speed": number = 1.0, "seed": int (optional)}` | see below |
| `POST /api/sign2text?dur=<seconds>` | body = the video file; `Content-Type: video/mp4`, `video/quicktime` or `video/webm` | see below |
| `GET /manifest.webmanifest`, `/sw.js`, `/static/icon-*.png` | – | install files |

`text2sign` response:

```
{"text": "...", "fps": 24, "frames": T, "seconds": 1.2,
 "joints": [T][69][2],              raw generated keypoints: body 9, left hand 21, right hand 21, face 18
 "bbox": [x0, y0, x1, y1],
 "words": [{"word": "thank you", "clip": true, "source": "How2Sign"}, ...],
 "anim": {"joints": [T'][51][2], "head": [T'][7], "S": .., "r": .., "palm": .., "lead": n, "tail": n}}
```

`anim` is what the character is drawn from: `T' = T + lead + tail` frames (a rest pose is blended in before and
after); `head` = centre x, y, roll, yaw, pitch, mouth opening, mouth half-width.

`sign2text` response:

```
{"text": "...", "frames": T, "video_seconds": 2.7, "size": [W, H],
 "left_hand": 0.97, "right_hand": 1.0, "body": 1.0,       share of frames in which the part was detected
 "pose_seconds": 0.8, "translate_seconds": 0.14, "model_frames": n,
 "overlay_fps": 24, "overlay": [T][69][3]}                x / W, y / H, confidence, for the keypoint overlay
```

Errors are JSON `{"error": "..."}`:

| Code | When |
|---|---|
| 400 | empty body; text empty or longer than 60 words; body is not JSON; the video cannot be opened or has fewer than 4 frames |
| 404 | unknown path |
| 413 | body larger than 300 MB (`MAX_UPLOAD`); refused before it is read |
| 500 | unexpected error; the traceback is in the server log |
| 503 | the model is still loading, or failed to load |

## 4. Front end (`index.html`)

One file, three parts: `<style>`, markup, `<script>`. No dependencies.

- **Screens.** `<section class="screen" id="screen-home|s2t|t2s">`; `show(name)` makes one active and follows the
  address hash (`#home`, `#s2t`, `#t2s`). Leaving the sign → text screen calls `leaveS2T()`, which stops the camera
  and drops a recording in progress. Each direction's screen sets its own `--accent` colour.
- **Text.** Every visible string is in the `I18N` table (`zh` and `en`). Markup refers to a key with
  `data-i18n="key"`; script uses `t("key")`. `tests/test_page.py` fails if a key is missing in either language.
- **State → UI.** `syncUI()` is the only place that enables, disables and relabels controls from the state
  objects (`server`, `cam`, `player`, `listening`). After changing state, call `syncUI()`.
- **Sign → text.** `toggleCam()` (getUserMedia), `startRec()` (MediaRecorder), `sendVideo(blob, type, seconds)`
  (POST), `renderOverlay()` (draws the returned keypoints in step with the video).
- **Text → sign.** `generate()` (POST), `setClip(data)`, `renderAvatar()` (animation loop; Catmull-Rom
  interpolation between the 24 fps frames), `drawCharacter()` / `drawSkeleton()`.
- **Speech.** `SpeechRecognition` for dictation, `speechSynthesis` in `speak()`.

## 5. Back end (`server.py`)

| Part | Lines | Role |
|---|---|---|
| constants | top | paths (`SIGN_APP_MODELS`, or `SIGN_APP_OUT` + `SIGN_APP_VAE`), `FPS`, limits (`MAX_SECONDS`, `MAX_UPLOAD`, `MAX_WORDS`) |
| `PoseExtractor` | ~65 | decodes the video, resamples it to 24 fps, runs person detection once and RTMPose in batches of 32 |
| `polish_motion` | ~180 | generated keypoints → character animation: fixed shoulder width and head size, adaptive smoothing, rest pose |
| `Engine` | ~280 | builds the model; `retrieval`, `text2sign`, `translate_keypoints`, `sign2text` |
| `Handler` | ~495 | routes, limits, error codes |
| `main` | end | arguments, server, background loading |

## 6. How to change things

| Task | Where |
|---|---|
| Change wording or add an interface language | `I18N` in `index.html`: add the key to every language block |
| Add a screen | a `<section class="screen" id="screen-x">`, a `.tab` with `data-go="x"`, and `"x"` in `SCREENS` |
| Change colours | `:root` variables at the top of `<style>` |
| Change the character's look | `drawCharacter`, `drawHead`, `drawHand` in `index.html` |
| Change smoothing or the rest pose | `polish_motion` in `server.py` (covered by `MotionTest`) |
| Add an API endpoint | a branch in `Handler.do_POST` / `do_GET`, a method on `Engine`; take `GPU_LOCK` around GPU work; raise `ValueError` for bad input (it becomes a 400) |
| Serve another checkpoint | `bash app/run.sh --checkpoint <file>`; it must be a bidirectional checkpoint of `train_unified.py` (the server refuses others at load time with the missing keys) |
| Change limits | `MAX_SECONDS`, `MAX_UPLOAD`, `MAX_WORDS` at the top of `server.py` |
| Serve more than one user at a time | start one process per GPU on different ports and put a reverse proxy in front; one process cannot run two requests at once |
| Expose it beyond localhost | put an https reverse proxy in front (browsers refuse camera and microphone on plain http) and add authentication; do not just set `HOST=0.0.0.0` |

## 7. Testing

```bash
python -m unittest discover -s app/tests -v            # everything
python -m unittest app/tests/test_page.py -v           # after a front-end change (1 s, no server)
python -m unittest app/tests/test_server_unit.py -v    # after a server change (no GPU)
python -m unittest app/tests/test_acceptance.py -v     # against the running server
```

Add a test with every change: a page rule in `test_page.py`, a pure function or HTTP rule in
`test_server_unit.py`, a user-visible behaviour in `test_acceptance.py` (name it `test_ATnn_...`).

Not covered by automated tests, check by hand in a browser after a front-end change: camera recording,
dictation, read-aloud, and the look of the page at phone and desktop width.

## 8. Operations

- Log: the server prints one line per request (`text2sign 44 frames in 0.8 s: '...'`) and tracebacks of 500s.
- Health: `curl http://127.0.0.1:7860/api/health`.
- Restart: stop the Python process by its PID, then start `app/run.sh` again. The model is ready in 17–25 s.
- GPU memory: about 5.1 GB. If the GPU is full at start, `/api/health` reports `stage: failed` with the error.
- Known review findings that are still open: a request body is read into memory before it is checked (up to
  300 MB per upload); a JSON body that is not an object gives 500 instead of 400; no rate limiting.
