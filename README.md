# Sign ⇄ Text — a two-way sign language translation web app

A web app that translates between **American Sign Language (ASL)** and **English** in both directions:

| Use case | What the user does | What the user gets |
|---|---|---|
| **UC1 Sign → Text** | records signing with the camera, or uploads a video | the English sentence, shown and read aloud |
| **UC2 Text → Sign** | types a sentence, or dictates it by voice | a character on screen that signs the sentence |

One server process holds one bidirectional model and serves one web page. Users install nothing: they open the
page in a browser.

The app is built on [Uni-Sign](https://github.com/ZechengLi19/Uni-Sign); its original README is [README_Uni-Sign.md](README_Uni-Sign.md).

```
browser (app/index.html)  ──HTTP──►  app/server.py (one process, one GPU)  ──►  model files on disk
  camera, microphone,                 /api/sign2text   video  → English
  speech, character drawing           /api/text2sign   English → pose sequence
```

Contents: [Deployment](#1-deployment-run-the-app) · [Tests](#2-tests) ·
[Use cases and limits](#3-what-works-and-what-does-not) ·
[User guide](app/docs/USER_GUIDE.md) · [Developer documentation](app/docs/DEVELOPER.md)

---

## 1. Deployment: run the app

### 1.1 Requirements

- Linux, one NVIDIA GPU with 6 GB of free memory (the app uses about 5.1 GB), CUDA 12 driver.
- Conda (Miniconda or Anaconda); 1.2 creates a Python 3.9 environment from `requirements.txt` and the ONNX
  Runtime line.
- About 21 GB of disk: the environment (9.4 GB), the model files (5.5 GB) and their download while it is unpacked.
- A current Chrome, Edge or Safari on the user's computer.

### 1.2 Install

```bash
git clone https://github.com/Lido91/Uni-Sign-Lido.git && cd Uni-Sign-Lido
conda create -n Uni-Sign python=3.9 -y && conda activate Uni-Sign
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu121
# pose detector on the GPU: ONNX Runtime and the CUDA 12 libraries it loads (else it silently runs on the CPU)
pip install onnxruntime-gpu==1.19.2 nvidia-cudnn-cu12==9.1.1.17 nvidia-cublas-cu12==12.9.2.10 \
    nvidia-cuda-runtime-cu12==12.9.79 nvidia-curand-cu12==10.3.2.106 nvidia-cufft-cu12==11.0.2.54 \
    nvidia-nvjitlink-cu12==12.9.86
```

The web server itself uses only the Python standard library; there is no front-end build step and no npm.

### 1.3 Model files

The model files (5.5 GB) are not in git. Download them as one file,
**[sign_app_models.tar](https://drive.google.com/file/d/11cA6UvOK7lpKhDaKQ0wf6N7ehBZaP_Ty/view)** (Google Drive), and unpack it in the
repository root:

```bash
wget -O sign_app_models.tar "https://drive.usercontent.google.com/download?id=11cA6UvOK7lpKhDaKQ0wf6N7ehBZaP_Ty&export=download&confirm=t"
tar xf sign_app_models.tar && rm sign_app_models.tar       # -> ./sign_app_models
```

In a browser: open the link and click *Download* (Google says it cannot scan a file this large: *Download anyway*).
SHA-256 of the file: `69ba47cd2a6872230ba52aa56d09aaf0cf448ae1fc68bef9abe707c3b2d04903`.
The same files one by one: [Drive folder](https://drive.google.com/drive/folders/1TiSP1rrbdYvhfqX5sSGrw212ErNtGQAt). The app then finds every file by itself:

| File in `sign_app_models/` | Size | What it is |
|---|---|---|
| `out/slt2slg_moma_abl/upprefixslot/B/checkpoint_24.pth` | 3.2 GB | the bidirectional model |
| `out/signrag_retrieval/rag_bank/` | 263 MB | clips of known signs, looked up for text → sign |
| `out/signrag_retrieval/rag_bank_slots/slots_h2s.pkl` | 3 MB | word layout table of the clip bank |
| `pose_vae/` | 79 MB | pose decoder (latent → keypoints) |
| `mt5-base/` | 2.3 GB | language model ([google/mt5-base](https://huggingface.co/google/mt5-base)) |

The pose detector (RTMPose / YOLOX, 0.2 GB of `.onnx`) is downloaded on the first start to `~/.cache/rtmlib`.
To keep the folder elsewhere: `export SIGN_APP_MODELS=/path/to/sign_app_models`.

### 1.4 Start the server

```bash
conda activate Uni-Sign
bash app/run.sh                  # GPU 0, http://127.0.0.1:7860
```

The server prints `serving on http://127.0.0.1:7860` at once and `ready in 30 s` when the model is loaded
(15–80 s; the first start also downloads the pose detector). Until then the page shows "loading" and both buttons are disabled. Options:

| Variable / flag | Default | Meaning |
|---|---|---|
| `GPU` | `0` | index of the GPU to use |
| `PORT` | `7860` | port |
| `HOST` | `127.0.0.1` | address to listen on (see 1.5 before changing it) |
| `PYTHON` | `python` of the active conda env | interpreter |
| `SIGN_APP_MODELS` | `./sign_app_models` | the model folder of 1.3 |
| `--checkpoint`, `--bank_dir`, `--slots` | the files of 1.3 | other model files |
| `--tmp_dir` | system temp folder | where an uploaded video is held while it is processed |

To keep it running after you log out, and to stop it (on the project server GPU 0 is lent out: use `GPU=1` or `3`):

```bash
( setsid nohup env GPU=1 PORT=7860 bash app/run.sh > /tmp/signapp.out 2>&1 & )
grep "ready in" /tmp/signapp.out                 # loaded when this prints
ps -eo pid,args | grep "[a]pp/server.py"         # first column is the PID
kill <PID>
```

### 1.5 Open the page

Browsers allow the camera and the microphone only on `https` or `localhost`. The server therefore listens on
`127.0.0.1`, and you reach it from your own computer through an SSH tunnel:

```bash
ssh -N -o ServerAliveInterval=30 -L 7860:127.0.0.1:7860 <user>@<server>
```

Then open **http://localhost:7860**. (VS Code Remote-SSH: *Ports* panel → *Forward a Port* → 7860.)
If the page stops loading, the tunnel has dropped: run the `ssh` line again.

Check from the command line:

```bash
curl http://127.0.0.1:7860/api/health
# {"ready": true, "stage": "ready", "error": null, ...}
curl -X POST -H 'Content-Type: application/json' -d '{"text":"Thank you for watching."}' \
     http://127.0.0.1:7860/api/text2sign | head -c 200
```

---

## 2. Tests

```bash
python -m unittest discover -s app/tests -v
```

| File | Tests | Needs | Covers |
|---|---|---|---|
| `app/tests/test_page.py` | 8 | nothing | the page: every element the script uses exists, every label is translated in both languages, three screens, controls of each use case, no files from other sites, script parses |
| `app/tests/test_server_unit.py` | 13 | Python packages, no GPU | motion clean-up; HTTP routes, limits and error codes while the model is loading |
| `app/tests/test_acceptance.py` | 9 | a running server (`SIGN_APP_URL`, default `http://127.0.0.1:7860`) | both use cases end to end through the HTTP API |

Result: **30 tests, 30 pass** (90 s). Without a running server the 9 acceptance tests are
skipped; without the sample clips (`app/demo_videos/`, dataset clips that are not in git) 2 of them are skipped
(the rest then takes 20 s), and without Node.js the check that the page script parses is skipped.

---

## 3. What works and what does not

Works end to end: UC1 with camera recording and with video upload, the keypoint overlay, reading the translation
aloud; UC2 with typed text and with dictation, the character and skeleton views, pace and playback speed; Chinese /
English interface.

Does not work, or is limited:

- **Translation quality is that of a research model.** Sentences close to the training material are translated
  word for word; unseen signing is often translated loosely or wrongly (How2Sign test BLEU-4 16.26).
- **One language pair**: ASL and English only.
- **One request at a time**: requests are queued on the single GPU (four simultaneous text → sign requests
  finished after 0.8, 2.5, 4.2 and 5.6 s).
- **Dictation** uses the browser's speech recognition: it needs Chrome, Edge or Safari and an internet
  connection, and is absent in Firefox (the microphone button is then disabled and the user types instead).
- **Install as an app** (manifest and icons) is written but needs a server restart to be served.
- **No accounts, no https**: the server is meant to be reached through an SSH tunnel, not exposed to the internet.
- The character is 2D; facial expression is reduced to head pose and mouth opening.
