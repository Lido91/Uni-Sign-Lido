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

Contents: [Deployment](#1-deployment-run-the-app) · [Training](#2-training-the-bidirectional-model) ·
[Tests](#3-tests) · [Use cases and limits](#4-what-works-and-what-does-not) ·
[User guide](app/docs/USER_GUIDE.md) · [Developer documentation](app/docs/DEVELOPER.md)

---

## 1. Deployment: run the app

### 1.1 Requirements

- Linux, one NVIDIA GPU with 6 GB of free memory (the app uses about 5.1 GB), CUDA 12 driver.
- Python 3.9 with the packages of this repository (`environment.yml`, or `requirements.txt` + the two below).
- A current Chrome, Edge or Safari on the user's computer.

### 1.2 Install

```bash
git clone https://github.com/Lido91/Uni-Sign-Lido.git && cd Uni-Sign-Lido
conda create -n Uni-Sign python=3.9 -y && conda activate Uni-Sign
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu121
pip install onnxruntime-gpu==1.19.2 nvidia-cudnn-cu12==9.1.1.17       # pose detector on the GPU
```

The web server itself uses only the Python standard library; there is no front-end build step and no npm.

### 1.3 Model files

The model files are too large for git (6.2 GB). On the project server (`cyber.cs.nor.ou.edu`) they are already
in place and `app/run.sh` finds them with no configuration. On another machine, copy them and point the two
environment variables at the copies:

| File | Size | Default location | What it is |
|---|---|---|---|
| `slt2slg_moma_abl/upprefixslot/B/checkpoint_24.pth` | 3.0 GB | `$SIGN_APP_OUT/` | the bidirectional model (Section 2 trains it) |
| `signrag_retrieval/rag_bank/` | 914 MB | `$SIGN_APP_OUT/` | clips of known signs, looked up for text → sign |
| `signrag_retrieval/rag_bank_slots/slots_h2s.pkl` | 3 MB | `$SIGN_APP_OUT/` | word layout table of the clip bank |
| `net_best_hand.pth`, `meta/mean.npy`, `meta/std.npy` | 76 MB | `$SIGN_APP_VAE/` | pose decoder (latent → keypoints) |
| `pretrained_weight/mt5-base/` | 2.2 GB | repository root | language model, from `google/mt5-base` on Hugging Face |
| RTMPose / YOLOX `.onnx` | 0.2 GB | downloaded on first start to `~/.cache/rtmlib` | pose detector |

```bash
export SIGN_APP_OUT=/path/to/out        # default: the project server's copy
export SIGN_APP_VAE=/path/to/pose_vae   # default: the project server's copy
huggingface-cli download google/mt5-base --local-dir pretrained_weight/mt5-base
```

### 1.4 Start the server

```bash
PYTHON=$(which python) GPU=0 PORT=7860 bash app/run.sh
```

The server prints `serving on http://127.0.0.1:7860` at once and `ready in 17 s` when the model is loaded
(17–25 s). Until then the page shows "loading" and both buttons are disabled. Options:

| Variable / flag | Default | Meaning |
|---|---|---|
| `GPU` | `2` | index of the GPU to use |
| `PORT` | `7860` | port |
| `HOST` | `127.0.0.1` | address to listen on (see 1.5 before changing it) |
| `PYTHON` | the project server's conda Python | interpreter |
| `--checkpoint`, `--bank_dir`, `--slots` | the files above | other model files |
| `--tmp_dir` | system temp folder | where an uploaded video is held while it is processed |

To keep it running after you log out:

```bash
( GPU=0 PORT=7860 setsid nohup bash app/run.sh > app_server.out 2>&1 & )
```

On the project server (`cyber.cs.nor.ou.edu`), from the repository root; GPU 0 is lent out, so use GPU 1 or 3:

```bash
( setsid nohup env GPU=1 PORT=7860 bash app/run.sh > /tmp/signapp.out 2>&1 & )
grep "ready in" /tmp/signapp.out                 # loaded when this prints, about 35 s
```

To stop it:

```bash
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

## 2. Training the bidirectional model

One checkpoint serves both directions. The sign → text side (pose encoder + mT5 language model) is trained
first and then frozen; the text → sign side (a generation head on the same mT5 encoder) is trained on top of
it in two phases. `app/train_bidirectional.sh` holds the exact commands of the deployed model.

```bash
# data: pose sequences of OpenASL and How2Sign (RTMPose whole-body keypoints), see README_Uni-Sign.md, "Data preparation"
bash app/train_bidirectional.sh A 0          # phase A: OpenASL,  30 epochs, about 4 h on one NVIDIA L40S
bash app/train_bidirectional.sh B 0          # phase B: How2Sign, 30 epochs, about 2.5 h, starts from phase A's best
bash app/train_bidirectional.sh eval 0 24    # score epoch 24: generate the test set, translate it back, BLEU
```

What the script runs (phase B; phase A is the same without the last two lines and with `--dataset OpenASL`):

```bash
deepspeed --include localhost:0 train_unified.py --train_stage 1 --epochs 30 \
  --dataset How2Sign --task SLT --dtype fp32 --batch-size 64 --lr 1e-4 --weight-decay 0.02 \
  --moma_recipe --moma_warmup_steps 2000 --gradient-clipping 0 --resume auto --cudnn_fast \
  --pose_encoder shubert --slt_init $SLT \                       # frozen sign -> text side
  --gen_head momadiff --gen_rag_mode prefix --gen_ema_decay 0.999 --gen_head_dropout 0.2 \
  --diff_adaln upstream --cond_drop_prob 0.3 --rag_full_mask_prob 0 --rag_retr_drop_prob 0.1 \
  --vae_checkpoint $V/net_best_hand.pth --vae_mean_path $V/meta/mean.npy --vae_std_path $V/meta/std.npy \
  --rag_bank_dir $R/rag_bank --skip_slg_generation_val --output_dir $D/B \
  --finetune $D/A/best_checkpoint.pth --rag_slots $R/rag_bank_slots/slots_h2s.pkl \
  --legib_weight 1 --legib_self_reader --legib_max 8 --legib_steps 4
```

- `--train_stage 1` freezes everything except the generation head, so sign → text quality is unchanged by
  this training (How2Sign test BLEU-4 16.26 before and after).
- `--legib_*` (phase B): the frozen sign → text side reads each generated motion; its translation loss is
  back-propagated into the generator, so the model is trained to produce signing that can be read back.
- Result of the deployed checkpoint (phase B, epoch 24): back-translation BLEU-4 4.73 on the How2Sign test set.
- To serve a newly trained checkpoint: `bash app/run.sh --checkpoint $D/B/checkpoint_24.pth`.

Inputs of the training that are not produced by this script: the trained sign → text checkpoint (`$SLT`), the
pose decoder (`$V`) and the clip bank (`$R/rag_bank`, built by `rag_bank_build.py` and `rag_bank_slots.py`).

---

## 3. Tests

```bash
python -m unittest discover -s app/tests -v
```

| File | Tests | Needs | Covers |
|---|---|---|---|
| `app/tests/test_page.py` | 8 | nothing | the page: every element the script uses exists, every label is translated in both languages, three screens, controls of each use case, no files from other sites, script parses |
| `app/tests/test_server_unit.py` | 13 | Python packages, no GPU | motion clean-up; HTTP routes, limits and error codes while the model is loading |
| `app/tests/test_acceptance.py` | 9 | a running server (`SIGN_APP_URL`, default `http://127.0.0.1:7860`) | both use cases end to end through the HTTP API |

Result: **30 tests, 30 pass** (35 s). Without a running server the 9 acceptance tests are
skipped; without the sample clips (`app/demo_videos/`, dataset clips that are not in git) 2 of them are skipped.

---

## 4. What works and what does not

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
