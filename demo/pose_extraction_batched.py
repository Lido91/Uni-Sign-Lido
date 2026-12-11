"""Faster version of demo/pose_extraction.py with the same rtmlib models, pre/post-processing and pkl format.

The detector ONNX has a fixed batch of 1 and runs about 180 fps on the GPU, so worker processes run it
per frame either on the GPU (--gpu_det_procs) or on the CPU (--cpu_det_procs). Every worker runs the pose
model on the GPU over fixed-size, zero-padded batches of frames. A fixed size means cuDNN tunes only one
shape. Videos come from a shared queue, finished pkls are skipped, and each write goes to a .tmp file
first and is then renamed.
Set CUDA_VISIBLE_DEVICES, LD_LIBRARY_PATH (pip nvidia/*/lib) and PYTHONPATH=demo/rtmlib-main;
script/pose_extract_gpu.sh does this.
"""
import argparse
import glob
import multiprocessing as mp
import os
import pickle
import queue
import time

import cv2
import numpy as np


def build_models(mode, det_device, cpu_threads):
    import onnxruntime as ort
    from rtmlib import RTMPose, YOLOX
    from rtmlib.tools.solution.wholebody import Wholebody

    def session(model, provider, threads):
        # rtmlib's default sessions spin a thread pool as wide as the machine in every process
        so = ort.SessionOptions()
        so.intra_op_num_threads, so.inter_op_num_threads = threads, 1
        so.add_session_config_entry('session.intra_op.allow_spinning', '0')
        return ort.InferenceSession(model, sess_options=so, providers=[provider])

    cfg = Wholebody.MODE[mode]
    det = YOLOX(cfg['det'], model_input_size=cfg['det_input_size'], backend='onnxruntime', device=det_device)
    pose = RTMPose(cfg['pose'], model_input_size=cfg['pose_input_size'], backend='onnxruntime', device='cuda')
    det.session = session(det.onnx_model, 'CPUExecutionProvider' if det_device == 'cpu' else 'CUDAExecutionProvider',
                          cpu_threads)
    pose.session = session(pose.onnx_model, 'CUDAExecutionProvider', 1)
    return det, pose


def extract(video_path, det, pose, batch):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"fail to open: {video_path}", flush=True)
        return None
    frames = []
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frames.append(np.uint8(frame))
    cap.release()

    data = {"keypoints": [], "scores": []}
    if not frames:
        return data
    inputs, centers, scales, sizes = [], [], [], []
    for frame in frames:
        H, W = frame.shape[:2]
        bboxes = det(frame)  # rtmlib keeps only the largest box
        bbox = bboxes[0] if len(bboxes) else [0, 0, W, H]  # RTMPose.__call__ falls back to the whole image
        img, center, scale = pose.preprocess(frame, bbox)
        inputs.append(img.transpose(2, 0, 1))
        centers.append(center)
        scales.append(scale)
        sizes.append([W, H])
    x = np.ascontiguousarray(np.stack(inputs), dtype=np.float32)

    sess = pose.session
    names = [o.name for o in sess.get_outputs()]
    in_name = sess.get_inputs()[0].name
    simcc_x, simcc_y = [], []
    for i in range(0, len(x), batch):
        xb = x[i:i + batch]
        n = len(xb)
        if n < batch:
            xb = np.concatenate([xb, np.zeros((batch - n,) + xb.shape[1:], np.float32)])
        ox, oy = sess.run(names, {in_name: xb})
        simcc_x.append(ox[:n])
        simcc_y.append(oy[:n])
    simcc_x, simcc_y = np.concatenate(simcc_x), np.concatenate(simcc_y)

    for t in range(len(frames)):
        kpts, score = pose.postprocess([simcc_x[t:t + 1], simcc_y[t:t + 1]], centers[t], scales[t])
        data['keypoints'].append(kpts / np.array(sizes[t])[None, None])
        data['scores'].append(score)
    return data


def worker(rank, det_device, args, todo, done):
    cv2.setNumThreads(1)
    det, pose = build_models(args.mode, det_device, args.cpu_threads)
    while True:
        video_path = todo.get()
        if video_path is None:
            break
        out = os.path.join(args.tgt_dir, os.path.basename(video_path).replace(".mp4", ".pkl"))
        try:
            data = extract(video_path, det, pose, args.batch)
        except Exception as e:  # e.g. a transient CUDA OOM; report the video and keep going
            print(f"worker {rank} failed on {video_path}: {str(e)[:300]}", flush=True)
            done.put(-1)
            continue
        n = 0
        if data is not None:
            with open(out + ".tmp", "wb") as f:
                pickle.dump(data, f)
            os.replace(out + ".tmp", out)
            n = len(data['scores'])
        done.put(n)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--src_dir", required=True, help="video dir path")
    p.add_argument("--tgt_dir", required=True, help="pose dir path")
    p.add_argument("--mode", default="lightweight", choices=["performance", "lightweight", "balanced"])
    p.add_argument("--video_extensions", nargs='+', default=["mp4"])
    p.add_argument("--batch", type=int, default=32, help="fixed pose batch size")
    p.add_argument("--gpu_det_procs", type=int, default=2)
    p.add_argument("--cpu_det_procs", type=int, default=0)
    p.add_argument("--cpu_threads", type=int, default=1, help="ORT threads per CPU detector")
    p.add_argument("--shard", type=int, default=0, help="this run takes sorted videos shard::num_shards")
    p.add_argument("--num_shards", type=int, default=1, help="one shard per GPU when several GPUs are used")
    p.add_argument("--limit", type=int, default=0, help="debug: only the first N videos")
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args()

    os.makedirs(args.tgt_dir, exist_ok=True)
    videos = sorted(v for ext in args.video_extensions for v in glob.glob(os.path.join(args.src_dir, f'*.{ext}')))
    videos = videos[args.shard::args.num_shards]
    if args.limit:
        videos = videos[:args.limit]
    if not args.overwrite:
        videos = [v for v in videos if not os.path.exists(
            os.path.join(args.tgt_dir, os.path.basename(v).replace(".mp4", ".pkl")))]
    devices = ['cuda'] * args.gpu_det_procs + ['cpu'] * args.cpu_det_procs
    print(f"{len(videos)} videos to do, workers: {args.gpu_det_procs} gpu-det + {args.cpu_det_procs} cpu-det",
          flush=True)

    ctx = mp.get_context("spawn")
    todo, done = ctx.Queue(), ctx.Queue()
    for v in videos:
        todo.put(v)
    for _ in devices:
        todo.put(None)
    procs = [ctx.Process(target=worker, args=(r, d, args, todo, done)) for r, d in enumerate(devices)]
    for pr in procs:
        pr.start()

    t0, n_vid, n_frm, n_fail = time.time(), 0, 0, 0
    while n_vid < len(videos):
        try:
            n = done.get(timeout=60)
        except queue.Empty:
            if not any(pr.is_alive() for pr in procs):  # a crashed worker loses its video; don't wait forever
                print(f"all workers exited with {len(videos) - n_vid} videos unreported", flush=True)
                break
            continue
        n_vid += 1
        n_fail += n < 0
        n_frm += max(n, 0)
        if n_vid % 500 == 0 or n_vid == len(videos):
            dt = time.time() - t0
            eta = (len(videos) - n_vid) * dt / n_vid / 3600
            print(f"{n_vid}/{len(videos)} videos, {n_fail} failed, {n_frm / dt:.0f} fps, eta {eta:.1f} h", flush=True)
    for pr in procs:
        pr.join()
    print(f"finished: {n_vid - n_fail} ok, {n_fail} failed (rerun to retry; finished pkls are skipped)", flush=True)


if __name__ == "__main__":
    main()
