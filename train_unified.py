"""Three-stage training entrypoint for the unified (SLT + T2P) mT5 model.

Stages mirror JanusFlow's recipe:

  Stage 1 (adaptation):  train ONLY the new generation components
      (latent_in_proj, mask_emb, cond_out_head, diff_head) on the T2P
      objective; mT5, ST-GCN and the KL-VAE stay frozen.
  Stage 2 (unified):     unfreeze mT5; mixed-task training — every step
      takes one SLT batch (CE) and one T2P batch (diffusion), summed loss.
  Stage 3 (SFT):         additionally unfreeze the ST-GCN; same mixed-task
      objective on the downstream dataset.

The KL-VAE is permanently frozen in every stage and never saved: unified
checkpoints contain everything EXCEPT vae_encoder/vae_decoder and load with
strict=False. ``--slt_init`` seeds mT5 + ST-GCN from a trained SLT
checkpoint (pass it in every stage; frozen modules are not re-saved).

    deepspeed train_unified.py --train_stage 1 --dataset OpenASL --dtype fp32 \
        --vae_checkpoint <net_best_hand.pth> --slt_init <slt best_checkpoint.pth>
"""

import argparse
import contextlib
import copy
import datetime
import json
import os
import shutil
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from timm.optim import create_optimizer
from transformers import get_scheduler

import utils
from config import dev_label_paths, test_label_paths, train_label_paths
from datasets import S2T_Dataset
from datasets_pose2d_klvae import (
    FRAME_SAMPLING_MODES,
    S2T_Dataset_Pose2D_KLVAE,
)
from diffusion_gen.factory import (
    create_gaussian_diffusion,
    create_gaussian_diffusion_ddim,
)
from diffusion_gen.resample import create_named_schedule_sampler
from fine_tuning import (
    evaluate,
    handle_nonfinite_loss,
    move_src_input_to_device,
    train_one_epoch,
)
from models_unified import Uni_Sign_Unified
from pose2d_metrics import DTWMPJPE2DMetrics

DEFAULT_VAE_META = (
    "/home/student/hwu/Workplace/MoMADiff/checkpoints/how2sign/"
    "kl_vae_h2s_openasl_pose2d/meta"
)

SLT_SIDE_MODULES = (
    "proj_linear", "gcn_modules", "fusion_gcn_modules", "pose_proj",
)


def get_unified_args_parser():
    parser = argparse.ArgumentParser(
        "Uni-Sign unified (SLT+T2P) scripts",
        parents=[utils.get_args_parser()],
    )
    parser.add_argument("--train_stage", type=int, default=1, choices=[1, 2, 3])
    parser.add_argument("--vae_checkpoint", required=True,
                        help="MoMADiff kl_vae_h2s_openasl_pose2d checkpoint.")
    parser.add_argument("--vae_mean_path", default=f"{DEFAULT_VAE_META}/mean.npy")
    parser.add_argument("--vae_std_path", default=f"{DEFAULT_VAE_META}/std.npy")
    parser.add_argument("--frame_sampling", default="vae_linear",
                        choices=list(FRAME_SAMPLING_MODES))
    parser.add_argument("--latent_mean_path", default="",
                        help="(512,) per-dim latent mean from "
                             "check_latent_scale.py --save_latent_stats; "
                             "empty disables latent standardization.")
    parser.add_argument("--latent_std_path", default="")
    parser.add_argument("--slt_init", default="",
                        help="Trained SLT checkpoint seeding mT5 + ST-GCN "
                             "(pass in every stage).")
    parser.add_argument("--slt_loss_weight", type=float, default=1.0)
    parser.add_argument("--t2p_loss_weight", type=float, default=1.0)
    parser.add_argument("--t2p_max_length", type=int, default=400,
                        help="Frame cap for the T2P loader (SLT keeps "
                             "--max_length).")
    parser.add_argument('--merge_datasets', action='store_true',
                        help='Concatenate all OpenASL and How2Sign train samples '
                             'with natural proportions; evaluate each test separately. '
                             '--dataset chooses the checkpoint-selection dataset.')
    parser.add_argument("--val_split", default="test", choices=["dev", "test"],
                        help="Split evaluated after each epoch for both tasks. "
                             "Default test; checkpoints are then test-selected. "
                             "Joint stages select best_checkpoint by SLT BLEU-4; "
                             "best_slg_checkpoint uses minimum hand DTW-MPJPE2D.")
    parser.add_argument("--skip_slg_generation_val", action="store_true",
                        help="Skip the full generated-pose DTW pass (debug only). "
                             "Default: generate and score the entire selected split each epoch.")
    parser.add_argument("--diffusion_steps", type=int, default=1000)
    parser.add_argument("--noise_schedule", default="cosine",
                        choices=["cosine", "linear"])
    parser.add_argument("--ddim_steps", type=int, default=100)
    parser.add_argument("--cond_drop_prob", type=float, default=0.1)
    parser.add_argument("--diff_layers", type=int, default=4)
    parser.add_argument("--diff_ff_size", type=int, default=1024)
    parser.add_argument("--trans_infer_timesteps", type=int, default=9)
    parser.add_argument("--guidance_param", type=float, default=3.0)
    # experiment tracking
    parser.add_argument("--use_wandb", action="store_true")
    parser.add_argument("--wandb_project", default="uni-sign-unified")
    parser.add_argument("--wandb_run_name", default="",
                        help="Defaults to the output_dir basename.")
    # crash recovery (epoch granularity)
    parser.add_argument("--resume", default="auto", choices=["auto", "off"],
                        help="'auto': if <output_dir>/resume_state exists, "
                             "restore model + optimizer + lr scheduler + "
                             "epoch (and re-attach the wandb run) and "
                             "continue; 'off': start fresh while saving new "
                             "recovery snapshots. To "
                             "intentionally restart a stage from scratch, "
                             "delete <output_dir>/resume_state and "
                             "wandb_run_id.txt (or pass --resume off). "
                             "Resuming requires the SAME number of GPUs "
                             "(ZeRO optimizer shards are per-rank).")
    # Geometry is opt-in; the baseline keeps its original model/optimizer.
    from geosign_training import add_geosign_args
    add_geosign_args(parser)
    # bidirectional RAG baseline (models_unified_rag.py); off unless the paths are given
    g = parser.add_argument_group("bidirectional RAG")
    g.add_argument("--rag_bank_dir", default="",
                   help="SLG retrieval: MoMADiff rag_bank (word-level pose clips); enables Uni_Sign_Unified_RAG")
    g.add_argument("--rag_max_tokens", type=int, default=128)
    g.add_argument("--rag_h2s_prob", type=float, default=0.7)
    g.add_argument("--rag_retr_drop_prob", type=float, default=0.1)
    g.add_argument("--rag_full_mask_prob", type=float, default=0.3)
    g.add_argument("--rag_copy_weight", type=float, default=1.0)
    g.add_argument("--rag_copy_dropped", action="store_true",
                   help="12-10: the copy target also on rows whose retrieval was dropped (text kept): the bank becomes training-only supervision; evaluate without retrieval")
    g.add_argument("--rag_slt_train_json", default="",
                   help="SLT retrieval: retrieval_train_s2t.json (RA-SFT); with --rag_slt_test_json")
    g.add_argument("--rag_slt_test_json", default="")
    g.add_argument("--rag_mode", default="real", choices=["real", "random", "empty", "hint"],
                   help="hint: word-level hint strings ({'results': [{'query': {'name'}, 'hint'}]})")
    g.add_argument("--rag_k", type=int, default=3)
    g.add_argument("--rag_dropout", type=float, default=0.5, help="SLT training-time retrieval dropout")
    g.add_argument("--legib_weight", type=float, default=0.0,
                   help="SLG legibility loss: frozen cross-fitted readers' CE of the reference (needs --legib_map)")
    g.add_argument("--legib_map", default="/data/hwu/Uni_sign_repo/out/signrag_retrieval/slg_rl/legib/heldout.json")
    g.add_argument("--legib_max", type=int, default=8)
    g.add_argument("--legib_steps", type=int, default=4)
    g.add_argument("--legib_noretr_prob", type=float, default=0.0,
                   help="share of the legibility sentences generated WITHOUT retrieval (12-08: reward the model's "
                        "own generation, not only copied clips); 0 = all with retrieval (as before)")
    g.add_argument("--rag_slots", default="",
                   help="rag_bank_slots.py output: every content word, clip or not, gets a span on the retrieval "
                        "timeline, so a word without a clip is not covered by stretched clips (no copy target "
                        "there; 12-08 \"如果有就抄，如果没有的片段不要硬抄\"); empty = old layout")
    g.add_argument("--legib_contrast", type=float, default=0.0,
                   help="idea A (12-09): + this weight x InfoNCE of each legibility sentence over the generated poses "
                        "of the same call (mean-token reader scores; LegibSelfReader._contrast); needs "
                        "--legib_self_reader; 0 = off (plain CE path, unchanged)")
    g.add_argument("--rag_copy_unit_w", default="",
                   help="idea B (12-09): rag_unit_legib.py copy_w.npy, one copy-loss weight per bank unit from the "
                        "frozen SLT side's leave-one-out read-back (\"抄来的片段读不懂，也不要硬抄\"); empty = off")
    g.add_argument("--repa_weight", type=float, default=0.0,
                   help="REPA: align the shared encoder's slot states after block --repa_layer to the ST-GCN "
                        "representation of the ground-truth pose (doc/slt_helps_slg_plan.md M2); 0 = off")
    g.add_argument("--repa_layer", type=int, default=4)
    g.add_argument("--repa_target", default="stgcn", choices=["stgcn", "posproj", "shubert"])
    g.add_argument("--pose_encoder", default="stgcn", choices=["stgcn", "shubert"],
                   help="SLT pose branch: Uni-Sign ST-GCN, or the pose-only SHuBERT encoder (models_unified_shubert)")
    g.add_argument("--gen_stream_init", default="slt", choices=["slt", "random"],
                   help="--gen_head dual: start of the parallel generation stream; slt = a copy of the loaded (SLT) "
                        "mT5 encoder, random = T5 initialization (ablation)")
    g.add_argument("--und_grad", action="store_true",
                   help="dual head, --train_stage 3 (MotionGPT3 stage III): the SLG loss also back-propagates into "
                        "the understanding stream (mT5 encoder); without it that stream is read under no_grad")
    g.add_argument("--slt_sampler_seed", type=int, default=0,
                   help="joint stages: shuffle seed of the SLT loader. 0 (default) = the same permutation as the "
                        "SLG loader; another value makes the SLT and SLG halves of a step different samples, so a "
                        "sample serves one task per step (MotionGPT3's one task per training item)")
    g.add_argument("--retr_slt_read", action="store_true",
                   help="--gen_head dual, version 2: the frozen SLT side also reads the retrieved clips' decoded "
                        "pose (needs --rag_pose_cache)")
    g.add_argument("--rag_pose_cache", default="",
                   help="rag_bank_decode_pose.py output: the bank tokens' VAE-decoded pose, [tokens, 4, 138]")
    g.add_argument("--legib_self_reader", action="store_true",
                   help="legibility reader = the model's own frozen SLT side (models_unified_dual.LegibSelfReader); "
                        "only with mT5 frozen (--train_stage 1)")
    g.add_argument("--gen_head", default="mt5", choices=["mt5", "momadiff", "dual", "tok"],
                   help="SLG backbone: mt5 = the shared mT5 encoder over [caption][retrieval][slots] + a small MLP; "
                        "momadiff = MoMADiff's 16-layer generator on the shared mT5 encoder's text features "
                        "(models_unified_moma); dual = MotionGPT3-style parallel generation stream reading the "
                        "frozen mT5 encoder at every layer (models_unified_dual); tok = the mT5 encoder + decoder "
                        "write discrete pose tokens of SOKE's 2D-pose VQ tokenizer, no diffusion "
                        "(models_unified_tok)")
    g.add_argument("--tok_path", default="", help="--gen_head tok: exported tokenizer (pose_tokenizer.py export)")
    g.add_argument("--tok_decoder", default="lora", choices=["lora", "copy"],
                   help="--gen_head tok: lora = the shared frozen mT5 decoder with the generation-only LoRA "
                        "(--gen_lora_rank); copy = a trainable copy of the mT5 decoder for the pose tokens")
    g.add_argument("--gen_head_init", default="",
                   help="MoMADiff checkpoint for --gen_head momadiff (latest.tar or an EMA .tar); cond_emb is "
                        "re-initialized; use raw latents (no --latent_mean_path / --latent_std_path) with it")
    g.add_argument("--gen_ema_decay", type=float, default=0.999, help="EMA of the MoMADiff head + diffusion head")
    g.add_argument("--gen_rag_mode", default="prefix", choices=["prefix", "keyframe"],
                   help="--gen_head momadiff. keyframe: the original MoMADiff head (no retrieval prefix, no copy "
                        "loss); retrieved key tokens are written into the motion sequence as hints "
                        "(models_unified_moma.py)")
    g.add_argument("--rag_key_tokens", type=int, default=1,
                   help="--gen_rag_mode keyframe: latent tokens kept per retrieved word clip (1 = the middle one)")
    g.add_argument("--diff_adaln", default="fixed", choices=["fixed", "upstream"],
                   help="--gen_head momadiff: upstream = MoMADiff's own AdaLayerNorm formula in the diffusion head "
                        "(required for MoMADiff weights; fixed = this repo's formula, as every earlier run)")
    g.add_argument("--gen_lora_rank", type=int, default=0,
                   help="--gen_head momadiff: rank of a LoRA on the mT5 encoder (self-attention q / v) that is active "
                        "only while the caption is encoded for generation; the SLT path never runs it. 0 = off")
    g.add_argument("--latent_cache", default="auto",
                   help="--gen_head momadiff: directory of pre-computed ground-truth posterior moments "
                        "(latent_cache.py, build_latent_cache.py); auto = the default directory of this dataset / "
                        "length when it is complete and matches the VAE; off = always encode online")
    g.add_argument("--cudnn_fast", action="store_true",
                   help="cudnn.deterministic = False (utils.set_seed turns it on). With it on, the frozen KL-VAE "
                        "encoder's convolutions, called once per unique length in the batch, took 1.64 s instead "
                        "of 0.19 s per step at batch 64 (11-24 profile) and pinned each rank's main thread")
    g.add_argument("--reca_prob", type=float, default=0.0,
                   help="RecA (arXiv 2509.07295): share of training rows conditioned on the model's own frozen SLT "
                        "reading of the ground-truth pose instead of the caption (models_unified_moma docstring)")
    g.add_argument("--reca_tokens", type=int, default=8,
                   help="RecA: number of equal time segments the SLT encoder states are averaged into")
    g.add_argument("--moma_recipe", action="store_true",
                   help="--gen_head momadiff, stage 1: MoMADiff's optimizer = AdamW betas (0.9, 0.95), --weight-decay "
                        "on every trainable tensor, linear warm-up over --moma_warmup_steps then a constant rate")
    g.add_argument("--moma_warmup_steps", type=int, default=2000)
    g.add_argument("--gen_head_dropout", type=float, default=0.2)
    g.add_argument("--shubert_lr_scale", type=float, default=0.1,
                   help="learning-rate multiplier of the SHuBERT pose encoder when it is trainable (stage 3)")
    g.add_argument("--legib_reader_ckpt", default="",
                   help="legibility reader = this frozen SHuBERT translation checkpoint (reads every sentence) "
                        "instead of the cross-fitted How2Sign ST-GCN readers")
    g.add_argument("--repa_mask_only", action="store_true", help="align masked slots only (ablation)")
    g.add_argument("--repa_target_norm", default="ema", choices=["ema", "none"],
                   help="per-dimension standardization of the teacher feature (EMA stats); none = raw feature")
    parser.add_argument('--smoke_steps', type=int, default=0,
                        help='Run this many training microbatches, then exit before '
                             'validation/checkpoint saving; 0 means full training.')
    return parser


def validate_args(args):
    if args.dataset not in ("How2Sign", "OpenASL"):
        raise ValueError("--dataset must be How2Sign or OpenASL")
    if args.retr_slt_read and not (args.gen_head == "dual" and args.rag_pose_cache and args.rag_bank_dir):
        raise ValueError("--retr_slt_read needs --gen_head dual, --rag_bank_dir and --rag_pose_cache")
    if args.gen_rag_mode == "keyframe" and not (args.gen_head == "momadiff" and args.rag_bank_dir):
        raise ValueError("--gen_rag_mode keyframe needs --gen_head momadiff and --rag_bank_dir")
    if args.gen_head == "tok":
        if args.train_stage != 1:
            raise ValueError("--gen_head tok is implemented for --train_stage 1 (frozen SLT side)")
        if args.rag_bank_dir or args.legib_weight > 0 or args.repa_weight > 0:
            raise ValueError("--gen_head tok has no retrieval / legibility / REPA yet")
        if args.tok_decoder == "lora" and args.gen_lora_rank <= 0:
            raise ValueError("--tok_decoder lora trains the shared decoder only through --gen_lora_rank > 0")
    if args.reca_prob > 0 and not (args.gen_head == "momadiff" and args.train_stage == 1):
        raise ValueError("--reca_prob reads the ground-truth pose with the FROZEN SLT side of the MoMADiff-head "
                         "model: --gen_head momadiff --train_stage 1")
    if args.moma_recipe and not ((args.gen_head in ("momadiff", "tok") and args.train_stage == 1)
                                 or (args.gen_head == "momadiff" and args.train_stage == 2)):
        # Stage 2 (12-09 multi-task, user approved "写多任务代码 + 冒烟"): the same AdamW (0.9, 0.95) + warm-up on
        # every trainable tensor, i.e. the MoMADiff head AND the unfrozen mT5 (MotionGPT3 stage III: one lr for all)
        raise ValueError("--moma_recipe is MoMADiff's optimizer for its head: --gen_head momadiff (or tok), "
                         "--train_stage 1 (or 2 with momadiff: multi-task SLT + SLG)")
    if args.und_grad and not (args.train_stage == 3 and args.gen_head == "dual"):
        raise ValueError("--und_grad trains the understanding stream: --train_stage 3 and --gen_head dual")
    if args.legib_self_reader and not ((args.train_stage == 1 and args.gen_head in ("dual", "momadiff"))
                                       or (args.train_stage == 2 and args.gen_head == "momadiff")):
        # Stage 2: mT5 trains, so the reader is a FROZEN snapshot of the starting SLT side (see below), never the
        # live mT5 (a trainable reader would let generator and reader agree on a private code)
        raise ValueError("--legib_self_reader reads with a frozen SLT side: --train_stage 1 and --gen_head dual "
                         "or momadiff, or --train_stage 2 and --gen_head momadiff (frozen snapshot reader)")
    if args.rag_copy_dropped and not (args.rag_bank_dir and args.rag_copy_weight > 0 and args.rag_retr_drop_prob > 0):
        raise ValueError("--rag_copy_dropped needs --rag_bank_dir, --rag_copy_weight > 0 and --rag_retr_drop_prob > 0")
    if args.legib_contrast > 0 and not (args.legib_weight > 0 and args.legib_self_reader):
        raise ValueError("--legib_contrast needs the self reader (--legib_weight > 0 --legib_self_reader)")
    if args.task != "SLT":
        raise ValueError("this entrypoint supports --task SLT only")
    if args.rgb_support:
        raise ValueError("--rgb_support belongs to the original ST-GCN path")
    if args.llm_type != "mt5":
        raise ValueError("--llm_type must be mt5")
    if args.repa_weight > 0 and not args.rag_bank_dir:
        raise ValueError("--repa_weight is implemented on the retrieval SLG path (needs --rag_bank_dir)")
    if args.merge_datasets and args.val_split != 'test':
        raise ValueError('Merged training needs --val_split test')
    if args.merge_datasets and args.train_stage == 1 and not (
            args.gen_head == "momadiff" and args.skip_slg_generation_val):
        # 12-09 (user: "直接就一阶段openasl+h2s的生成"): Stage 1 = generation only, frozen SLT side; per-epoch
        # selection = T2P loss on the --dataset test split alone, as single-dataset Stage 1
        raise ValueError('Merged Stage 1 is the MoMADiff generation stage with --skip_slg_generation_val')
    if args.use_hyperbolic:
        if args.train_stage == 1:
            raise ValueError('Geo-Sign is enabled only for joint Stage 2/3')
        if args.dtype != 'fp32' or args.zero_stage != 0:
            raise ValueError('The unchanged Geo-Sign optimizer path requires '
                             '--dtype fp32 --zero_stage 0')
    resolve_validation_split(args)


def resolve_validation_split(args):
    """Use the explicitly selected split; never silently substitute another."""
    split = args.val_split
    paths = {"dev": dev_label_paths, "test": test_label_paths}
    if split not in paths:
        raise ValueError(f"unknown validation split {split!r}")
    path = paths[split].get(args.dataset, "")
    if not path:
        raise ValueError(f"No {split} labels configured for {args.dataset}; "
                         "configure that split or select --val_split test")
    return split, path


def restore_best_metric(client_state, dataset, val_split):
    """Scores selected on dev must not compete with scores selected on test.

    Legacy snapshots used dev on OpenASL and test on How2Sign.
    We retain the optimizer/model state but restart selection after a split change.
    """
    previous_split = client_state.get(
        "validation_split", "test" if dataset == "How2Sign" else "dev"
    )
    if previous_split != val_split:
        print(f"Validation split changed {previous_split} -> {val_split}; "
              "resetting best selection metric (model/optimizer resume is retained).")
        return float("-inf")
    return float(client_state.get("best_metric", float("-inf")))


# keys never stored in unified checkpoints: the frozen codec comes from
# --vae_checkpoint and the z-score stats from --vae_mean_path/--vae_std_path
# (storing them could silently override the stats of a newer VAE)
VAE_OWNED_PREFIXES = (
    "vae_encoder.", "vae_decoder.", "motion_mean", "motion_std",
    "latent_mean", "latent_std",
)
# generation-side keys a *unified* checkpoint must contain
GEN_ADAPTER_PREFIXES = (
    "latent_in_proj.", "mask_emb", "cond_out_head.", "diff_head.",
)


def unified_state_dict(model):
    """Full state minus the VAE-owned tensors (see VAE_OWNED_PREFIXES)."""
    return {
        key: value
        for key, value in model.state_dict().items()
        if not key.startswith(VAE_OWNED_PREFIXES)
    }


class _EvalShim:
    """Rank-0 validation must run on the RAW module: the DDP/DeepSpeed
    wrappers issue collectives that the other (idle or training) ranks would
    never match. This shim only adds the dtype probes that
    fine_tuning.move_src_input_to_device expects from an engine."""

    def __init__(self, module, args):
        self._module = module
        self._dtype = args.dtype

    def __call__(self, *args, **kwargs):
        return self._module(*args, **kwargs)

    def bfloat16_enabled(self):
        return self._dtype == "bf16"

    def fp16_enabled(self):
        return self._dtype == "fp16"

    def __getattr__(self, name):
        return getattr(self._module, name)


def apply_stage_freezing(model, stage):
    """VAE is already frozen by construction; stage controls the rest.

    Frozen modules are also registered in ``model.frozen_eval_modules`` so
    ``Uni_Sign_Unified.train()`` keeps them in eval mode — plain
    requires_grad=False would still let their BatchNorm update running
    statistics (and dropout fire), silently violating the stage contract.
    """
    for parameter in model.parameters():
        parameter.requires_grad = True
    for parameter in model.vae_encoder.parameters():
        parameter.requires_grad = False
    for parameter in model.vae_decoder.parameters():
        parameter.requires_grad = False
    frozen_eval = []
    if stage <= 2:
        for name in SLT_SIDE_MODULES + (("shubert", "shubert_proj") if hasattr(model, "shubert") else ()):
            for parameter in getattr(model, name).parameters():
                parameter.requires_grad = False
            frozen_eval.append(name)
        model.part_para.requires_grad = False
    if stage <= 1:
        for parameter in model.mt5_model.parameters():
            parameter.requires_grad = False
        frozen_eval.append("mt5_model")
    for name in ("moma_ema", "diff_head_ema"):          # EMA copies: never optimized, always in eval mode
        if hasattr(model, name):
            getattr(model, name).requires_grad_(False)
            frozen_eval.append(name)
    if hasattr(model, "tok"):
        # the diffusion / latent-slot generation path of the parent classes is not run with pose tokens
        for name in ("latent_in_proj", "cond_out_head", "retr_unit_emb", "diff_head"):
            getattr(model, name).requires_grad_(False)
        model.mask_emb.requires_grad = False
        model.retr_type_emb.requires_grad = False
    if hasattr(model, "moma"):
        model.moma.pad_emb.requires_grad = False        # pad_embedding_type zero
        # the shared-mT5 generation path these belonged to is not run with the MoMADiff head
        for name in ("latent_in_proj", "cond_out_head", "retr_unit_emb"):
            getattr(model, name).requires_grad_(False)
        model.mask_emb.requires_grad = False
        model.retr_type_emb.requires_grad = False
        if getattr(model, "gen_rag_mode", "prefix") == "keyframe":
            # the original MoMADiff head: the retrieval-prefix parameters of the RAGs variant are not run
            model.moma.retr_type_emb.requires_grad = False
            model.moma.retr_unit_emb.requires_grad_(False)
            model.moma.retr_word_proj.requires_grad_(False)
    model.frozen_eval_modules = tuple(frozen_eval)


def frozen_reader_snapshot(model):
    """Multi-task Stage 2 (12-09): mT5 trains, so the legibility reader is a frozen deep copy of the model as
    loaded (= the --slt_init / --finetune SLT side). Kept in a plain object (LegibSelfReader), so it is not a
    submodule: not optimized, not wrapped by DDP, not saved. A fresh instance of the same class + a strict
    state_dict load (copy.deepcopy fails on the weight-normed SHuBERT positional convolution); the bank and the
    latent cache are not attached to it."""
    reader_model = type(model)(args=argparse.Namespace(**vars(model.args)))
    reader_model.load_state_dict(model.state_dict(), strict=True)
    reader_model.to(next(model.parameters()).device)
    reader_model.requires_grad_(False)
    reader_model.eval()
    return reader_model


def load_partial(model, path, label, allowed_missing_prefixes):
    """strict=False load with an explicit contract: every missing key must
    match an allowed prefix, otherwise the checkpoint is the wrong kind
    (e.g. a plain SLT checkpoint passed as --finetune would leave the whole
    generation head randomly initialized — fail loudly instead)."""
    print(f"Loading {label}: {path}")
    state_dict = torch.load(path, map_location="cpu")
    if "model" in state_dict:
        state_dict = state_dict["model"]
    ret = model.load_state_dict(state_dict, strict=False)
    violations = [
        key for key in ret.missing_keys
        if not key.startswith(allowed_missing_prefixes)
    ]
    print(f"  missing keys: {len(ret.missing_keys)} "
          f"(disallowed: {len(violations)}); "
          f"unexpected keys: {len(ret.unexpected_keys)}")
    if violations:
        raise ValueError(
            f"{label} at {path} does not provide required keys, e.g. "
            f"{violations[:5]} — wrong checkpoint kind?"
        )


def build_t2p_args(args):
    t2p_args = copy.copy(args)
    t2p_args.max_length = args.t2p_max_length
    return t2p_args


@torch.no_grad()
def evaluate_t2p_loss(args, data_loader, model):
    model.eval()
    metric_logger = utils.MetricLogger(delimiter="  ")
    for src_input, tgt_input in metric_logger.log_every(
        data_loader, 10, "t2p-val:"
    ):
        move_src_input_to_device(src_input, model)
        out = model(src_input, tgt_input, task="t2p")
        metric_logger.update(loss=out["loss"].item())
        metric_logger.update(**{k[len("t2p_"):]: out[k].item()             # --gen_rag_mode keyframe only
                                for k in ("t2p_masked_loss", "t2p_hint_loss", "t2p_rest_loss") if k in out})
        metric_logger.update(**{k[len("t2p_"):]: v.item() for k, v in out.items()      # --gen_head tok
                                if k.startswith(("t2p_ce_", "t2p_acc_"))})
    print("Averaged t2p stats:", metric_logger)
    return {f"t2p_{k}": m.global_avg for k, m in metric_logger.meters.items()}


def slg_validation_protocol(args):
    protocol = {'metric': 'momadiff_accumulated_DTW_MPJPE2D_hand',
            'dataset': args.dataset, 'split': args.val_split, 'seed': args.seed,
            'max_frames': args.t2p_max_length, 'frame_sampling': args.frame_sampling,
            'ddim_steps': args.ddim_steps, 'mar_states': args.trans_infer_timesteps,
            'guidance': args.guidance_param, 'diffusion_steps': args.diffusion_steps,
            'noise_schedule': args.noise_schedule, 'clip_coordinates': False,
            'vae_checkpoint': args.vae_checkpoint,
            'vae_mean_path': args.vae_mean_path, 'vae_std_path': args.vae_std_path,
            'batch_size': args.batch_size,
            'latent_mean_path': args.latent_mean_path, 'latent_std_path': args.latent_std_path}
    if getattr(args, 'merge_datasets', False):
        protocol['training_datasets'] = ['OpenASL', 'How2Sign']
        protocol['sampling'] = 'concatenated_natural'
    return protocol


@torch.no_grad()
def evaluate_slg_generation(args, data_loader, model):
    """Full text->pose evaluation on the raw rank-0 model, using GT lengths.

    No SLT judge is involved. Sampling RNG is fixed and restored afterward,
    keeping epoch comparisons reproducible without changing training RNG.
    """
    metric = DTWMPJPE2DMetrics()
    logger = utils.MetricLogger(delimiter='  ')
    device = model.motion_mean.device
    devices = [device.index if device.index is not None else torch.cuda.current_device()] if device.type == 'cuda' else []
    was_training = model.training
    model.eval()
    seen = 0
    try:
        with torch.random.fork_rng(devices=devices):
            torch.random.default_generator.manual_seed(args.seed)
            if device.type == 'cuda':
                with torch.cuda.device(device):
                    torch.cuda.manual_seed(args.seed)
            for src, tgt in logger.log_every(data_loader, 10, f'SLG-{args.val_split}:'):
                extra = ({'names': src['name_batch']}
                         if getattr(model, 'rag_bank', None) is not None else {})
                # MoMADiff head: generate with the EMA copy, as MoMADiff's own evaluation does
                with (model.ema_scope() if hasattr(model, 'ema_scope') else contextlib.nullcontext()):
                    parts, pred_lengths = model.generate_pose(
                        tgt['gt_sentence'], src['src_length_batch'],
                        timesteps=args.trans_infer_timesteps, cond_scale=args.guidance_param,
                        clip_coordinates=False, **extra,
                    )
                metric.update_parts(parts, src, src['src_length_batch'].tolist(),
                                    pred_lengths.tolist(), args.dataset, src['name_batch'])
                seen += len(tgt['gt_sentence'])
    finally:
        model.train(was_training)
    results = metric.results()
    monitor = f'{args.dataset.lower()}_DTW_MPJPE2D_hand'
    if monitor not in results or not torch.isfinite(torch.tensor(results[monitor])):
        raise ValueError('SLG validation has no finite, evaluable bilateral hand score')
    results['slg_num_samples'] = seen
    for key, count in metric.counts.items():
        results[f'slg_valid_sequences_{key}'] = count
    print('SLG generation:', json.dumps(results), flush=True)
    return results


def build_merged_validation_loaders(args, primary_slt_loader, primary_t2p_loader):
    from datasets_merged import MERGED_DATASETS
    loaders = {}
    for name in MERGED_DATASETS:
        eval_args = copy.copy(args)
        eval_args.dataset = name
        if args.eval and args.output_dir:
            eval_args.output_dir = str(Path(args.output_dir) / name.lower())
            Path(eval_args.output_dir).mkdir(parents=True, exist_ok=True)
        if name == args.dataset:
            slt_loader, t2p_loader = primary_slt_loader, primary_t2p_loader
        else:
            slt_dataset = S2T_Dataset(test_label_paths[name], eval_args, phase='test')
            t2p_dataset = S2T_Dataset_Pose2D_KLVAE(
                test_label_paths[name], build_t2p_args(eval_args), phase='test')
            kwargs = dict(batch_size=args.batch_size, num_workers=args.num_workers,
                          pin_memory=args.pin_mem)
            slt_loader = DataLoader(slt_dataset, collate_fn=slt_dataset.collate_fn,
                                   sampler=torch.utils.data.SequentialSampler(slt_dataset), **kwargs)
            t2p_loader = DataLoader(t2p_dataset, collate_fn=t2p_dataset.collate_fn,
                                   sampler=torch.utils.data.SequentialSampler(t2p_dataset), **kwargs)
        loaders[name] = (eval_args, slt_loader, t2p_loader)
    return loaders


def evaluate_merged_validation(args, loaders, eval_model, raw_model):
    """Separate complete test evaluations; retain the explicit selection dataset."""
    results = {}
    raw_model.default_task = 'slt'
    for name, (eval_args, slt_loader, t2p_loader) in loaders.items():
        slt = evaluate(eval_args, slt_loader, eval_model, raw_model, phase='test')
        stats = {f'slt_{key}': value for key, value in slt.items()}
        stats.update(evaluate_t2p_loss(eval_args, t2p_loader, eval_model))
        if not args.skip_slg_generation_val:
            stats.update(evaluate_slg_generation(eval_args, t2p_loader, raw_model))
        results.update({f'test/{name.lower()}/{key}': value for key, value in stats.items()})
        if name == args.dataset:
            results.update(stats)
        print(f'{name} test BLEU-4: {slt["bleu4"]:.2f}; '
              f'checkpoint selection dataset: {args.dataset}')
    return results


def main(args):
    utils.init_distributed_mode_ds(args)
    print(args)
    utils.set_seed(args.seed)
    if args.cudnn_fast:
        torch.backends.cudnn.deterministic = False
        print("[SPEED] cudnn.deterministic = False (--cudnn_fast)")

    wandb_run = None
    if args.use_wandb and utils.is_main_process():
        import wandb  # fail loudly if tracking was requested but not installed
        id_file = (Path(args.output_dir) / "wandb_run_id.txt"
                   if args.output_dir else None)
        run_id = None
        if args.resume == "auto" and id_file is not None and id_file.exists():
            run_id = id_file.read_text().strip() or None
        wandb_run = wandb.init(
            project=args.wandb_project,
            name=args.wandb_run_name
            or (Path(args.output_dir).name if args.output_dir else None),
            id=run_id,
            resume="allow" if run_id else None,
            config={k: v for k, v in vars(args).items()
                    if isinstance(v, (int, float, str, bool, type(None)))},
            tags=[f"stage{args.train_stage}", args.dataset, "unified"],
        )
        if id_file is not None:
            id_file.write_text(wandb_run.id)

    joint = args.train_stage >= 2

    # ---- datasets ---------------------------------------------------------
    print("Creating datasets:")
    t2p_args = build_t2p_args(args)
    if args.merge_datasets:
        from datasets_merged import build_merged_training_dataset
        t2p_train = build_merged_training_dataset(args, generation=True)
    else:
        t2p_train = S2T_Dataset_Pose2D_KLVAE(
            path=train_label_paths[args.dataset], args=t2p_args, phase="train"
        )
    print("t2p train:", t2p_train)
    t2p_train_sampler = torch.utils.data.distributed.DistributedSampler(
        t2p_train, shuffle=True
    )
    t2p_train_loader = DataLoader(
        t2p_train,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        collate_fn=t2p_train.collate_fn,
        sampler=t2p_train_sampler,
        pin_memory=args.pin_mem,
        drop_last=True,
    )

    val_split, val_label_path = resolve_validation_split(args)
    print(f"Epoch validation split: {val_split}; labels: {val_label_path}")
    t2p_val = S2T_Dataset_Pose2D_KLVAE(
        path=val_label_path,
        args=t2p_args,
        phase=val_split,
    )
    t2p_val_loader = DataLoader(
        t2p_val,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        collate_fn=t2p_val.collate_fn,
        sampler=torch.utils.data.SequentialSampler(t2p_val),
        pin_memory=args.pin_mem,
    )

    slt_train_loader = slt_val_loader = slt_test_loader = None
    slt_rag = bool(args.rag_slt_train_json)
    if slt_rag:
        from datasets_rag import S2T_Dataset_RAG
        assert args.rag_slt_test_json and val_split == "test" and not args.merge_datasets, \
            "SLT retrieval is set up for single-dataset training validated on test"
    if joint or args.eval:
        if args.merge_datasets:
            slt_train = build_merged_training_dataset(args)
        elif slt_rag:
            slt_train = S2T_Dataset_RAG(train_label_paths[args.dataset], args, "train",
                                        args.rag_slt_train_json)
        else:
            slt_train = S2T_Dataset(
                path=train_label_paths[args.dataset], args=args, phase="train"
            )
        print("slt train:", slt_train)
        slt_train_sampler = torch.utils.data.distributed.DistributedSampler(
            slt_train, shuffle=True, seed=args.slt_sampler_seed
        )
        slt_train_loader = DataLoader(
            slt_train,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            collate_fn=slt_train.collate_fn,
            sampler=slt_train_sampler,
            pin_memory=args.pin_mem,
            drop_last=True,
        )
        slt_test = (S2T_Dataset_RAG(test_label_paths[args.dataset], args, "test", args.rag_slt_test_json)
                    if slt_rag else
                    S2T_Dataset(path=test_label_paths[args.dataset], args=args, phase="test"))
        slt_test_loader = DataLoader(
            slt_test,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            collate_fn=slt_test.collate_fn,
            sampler=torch.utils.data.SequentialSampler(slt_test),
            pin_memory=args.pin_mem,
        )
        if val_split == "dev":
            slt_dev = S2T_Dataset(
                path=val_label_path, args=args, phase="dev"
            )
            slt_val_loader = DataLoader(
                slt_dev,
                batch_size=args.batch_size,
                num_workers=args.num_workers,
                collate_fn=slt_dev.collate_fn,
                sampler=torch.utils.data.SequentialSampler(slt_dev),
                pin_memory=args.pin_mem,
            )
        else:
            slt_val_loader = slt_test_loader

    merged_val_loaders = None
    if args.merge_datasets and joint:
        merged_val_loaders = build_merged_validation_loaders(
            args, slt_val_loader, t2p_val_loader)

    # ---- model ------------------------------------------------------------
    print("Creating unified model:")
    args.default_task = "t2p" if not joint else "slt"
    steps_per_epoch = (min(len(t2p_train_loader), len(slt_train_loader))
                       if joint else len(t2p_train_loader))
    args.total_steps = max(int(args.epochs * steps_per_epoch
                               / args.gradient_accumulation_steps), 1)
    geo_prefixes = ()
    model_class = Uni_Sign_Unified
    if args.rag_bank_dir or slt_rag:
        from models_unified_rag import RAG_PREFIXES, Uni_Sign_Unified_RAG
        assert not args.use_hyperbolic, "the RAG baseline is built on the plain unified model"
        model_class = Uni_Sign_Unified_RAG
        geo_prefixes = RAG_PREFIXES   # new parameters a plain unified / SLT checkpoint lacks
    if args.pose_encoder == "shubert":
        from models_unified_rag import RAG_PREFIXES
        from models_unified_shubert import SHUBERT_PREFIXES, STGCN_PREFIXES, Uni_Sign_Unified_SHuBERT
        assert not args.use_hyperbolic
        model_class = Uni_Sign_Unified_SHuBERT
        # --slt_init (converted SHuBERT translator) has no ST-GCN; --finetune (a stage-1 checkpoint trained with
        # frozen mT5 only) has no SHuBERT encoder: both are legitimate here
        geo_prefixes = RAG_PREFIXES + SHUBERT_PREFIXES + STGCN_PREFIXES
    if args.gen_head == "momadiff":
        from models_unified_moma import MOMA_PREFIXES, moma_class
        from models_unified_rag import RAG_PREFIXES
        assert not args.use_hyperbolic and args.repa_weight == 0
        model_class = moma_class(args.pose_encoder)
        geo_prefixes = tuple(geo_prefixes or RAG_PREFIXES) + MOMA_PREFIXES
    if args.gen_head == "tok":
        from models_unified_rag import RAG_PREFIXES
        from models_unified_tok import TOK_PREFIXES, tok_class
        assert not args.use_hyperbolic
        model_class = tok_class(args.pose_encoder)
        geo_prefixes = tuple(geo_prefixes or RAG_PREFIXES) + TOK_PREFIXES
    if args.gen_head == "dual":
        from models_unified_dual import DUAL_PREFIXES, dual_class
        from models_unified_rag import RAG_PREFIXES
        assert not args.use_hyperbolic and args.repa_weight == 0
        model_class = dual_class(args.pose_encoder)
        geo_prefixes = tuple(geo_prefixes or RAG_PREFIXES) + DUAL_PREFIXES
    if args.use_hyperbolic:
        from models_unified_geosign import Uni_Sign_Unified_GeoSign, GEOSIGN_PREFIXES
        model_class = Uni_Sign_Unified_GeoSign
        geo_prefixes = GEOSIGN_PREFIXES
    model = model_class(args=args)
    model.attach_diffusion(
        create_gaussian_diffusion(args.diffusion_steps, args.noise_schedule),
        create_gaussian_diffusion_ddim(
            args.diffusion_steps, args.ddim_steps, args.noise_schedule
        ),
        None,  # sampler needs the train diffusion; created just below
    )
    model.schedule_sampler = create_named_schedule_sampler(
        "uniform", model.train_diffusion
    )
    model.cuda()

    if args.slt_init:
        # an SLT checkpoint legitimately lacks the generation side + VAE
        load_partial(
            model, args.slt_init, "SLT init (mT5 + ST-GCN)",
            allowed_missing_prefixes=VAE_OWNED_PREFIXES
            + GEN_ADAPTER_PREFIXES + ("latent_pos_pe",) + geo_prefixes,
        )
    if args.finetune != "":
        # a unified checkpoint must provide everything except VAE-owned keys
        load_partial(
            model, args.finetune, "unified checkpoint",
            allowed_missing_prefixes=VAE_OWNED_PREFIXES + (
                geo_prefixes if (args.allow_plain_geosign_init or args.gen_head in ("momadiff", "dual", "tok")
                                 or model_class.__name__ in ("Uni_Sign_Unified_RAG", "Uni_Sign_Unified_SHuBERT"))
                else ()),
        )
    if args.gen_head == "dual":
        # the generation stream starts as a copy of the mT5 encoder loaded above (the SLT model), unless the
        # --finetune checkpoint already carries a trained stream (a later --resume restores everything anyway)
        has_stream = False
        if args.finetune:
            saved = torch.load(args.finetune, map_location="cpu")
            has_stream = any(k.startswith("gen_blocks.") for k in (saved["model"] if "model" in saved else saved))
            del saved
        if not has_stream:
            model.init_gen_stream(args.gen_stream_init)
        print(f"[DUAL] generation stream {sum(p.numel() for p in model.gen_blocks.parameters()) / 1e6:.1f} M "
              f"parameters, start = {'--finetune checkpoint' if has_stream else args.gen_stream_init}; "
              f"SLT side reads the retrieved clips: {args.retr_slt_read}")
    if args.gen_head == "tok":
        has_copy = False
        if args.finetune:
            saved = torch.load(args.finetune, map_location="cpu")
            has_copy = any(k.startswith("tok.decoder.") for k in (saved["model"] if "model" in saved else saved))
            del saved
        if args.tok_decoder == "copy" and not has_copy:
            model.sync_decoder_copy()           # the generation decoder starts from the SLT decoder loaded above
        n_tok = sum(p.numel() for n, p in model.tok.named_parameters() if not n.startswith("decoder."))
        print(f"[TOK] pose tokens: {model.pose_tok.sizes} codes (body, lhand, rhand), 4 frames per step, no face; "
              f"vocabulary {n_tok / 1e6:.2f} M parameters; decoder = {args.tok_decoder}"
              + (f" ({sum(p.numel() for p in model.tok.decoder.parameters()) / 1e6:.1f} M, start = "
                 f"{'--finetune checkpoint' if has_copy else 'the SLT decoder'})" if args.tok_decoder == "copy"
                 else ""))
        if model.gen_lora is not None:
            print(f"[LoRA] generation-only LoRA, rank {args.gen_lora_rank}, on the mT5 encoder"
                  + (" and decoder" if args.tok_decoder == "lora" else "")
                  + f": {sum(p.numel() for p in model.gen_lora.parameters()) / 1e6:.2f} M parameters")
    if args.gen_head == "momadiff":
        # order: --slt_init, --finetune, then the MoMADiff weights; the EMA copies start from whatever is live
        # unless the --finetune checkpoint already carried them (a later --resume restores everything anyway)
        has_ema = False
        if args.finetune:
            saved = torch.load(args.finetune, map_location="cpu")
            has_ema = any(k.startswith("moma_ema.") for k in (saved["model"] if "model" in saved else saved))
            del saved
        if args.gen_head_init:
            from models_unified_moma import load_momadiff_weights
            assert not args.latent_mean_path, "MoMADiff weights were trained on raw latents"
            load_momadiff_weights(model.moma, model.diff_head, args.gen_head_init)
            has_ema = False
        if not has_ema:
            model.sync_ema()
        print(f"[MoMA] head {sum(p.numel() for p in model.moma.parameters()) / 1e6:.1f} M parameters, dropout "
              f"{args.gen_head_dropout}, EMA {args.gen_ema_decay} per optimizer step, text drop {args.cond_drop_prob}"
              f", retrieval = {args.gen_rag_mode}"
              + (f" ({args.rag_key_tokens} key token(s) per word clip, no prefix, no copy loss)"
                 if args.gen_rag_mode == "keyframe" else ""))
        if model.gen_lora is not None:
            print(f"[LoRA] generation-only LoRA on the mT5 encoder, rank {args.gen_lora_rank}: "
                  f"{sum(p.numel() for p in model.gen_lora.parameters()) / 1e6:.2f} M parameters")
        from latent_cache import LatentCache, MergedLatentCache, cache_dir
        if args.merge_datasets and args.latent_cache == "auto":
            from datasets_merged import MERGED_DATASETS
            cpath = {n: cache_dir(n, args.t2p_max_length, args.frame_sampling) for n in MERGED_DATASETS}
            model.latent_cache, why = MergedLatentCache.open_if_valid(
                cpath, args.vae_checkpoint, args.t2p_max_length, args.frame_sampling)
        else:
            assert not args.merge_datasets or args.latent_cache in ("", "off"), "merged: --latent_cache auto or off"
            cpath = (cache_dir(args.dataset, args.t2p_max_length, args.frame_sampling)
                     if args.latent_cache == "auto" else args.latent_cache)
            model.latent_cache, why = ((None, "off") if cpath in ("", "off") else LatentCache.open_if_valid(
                cpath, args.vae_checkpoint, args.t2p_max_length, args.frame_sampling))
        print(f"[CACHE] ground-truth latents {cpath}: " + (
            f"used, {model.latent_cache.meta['n']} train sentences" if model.latent_cache is not None
            else f"not used ({why}); encoding online"))
    if args.rag_bank_dir:
        from models_unified_rag import LegibReadersUnified, RagBankUnified
        model.rag_bank = RagBankUnified(args.rag_bank_dir, model.latent_mean, model.latent_std,
                                        args.rag_max_tokens, args.rag_h2s_prob, dataset=args.dataset,
                                        pose_path=args.rag_pose_cache if args.retr_slt_read else "",
                                        slots_path=args.rag_slots, copy_w_path=args.rag_copy_unit_w)
        t2p_ds = t2p_train_loader.dataset
        if args.merge_datasets:     # names '<dataset>/<clip>' as MergedSignDataset gives them; bank_key routes them
            for ds_name, child in zip(t2p_ds.names, t2p_ds.datasets):
                c = model.rag_bank.coverage(f"{ds_name}/{child.raw_data[k]['name']}" for k in child.list)
                print(f"[RAG] {ds_name} train coverage {c:.1%}")
                assert c > 0.9, f"only {c:.1%} of {ds_name} train sentences found in the bank"
            cov = model.rag_bank.coverage(f"{n}/{c.raw_data[k]['name']}" for n, c in zip(t2p_ds.names, t2p_ds.datasets)
                                          for k in c.list)
        else:
            cov = model.rag_bank.coverage(t2p_ds.raw_data[k]["name"] for k in t2p_ds.list)
        assert cov > 0.9, f"only {cov:.1%} of {args.dataset} train sentences found in the bank (key prefix?)"
        print(f"[RAG] SLG bank {args.rag_bank_dir}: {len(model.rag_bank.tables)} sentences, "
              f"{model.rag_bank.lat.shape[0]} latent tokens, {args.dataset} train coverage {cov:.1%}; "
              f"copy {args.rag_copy_weight}, "
              f"full mask {args.rag_full_mask_prob}, retrieval drop {args.rag_retr_drop_prob}, "
              f"slots {args.rag_slots or 'off'}, legibility without retrieval {args.legib_noretr_prob}, "
              f"copy unit weights {args.rag_copy_unit_w or 'off'}, legibility contrast {args.legib_contrast}, "
              f"copy on retrieval-dropped rows {args.rag_copy_dropped}")
        if args.repa_weight > 0:
            teacher = ("frozen ST-GCN (= --slt_init)" if args.train_stage <= 2
                       else "the trainable ST-GCN under no_grad (stop-grad variant)")
            print(f"[REPA] weight {args.repa_weight}, layer {args.repa_layer}, target {args.repa_target} "
                  f"(standardization {args.repa_target_norm}), "
                  f"{'masked' if args.repa_mask_only else 'all valid'} slots; teacher = {teacher}")
        if args.legib_weight > 0 and args.legib_self_reader:
            pass    # built after the stage freezing below: it reads with the model's own frozen SLT side
        elif args.legib_weight > 0:
            if args.legib_reader_ckpt:
                from models_unified_shubert import LegibReaderSHuBERT
                model.legib = LegibReaderSHuBERT(args.legib_reader_ckpt, args, torch.device("cuda"))
                model.legib.map = {}
                print(f"[LEGIB] reader = frozen SHuBERT translator {args.legib_reader_ckpt} (all sentences)")
            else:
                model.legib = LegibReadersUnified(args.legib_map, args, torch.device("cuda"))
            print(f"[LEGIB] weight {args.legib_weight}, up to {args.legib_max} sentences per batch, "
                  f"{args.legib_steps} DDIM steps, {len(model.legib.map)} sentences with a held-out reader")
    if slt_rag:
        print(f"[RAG] SLT hints: {args.rag_mode}, top {args.rag_k}, train dropout {args.rag_dropout}")

    if args.use_hyperbolic:
        # Geo-Sign's alpha schedule is relative to the current stage.
        # Carrying the larger OpenASL step counter into How2Sign would clamp
        # alpha to 1 and silently disable the geometric objective. A true
        # resume later restores the counter along with all optimizer states.
        model.global_step.zero_()

    apply_stage_freezing(model, args.train_stage)
    if args.legib_weight > 0 and args.legib_self_reader:
        from models_unified_dual import LegibSelfReader
        if args.train_stage >= 2:
            model.legib = LegibSelfReader(frozen_reader_snapshot(model))
            who = "a FROZEN snapshot of the starting SLT side (mT5 trains in this stage)"
        else:
            model.legib = LegibSelfReader(model)
            who = "the model's own frozen SLT side"
        print(f"[LEGIB] reader = {who}; weight {args.legib_weight}, up to "
              f"{args.legib_max} sentences per batch, {args.legib_steps} DDIM steps")
    model.train()
    for parameter in model.parameters():
        if parameter.requires_grad:
            parameter.data = parameter.data.to(torch.float32)

    model_without_ddp = model
    if args.distributed:
        model = torch.nn.SyncBatchNorm.convert_sync_batchnorm(model)
        model = torch.nn.parallel.DistributedDataParallel(
            model, device_ids=[args.gpu], find_unused_parameters=True
        )
        model_without_ddp = model.module
    n_parameters = utils.count_parameters_in_MB(model_without_ddp)
    print(f"number of params: {n_parameters}M")

    steps_per_epoch = (
        min(len(t2p_train_loader), len(slt_train_loader))
        if joint else len(t2p_train_loader)
    )
    hyp_optimizer = None
    if args.use_hyperbolic:
        from geosign_training import create_geosign_optimizers
        optimizer, hyp_optimizer = create_geosign_optimizers(args, model_without_ddp)
    elif args.moma_recipe:
        trainable = [p for p in model_without_ddp.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(trainable, lr=args.lr, betas=(0.9, 0.95), weight_decay=args.weight_decay)
        print(f"[MoMA] recipe: AdamW lr {args.lr}, betas (0.9, 0.95), weight decay {args.weight_decay} on all "
              f"{len(trainable)} trainable tensors; warm-up {args.moma_warmup_steps} steps, then constant")
    else:
        optimizer = create_optimizer(args, model_without_ddp)
    if args.pose_encoder == "shubert" and args.shubert_lr_scale != 1.0:
        # SHuBERT's own SFT recipe trains the pose encoder at 0.1x the projection / mT5 rate; only matters when
        # the encoder is trainable (stage 3). Groups are split before the scheduler records the initial rates.
        enc_ids = {id(p) for p in model_without_ddp.shubert.parameters() if p.requires_grad}
        moved = 0
        for group in list(optimizer.param_groups):
            enc = [p for p in group["params"] if id(p) in enc_ids]
            if enc:
                group["params"] = [p for p in group["params"] if id(p) not in enc_ids]
                extra = {k: v for k, v in group.items() if k != "params"}
                extra.update(params=enc, lr=group["lr"] * args.shubert_lr_scale)
                optimizer.add_param_group(extra)
                moved += len(enc)
        print(f"[SHuBERT] {moved} encoder tensors at lr x {args.shubert_lr_scale}; "
              f"group lrs {[g['lr'] for g in optimizer.param_groups]}")
    lr_scheduler = torch.optim.lr_scheduler.LambdaLR(     # MoMADiff update_lr_warm_up, then its flat rate
        optimizer, lambda step: min(1.0, (step + 1) / (args.moma_warmup_steps + 1))
    ) if args.moma_recipe else get_scheduler(
        name="cosine",
        optimizer=optimizer,
        num_warmup_steps=int(
            args.warmup_epochs * steps_per_epoch
            / args.gradient_accumulation_steps
        ),
        num_training_steps=int(
            args.epochs * steps_per_epoch / args.gradient_accumulation_steps
        ),
    )
    model, optimizer, lr_scheduler = utils.init_deepspeed(
        args, model, optimizer, lr_scheduler
    )
    model_without_ddp = model.module.module
    if hyp_optimizer is not None:
        from geosign_training import patch_geosign_engine
        patch_geosign_engine(model)
    print(optimizer)

    output_dir = Path(args.output_dir)

    if args.eval:
        if utils.is_main_process():
            eval_model = _EvalShim(model_without_ddp, args)
            if merged_val_loaders is not None:
                print(json.dumps(evaluate_merged_validation(
                    args, merged_val_loaders, eval_model, model_without_ddp), indent=2))
                return
            model_without_ddp.default_task = "slt"
            if val_split == "dev":
                print("📄 SLT dev result")
                evaluate(args, slt_val_loader, eval_model, model_without_ddp,
                         phase="dev")
            print("📄 SLT test result")
            evaluate(args, slt_test_loader, eval_model, model_without_ddp,
                     phase="test")
            print(f"📄 T2P {val_split} diffusion loss")
            evaluate_t2p_loss(args, t2p_val_loader, eval_model)
            if not args.skip_slg_generation_val:
                evaluate_slg_generation(args, t2p_val_loader, model_without_ddp)
        return

    # ---- crash recovery: full-state resume (epoch granularity) ------------
    resume_dir = None
    if args.output_dir:
        resume_dir = output_dir / "resume_state"

    start_epoch = 0
    best_metric = float("-inf")
    best_slg_metric = float("inf")
    slg_protocol = slg_validation_protocol(args)
    if args.resume == "auto" and resume_dir is not None and (resume_dir / "latest").exists():
        # Collective DeepSpeed load on every rank: module weights (override
        # whatever --slt_init/--finetune seeded), per-rank ZeRO optimizer
        # shards and the lr scheduler. Requires the same world size as the
        # interrupted run.
        load_path, client_state = model.load_checkpoint(
            str(resume_dir),
            load_optimizer_states=True,
            load_lr_scheduler_states=True,
        )
        if load_path is None:
            raise RuntimeError(
                f"resume state at {resume_dir} exists but could not be "
                f"loaded — delete the directory to restart this stage"
            )
        start_epoch = int(client_state.get("epoch", 0))
        expected_sources = ['OpenASL', 'How2Sign'] if args.merge_datasets else [args.dataset]
        previous_sources = client_state.get('training_datasets', [args.dataset])
        if previous_sources != expected_sources:
            raise ValueError('Resume training datasets changed; use a fresh output directory '
                             'and --finetune for weights-only initialization')
        if hyp_optimizer is not None:
            from geosign_training import restore_geosign_optimizer
            restore_geosign_optimizer(client_state, hyp_optimizer)
        best_metric = restore_best_metric(client_state, args.dataset, val_split)
        if client_state.get('slg_validation_protocol') == slg_protocol:
            best_slg_metric = float(client_state.get('best_slg_metric', float('inf')))
        print(f"Resumed from {load_path}: continuing at epoch {start_epoch} "
              f"(best selection metric so far {best_metric:.4f})")
        if start_epoch >= args.epochs and best_metric == float("-inf"):
            print("No remaining epochs to validate on the new split. Existing "
                  "best_checkpoint.pth retains its original selection protocol; "
                  "use --eval to evaluate weights or extend --epochs to continue.")

    start_time = time.time()
    print(f"Start training stage {args.train_stage} for {args.epochs} epochs")
    for epoch in range(start_epoch, args.epochs):
        if args.distributed:
            t2p_train_sampler.set_epoch(epoch)
            if joint:
                slt_train_sampler.set_epoch(epoch)

        if not joint:
            model_without_ddp.default_task = "t2p"
            train_stats = train_one_epoch(
                args, model, t2p_train_loader, optimizer, epoch
            )
        else:
            train_stats = train_joint_epoch(
                args, model, slt_train_loader, t2p_train_loader,
                optimizer, epoch, wandb_run=wandb_run,
                hyp_optimizer=hyp_optimizer,
            )

        if args.smoke_steps:
            print(f'Smoke completed: {args.smoke_steps} microbatches; '
                  'no epoch validation or training checkpoint was saved.')
            break

        if args.output_dir:
            checkpoint_name = (
                "last_checkpoint.pth" if args.save_last_only
                else f"checkpoint_{epoch}.pth"
            )
            utils.save_on_master(
                {"model": unified_state_dict(model_without_ddp)},
                output_dir / checkpoint_name,
            )

        # All ranks wait here: rank-0 validation runs on the raw module (no
        # DDP/DeepSpeed collectives), so the other ranks must not race ahead
        # into the next epoch's collectives meanwhile.
        if args.distributed:
            torch.distributed.barrier()

        if utils.is_main_process():
            eval_model = _EvalShim(model_without_ddp, args)
            log_stats = {
                **{f"train_{k}": v for k, v in train_stats.items()},
                "epoch": epoch,
                "stage": args.train_stage,
                "n_parameters": n_parameters,
                "validation_split": val_split,
            }

            if not joint:
                # stage 1 selection: minimal T2P validation diffusion loss
                val_stats = evaluate_t2p_loss(args, t2p_val_loader, eval_model)
                selection = -val_stats["t2p_loss"]
                log_stats.update(val_stats)
                print(f"T2P {val_split} loss: {val_stats['t2p_loss']:.4f}")
            else:
                # stage 2/3 selection: SLT BLEU-4 on the requested split
                model_without_ddp.default_task = "slt"
                if args.merge_datasets:
                    merged_stats = evaluate_merged_validation(
                        args, merged_val_loaders, eval_model, model_without_ddp)
                    log_stats.update(merged_stats)
                    selection = merged_stats['slt_bleu4']
                else:
                    slt_stats = evaluate(
                        args, slt_val_loader, eval_model, model_without_ddp,
                        phase=val_split,
                    )
                    val_stats = evaluate_t2p_loss(args, t2p_val_loader, eval_model)
                    selection = slt_stats["bleu4"]
                    log_stats.update(
                        {f"slt_{k}": v for k, v in slt_stats.items()}
                    )
                    log_stats.update(val_stats)
                    print(f"SLT BLEU-4 ({val_split}): {slt_stats['bleu4']:.2f}  "
                          f"T2P {val_split} loss: {val_stats['t2p_loss']:.4f}")

            if not args.skip_slg_generation_val:
                slg_stats = (merged_stats if merged_val_loaders is not None else
                             evaluate_slg_generation(args, t2p_val_loader, model_without_ddp))
                log_stats.update(slg_stats)
                monitor = f'{args.dataset.lower()}_DTW_MPJPE2D_hand'
                if slg_stats[monitor] < best_slg_metric:
                    best_slg_metric = slg_stats[monitor]
                    if args.output_dir:
                        utils.save_on_master(
                            {'model': unified_state_dict(model_without_ddp),
                             'epoch': epoch, 'dataset': args.dataset,
                             'validation_split': val_split, 'selection_metric': monitor,
                             'selection_value': best_slg_metric,
                             'slg_validation_protocol': slg_protocol},
                            output_dir / 'best_slg_checkpoint.pth',
                        )
                print(f'Best SLG {monitor}: {best_slg_metric:.6f}')

            # Split-specific W&B/log keys keep new test curves distinguishable
            # from dev values in an existing resumed run.
            log_stats.update({f"{val_split}/{key}": value
                              for key, value in list(log_stats.items())
                              if key.startswith(("slt_", "t2p_", "slg_",
                                                 f'{args.dataset.lower()}_DTW_'))})

            if selection > best_metric:
                best_metric = selection
                if args.output_dir:
                    utils.save_on_master(
                        {"model": unified_state_dict(model_without_ddp),
                         "validation_split": val_split, "dataset": args.dataset,
                         "epoch": epoch, "selection_value": selection,
                         "selection_metric": "slt_bleu4" if joint else "negative_t2p_loss"},
                        output_dir / "best_checkpoint.pth",
                    )
            print(f"Best selection metric so far: {best_metric:.4f}")

            if wandb_run is not None:
                wandb_run.log(log_stats)

            if args.output_dir:
                with (output_dir / "log.txt").open("a") as f:
                    f.write(json.dumps(log_stats) + "\n")

        if args.distributed:
            torch.distributed.barrier()

        if resume_dir is not None:
            # Full-state snapshot for crash recovery (collective call on all
            # ranks). Write the new tag first; only afterwards does rank 0
            # prune the previous one — an interruption mid-save leaves
            # `latest` pointing at the still-complete older snapshot.
            # best_metric is rank 0's (the eval rank); DeepSpeed persists
            # rank 0's client_state, so the stale copies on other ranks
            # never reach disk.
            tag = f"epoch{epoch}"
            model.save_checkpoint(
                str(resume_dir),
                tag=tag,
                client_state={"epoch": epoch + 1, "best_metric": best_metric,
                              'training_datasets': (['OpenASL', 'How2Sign']
                                                    if args.merge_datasets else [args.dataset]),
                              "validation_split": val_split,
                              "best_slg_metric": best_slg_metric,
                              "slg_validation_protocol": slg_protocol,
                              **({'hyp_optimizer': hyp_optimizer.state_dict()}
                                 if hyp_optimizer is not None else {})},
            )
            if utils.is_main_process():
                for old in resume_dir.glob("epoch*"):
                    if old.is_dir() and old.name != tag:
                        shutil.rmtree(old, ignore_errors=True)

    total_time = time.time() - start_time
    print("Training time {}".format(
        str(datetime.timedelta(seconds=int(total_time)))
    ))
    if wandb_run is not None:
        wandb_run.finish()


def train_joint_epoch(args, model, slt_loader, t2p_loader, optimizer, epoch,
                      wandb_run=None, hyp_optimizer=None):
    """One epoch of mixed-task training: each optimizer step consumes one SLT
    batch and one T2P batch; the weighted sum backpropagates once, so every
    trainable parameter participates every step (DeepSpeed-safe)."""
    model.train()
    metric_logger = utils.MetricLogger(delimiter="  ")
    metric_logger.add_meter(
        "lr", utils.SmoothedValue(window_size=1, fmt="{value:.6f}")
    )
    header = "Joint Epoch: [{}/{}]".format(epoch, args.epochs)
    print_freq = 10
    optimizer.zero_grad()
    if hyp_optimizer is not None:
        hyp_optimizer.zero_grad(set_to_none=True)

    class _SizedZip:
        """zip() with a __len__, so MetricLogger.log_every can show ETA."""

        def __init__(self, a, b):
            self.a, self.b = a, b

        def __iter__(self):
            return zip(self.a, self.b)

        def __len__(self):
            return min(len(self.a), len(self.b))

    paired = _SizedZip(slt_loader, t2p_loader)

    nonfinite_streak = 0
    gradient_skips = 0
    for step, (slt_batch, t2p_batch) in enumerate(
        metric_logger.log_every(paired, print_freq, header)
    ):
        slt_src, slt_tgt = slt_batch
        t2p_src, t2p_tgt = t2p_batch
        move_src_input_to_device(slt_src, model)
        move_src_input_to_device(t2p_src, model)

        # single wrapped forward covering both tasks (DDP-safe)
        joint_out = model(
            slt_src, slt_tgt, task="joint",
            t2p_src_input=t2p_src, t2p_tgt_input=t2p_tgt,
            slt_weight=args.slt_loss_weight,
            t2p_weight=args.t2p_loss_weight,
        )
        total_loss = joint_out["loss"]
        loss_value = total_loss.item()

        nonfinite_streak = handle_nonfinite_loss(
            args, loss_value, step, epoch, nonfinite_streak,
            slt_src, slt_tgt,
            extra={
                "t2p_src_input": t2p_src,
                "t2p_tgt_input": t2p_tgt,
                "slt_loss": joint_out["slt_loss"].item(),
                "t2p_loss": joint_out["t2p_loss"].item(),
            },
        )
        if nonfinite_streak:
            if hyp_optimizer is not None:
                from vendor.geosign.training_helpers import _discard_accumulated_step
                _discard_accumulated_step(model, hyp_optimizer)
            continue

        model.backward(total_loss)
        if hyp_optimizer is not None:
            from geosign_training import step_geosign
            if not step_geosign(model, model.module.module, hyp_optimizer):
                gradient_skips += 1
                print(f'Geo-Sign: skipped non-finite gradient update at step {step}')
                if gradient_skips > args.max_nonfinite_skips:
                    raise FloatingPointError('Too many non-finite geometric gradient updates')
                continue
        else:
            model.step()

        metric_logger.update(
            loss=loss_value,
            slt_loss=joint_out["slt_loss"].item(),
            t2p_loss=joint_out["t2p_loss"].item(),
            **{k: v.item() for k, v in joint_out.items()
               if k.startswith("t2p_") and k != "t2p_loss" and torch.is_tensor(v)},
        )
        metric_logger.update(lr=optimizer.param_groups[0]["lr"])
        geo_stats = {key: joint_out[key].item()
                     for key in ('ce_loss', 'margin_loss', 'alpha', 'curvature',
                                 'temperature', 'effective_margin', 'hyp_sim_mean')
                     if key in joint_out}
        if geo_stats:
            metric_logger.update(**geo_stats)

        if wandb_run is not None and step % print_freq == 0:
            wandb_run.log({
                "step/loss": loss_value,
                "step/slt_loss": joint_out["slt_loss"].item(),
                "step/t2p_loss": joint_out["t2p_loss"].item(),
                "step/lr": optimizer.param_groups[0]["lr"],
                "step/global_step": epoch * len(paired) + step,
                **{f'step/{key}': value for key, value in geo_stats.items()},
            })

        if args.smoke_steps and step + 1 >= args.smoke_steps:
            if hyp_optimizer is not None:
                print(f'Geo-Sign successful optimizer updates: '
                      f'{model.module.module.global_step.item()}')
            break

    metric_logger.synchronize_between_processes()
    print("Averaged stats:", metric_logger)
    return {k: meter.global_avg for k, meter in metric_logger.meters.items()}


if __name__ == "__main__":
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    parsed_args = get_unified_args_parser().parse_args()
    validate_args(parsed_args)
    if parsed_args.output_dir:
        Path(parsed_args.output_dir).mkdir(parents=True, exist_ok=True)
    main(parsed_args)
