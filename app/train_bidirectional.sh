#!/usr/bin/env bash
# Training of the bidirectional model the app serves (sign -> text and text -> sign in one checkpoint).
#   bash app/train_bidirectional.sh A 0        # phase A: OpenASL, 30 epochs, on GPU 0
#   bash app/train_bidirectional.sh B 0        # phase B: How2Sign, 30 epochs, from the best checkpoint of phase A
#   bash app/train_bidirectional.sh eval 0 24  # back-translation score of phase-B epoch 24 on the How2Sign test set
# The sign -> text side (pose encoder + mT5) is loaded from $SLT and stays frozen; only the text -> sign head is
# trained (train_unified.py --train_stage 1). Phase B adds the legibility loss: the frozen sign -> text side reads
# the generated motion and its translation loss is back-propagated into the generator.
# One GPU, batch 64, 20-27 GB of GPU memory. On an NVIDIA L40S: phase A about 4 h (8 min / epoch), phase B about
# 2.5 h (5 min / epoch).
set -euo pipefail
PHASE=${1:?A | B | eval}; GPU=${2:?gpu index}; EPOCH=${3:-best}
O=${SIGN_APP_OUT:-/data/hwu/Uni_sign_repo/out}                                   # checkpoints, retrieval bank, outputs
V=${SIGN_APP_VAE:-/data/hwu/momadiff_repo/checkpoints/how2sign/kl_vae_h2s_openasl_pose2d}   # frozen pose VAE
R=$O/signrag_retrieval
D=${TRAIN_OUT:-$O/slt2slg_bidirectional}                                         # this training's output folder
SLT=$R/rft/shubert/screen/bleu_154_t07_s43/best_checkpoint.pth                   # trained sign -> text model (frozen)
cd "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1

COMMON="--train_stage 1 --epochs 30 --task SLT --dtype fp32 --batch-size 64 --gradient-accumulation-steps 1
  --lr 1e-4 --weight-decay 0.02 --moma_recipe --moma_warmup_steps 2000 --gradient-clipping 0
  --skip_nonfinite_loss --val_split test --resume auto --cudnn_fast
  --gen_head momadiff --gen_rag_mode prefix --gen_ema_decay 0.999 --gen_head_dropout 0.2
  --diff_adaln upstream --cond_drop_prob 0.3 --rag_full_mask_prob 0 --rag_retr_drop_prob 0.1
  --pose_encoder shubert --slt_init $SLT
  --vae_checkpoint $V/net_best_hand.pth --vae_mean_path $V/meta/mean.npy --vae_std_path $V/meta/std.npy
  --rag_bank_dir $R/rag_bank --skip_slg_generation_val"

case $PHASE in
  A) mkdir -p $D/A
     deepspeed --include localhost:$GPU --master_port ${PORT:-29720} train_unified.py $COMMON \
       --dataset OpenASL --output_dir $D/A ;;
  B) mkdir -p $D/B
     deepspeed --include localhost:$GPU --master_port ${PORT:-29720} train_unified.py $COMMON \
       --dataset How2Sign --output_dir $D/B --finetune $D/A/best_checkpoint.pth \
       --rag_slots $R/rag_bank_slots/slots_h2s.pkl \
       --legib_weight 1 --legib_self_reader --legib_max 8 --legib_steps 4 ;;
  eval) [ $EPOCH = best ] && CK=$D/B/best_checkpoint.pth || CK=$D/B/checkpoint_$EPOCH.pth
     CUDA_VISIBLE_DEVICES=$GPU python back_translation_eval.py --dtype fp32 --dataset How2Sign --task SLT --split test \
       --batch-size 8 --max_length 400 --mode gen --gen_head momadiff --gen_pose_encoder shubert --use_ema \
       --gen_sampler ancestral --diff_adaln upstream --gen_rag_mode prefix --rag_bank_dir $R/rag_bank \
       --rag_slots $R/rag_bank_slots/slots_h2s.pkl \
       --slt_checkpoint $O/how2sign_pose_only/how2sign_pose_only_slt.pth \
       --vae_checkpoint $V/net_best_hand.pth --vae_mean_path $V/meta/mean.npy --vae_std_path $V/meta/std.npy \
       --unified_checkpoint $CK --output_dir $D/B/backtrans/ep_$EPOCH ;;
  *) echo "unknown phase $PHASE (A | B | eval)"; exit 1 ;;
esac
