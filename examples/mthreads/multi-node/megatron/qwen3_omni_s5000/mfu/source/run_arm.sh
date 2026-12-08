#!/bin/bash
# Three-arm S13 (predictions locked in 78384bd before any of these ran; champion 82.5 s):
#   A  18/30, no recompute, gloo transport, no overlap   -> cost of the gloo transport alone
#   C  interleaved 9/15 x2, windowed MoE recompute, gloo, overlap_p2p  -> the original S13
# A, C and C2 (r234/r236/r238) were launched as gloo and ran on TCP: the launcher only exported
# QWEN_P2P_TRANSPORT inside its P2P_DICT block. A2 and C3 are the same arms after that fix; the
# evidence that they are on gloo is the log line "QWEN_P2P_IMPL ... isend=qwen_gloo_p2p".
# Usage: ARM=A|A2|C|C3 bash run_arm.sh <node_rank 0|1> [STEPS]
# Arm A must NOT get QWEN_P2P_DICT: without overlap Megatron's non-interleaved schedule takes the
# list path (reqs.extend), a dict there fails with "'dict' object has no attribute 'extend'".
set -u
R=/mnt/his_test/shanzhiyu/qwen_omni_repro_20261201
NODE_RANK="$1"
STEPS="${2:-8}"
ARM="${ARM:-A}"
STREAMS=0
case "$ARM" in
  A)  TRIAL=r234_gloo_ctl;    PORT=30221; VP="";                     OVER=0; LAYOUT=uneven3; RECOMP=none; MOE_WINDOW=0 ;;
  A2) TRIAL=r239_gloo_ctl2;   PORT=30231; VP="";                     OVER=0; LAYOUT=uneven3; RECOMP=none; MOE_WINDOW=0 ;;
  C)  TRIAL=r236_vp_gloo_ov;  PORT=30225; VP='Et*9|t*15|t*9|t*15L'; OVER=1; LAYOUT=even;    RECOMP=moe;  MOE_WINDOW=1 ;;
  C2) TRIAL=r238_vp_gloo_ov2; PORT=30229; VP='Et*9|t*15|t*9|t*15L'; OVER=1; LAYOUT=even;    RECOMP=moe;  MOE_WINDOW=1; STREAMS=1 ;;
  C3) TRIAL=r240_vp_gloo_ov3; PORT=30233; VP='Et*9|t*15|t*9|t*15L'; OVER=1; LAYOUT=even;    RECOMP=moe;  MOE_WINDOW=1; STREAMS=1 ;;
  *) echo "unknown ARM=$ARM (A, A2, C, C2, C3; B is not runnable: Megatron disables overlap_p2p_comm without a virtual pipeline)" >&2; exit 2 ;;
esac
export GLOO_STREAMS="$STREAMS"
export IN_CONTAINER=0 VARIANT="$TRIAL" NNODE=2 PORT="$PORT" TRIAL="$TRIAL" \
       MB_PER_RANK=64 RECOMP="$RECOMP" MOE_WINDOW="$MOE_WINDOW" EP=4 LAYOUT="$LAYOUT" ROUTER_DTYPE=bf16 \
       NO_COREATTN_RECOMP=1 VIT_CKPT=1 TCP_ASYNC=1 SECCOMP=unconfined SKIP_RANK1=1 GLOO_P2P=1 \
       OVERLAP_P2P="$OVER" P2P_TRANSPORT=gloo FAULTHANDLER=1 P2P_TRACE=1 \
       STEPS="$STEPS" NODE_RANK="$NODE_RANK" MASTER_ADDR=10.121.32.16 \
       QWEN_IMAGE=dockerhub.kubekey.local/his-test/training-suite:v2.2.0
[[ -n "$VP" ]] && export VP_LAYOUT="$VP"
mkdir -p /tmp/launch
cd "$R" || exit 2
setsid nohup bash source/launch_pp.sh > "/tmp/launch/${TRIAL}.n${NODE_RANK}.log" 2>&1 < /dev/null &
sleep 3
echo "started $TRIAL node $NODE_RANK pid $!"
