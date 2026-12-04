#!/bin/bash
# Generate MiniMax-H3 videos with SGLang: start `sglang serve` on one GPU, run every job in a JSONL file, stop.
#
#   CUDA_VISIBLE_DEVICES=<one GPU> bash serve/sglang_generate.sh <quality|fast> <jobs.jsonl>
#
#   quality  bf16, 50 steps: the same model computation as diffusers/GH200, about 280 s per 480x320 6 s video on an
#            RTX A6000 (experiments/I01_consumer_gpu). On Miyabi it is slow (120-244 s); use gen/generate.py (42 s) there.
#   fast     int8 (ConvRot) + LightX2V 4-step Turbo LoRA: about 35 s per video on an A6000, 6 s on a Miyabi GH200. Fine
#            details (skin, sleeves, background) differ from the 50-step video; the motion and the task stay the same.
#
# Jobs: one JSON object per line, keys as serve/sglang_client.py (prompt, out, image, seconds, seed, height, width).
# How the weights are placed is chosen from the GPU's memory: >= 90 GB (GH200, see below),
# >= 40 GB (A6000) keeps 20 of its 50 layers there and streams the rest, smaller (24 GB) streams them all (untested).
# Runs inside the minimax-h3-sglang pixi environment of Demo-ICL-RFMs (its pyproject.toml: sglang, ffmpeg, ninja and
# the CUDA 13 toolkit): pixi run -e minimax-h3-sglang generate <quality|fast> <jobs.jsonl>. Needs the MiniMax-H3
# FL2VA/ weights in $HF_HOME and, for fast, the LoRA in $MINIMAX_H3_STORAGE/loras/. See serve/README.md.
# Logs: <jobs>.server.log, <jobs>.client.log.
# The server's own warmup (a 1344x768 request) is off (--warmup-mode off): the first job warms the kernels up instead.
# SGLANG_EXTRA_FLAGS adds `sglang serve` flags.
set -uo pipefail
mode=$1; jobs=$(realpath "$2")
repo=$(cd "$(dirname "$0")/.." && pwd)
cd "$repo"
: "${HF_HOME:?set HF_HOME (in Demo-ICL-RFMs: source load_env.sh)}"
tools=${CONDA_PREFIX:?run this inside the minimax-h3-sglang pixi environment}
export CUDA_HOME="$tools"
export CPATH="$tools/targets/$(uname -m | sed 's/aarch64/sbsa/')-linux/include" LIBRARY_PATH="$tools/targets/$(uname -m | sed 's/aarch64/sbsa/')-linux/lib:$tools/lib"
# Miyabi's login environment sets CC/CXX to NVIDIA HPC SDK's nvc/nvc++, which reject gcc flags in SGLang/Triton's JIT
# builds ("nvc-Error-Unknown switch: -Wno-psabi"); use the system gcc everywhere.
export CC=gcc CXX=g++
log=${jobs%.jsonl}

gpu=${CUDA_VISIBLE_DEVICES:-0}
mem=$(nvidia-smi -i "${gpu%%,*}" --query-gpu=memory.total --format=csv,noheader,nounits)
attn=fa  # FlashAttention (FA3's Sm80 path on Ampere)
if [ "$mem" -ge 90000 ]; then
  # GH200 on Miyabi: the job's host memory is capped at 100 GiB, and streaming the 62 GB text encoder layer by layer
  # (pinned + mapped host copies) pushed it over the cap during decoding (the worker was killed). So the text encoder
  # is read from the checkpoint onto the GPU only when used (snapshot-offload). The int8 DiT (34 GB) stays on the GPU;
  # the bf16 one (62 GB) does not fit next to the text encoder, so quality streams half of its layers.
  if [ "$mode" = fast ]; then
    # Loading the bf16 DiT and quantizing it on the fly needs a full host copy (the worker was killed at load), so read
    # Comfy-Org's pre-quantized files instead: int8 AdaLN-pruned DiT (21 GB) + int8 text encoder (27 GB), all resident.
    comfy=$(ls -d "$HF_HOME"/hub/models--Comfy-Org--MiniMax-H3/snapshots/*/ 2>/dev/null | head -1)
    [ -n "$comfy" ] || { echo "missing Comfy-Org/MiniMax-H3 int8 files (download Comfy-Org/MiniMax-H3 into $HF_HOME)"; exit 1; }
    place="--performance-mode memory --component-residency dit=resident text_encoder=resident"
    place+=" --component-weights-paths.transformer ${comfy}diffusion_models/minimax_h3_fl2va_pruned_int8_convrot.safetensors"
    place+=" --component-weights-paths.text_encoder ${comfy}text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors"
  else
    place="--performance-mode memory --component-residency text_encoder=snapshot-offload --layerwise-offload-components dit --dit-offload-prefetch-size 1 --dit-layerwise-resident-layers 25"
  fi
  # Miyabi's aarch64 sgl_kernel has no FA3 ("Can not import FA3 in sgl_kernel"); attention is a small share at 480x320
  [ "$(uname -m)" = aarch64 ] && attn=torch_sdpa
elif [ "$mem" -ge 40000 ]; then
  place="--performance-mode memory --layerwise-offload-components dit,text_encoder --dit-offload-prefetch-size 1 --dit-layerwise-resident-layers 20"
else
  place="--performance-mode memory --layerwise-offload-components dit,text_encoder --dit-offload-prefetch-size 1 --dit-layerwise-resident-layers 0"
fi
case $mode in
  quality) flags="--attention-backend $attn"; steps=50 ;;
  fast)    lora="$MINIMAX_H3_STORAGE/loras/minimax_h3_fl2v_turbo_4step_v0.1.safetensors"
           [ -f "$lora" ] || { echo "missing $lora (see serve/README.md)"; exit 1; }
           # LightX2V's LoRA omits its alpha (8); merge-mode auto keeps a distilled LoRA from being rounded away
           quant="--quantization convrot_int8"; [ "$mem" -ge 90000 ] && quant=""  # GH200: already int8 files
           flags="--attention-backend $attn $quant --lora-path $lora --lora-nickname turbo4 --lora-scale 1.0 --lora-alpha 8 --lora-merge-mode auto"
           steps=5 ;;   # 4 evaluations = 5 sigma grid points
  *) echo "mode must be quality or fast"; exit 1 ;;
esac

port=$(python -c "import socket; s = socket.socket(); s.bind(('127.0.0.1', 0)); print(s.getsockname()[1])")
echo "$(date '+%F %T') $mode on GPU $gpu (${mem} MiB), port $port: $place $flags" | tee "$log.client.log"
t0=$(date +%s)
sglang serve --model-path MiniMaxAI/MiniMax-H3 --model-variant fl2va --host 127.0.0.1 --port "$port" \
  --enable-torch-compile false --warmup-mode off $place $flags ${SGLANG_EXTRA_FLAGS:-} > "$log.server.log" 2>&1 &
pid=$!
until curl -sf "http://127.0.0.1:$port/v1/models" > /dev/null 2>&1; do
  kill -0 $pid 2>/dev/null || { echo "server died while loading, see $log.server.log" | tee -a "$log.client.log"; exit 1; }
  sleep 5
done
echo "server ready after $(( $(date +%s) - t0 )) s" | tee -a "$log.client.log"
python serve/sglang_client.py "$jobs" "$port" "$steps" --stats "$log.stats.jsonl" 2>&1 | tee -a "$log.client.log"
rc=${PIPESTATUS[0]}
kill $pid; sleep 10; kill -9 $pid 2>/dev/null
echo "done rc=$rc" | tee -a "$log.client.log"
exit $rc
