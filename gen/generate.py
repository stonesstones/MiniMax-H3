"""Text (+ optional first/last frame, or references) to video+audio with MiniMax-H3 on one GH200.

The Qwen3-VL conditioner (62 GB) and the transformer (62 GB) do not fit in host RAM together: a GH200 node
shows ~212 GB in `free`, but ~95 GB of that is the GPU's HBM, so the CPU side has ~120 GB. Generation therefore
runs in two stages in one process:
  1. encode every prompt with the conditioner, then delete it;
  2. load the transformer and VAEs and generate every video from the saved encodings.

Usage:
  python generate.py --prompt "..." --out out.mp4 [--image first.png | --references a.png b.mp4 c.wav]
  python generate.py --jobs jobs.jsonl      # one JSON object per line, keys as the flags below
"""
import argparse
import dataclasses
import gc
import json
import os
import time

import torch
from diffusers import ComponentsManager, ModularPipeline, SequentialPipelineBlocks
from diffusers.utils import load_image
from diffusers.modular_pipelines.minimax_h3 import (
    MiniMaxH3AudioReference,
    MiniMaxH3ImageReference,
    MiniMaxH3VideoReference,
)
from diffusers.utils.export_utils import encode_video

REPO = "MiniMaxAI/MiniMax-H3"

p = argparse.ArgumentParser()
p.add_argument("--jobs", help="JSONL file of jobs; overrides the single-job flags")
p.add_argument("--prompt")
p.add_argument("--out", default="out.mp4")
p.add_argument("--image", help="first frame (path or URL); switches to fl2va")
p.add_argument("--last_image", help="last frame (path or URL); switches to fl2va")
p.add_argument("--references", nargs="+", help="ordered image/video/audio files (<Picture i>, <Video i>, <Audio i>); switches to ref2va")
p.add_argument("--video_reference_audio", type=int, default=1,
               help="0 drops the soundtrack of video references (encoding it fails in flash attention as of 11-18)")
p.add_argument("--seconds", type=float, default=5.0, help="5 to 15")
# 480x320 (3:2) is Zero-WAM's ICL input size (icl_width x icl_height); multiples of 32.
p.add_argument("--height", type=int, default=320)
p.add_argument("--width", type=int, default=480)
p.add_argument("--steps", type=int, default=50)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--attn", default="_flash_3_hub", help='"_flash_3_hub" or "native" (SDPA)')
# For GPUs smaller than 80 GB (experiments/I01_consumer_gpu). Defaults keep the GH200 behaviour.
p.add_argument("--offload", default="auto", choices=["auto", "group"],
               help="auto: ComponentsManager moves whole components; group: stream the transformer block by block "
                    "(and the conditioner layer by layer) from CPU RAM, for 24-48 GB GPUs")
p.add_argument("--quant", default="none", choices=["none", "int8"],
               help="int8: torchao int8 weight-only for the transformer and the conditioner, quantized at load")
p.add_argument("--device", default="cuda")
p.add_argument("--split_gpus", type=int, default=0,
               help="N > 0: spread the transformer (and the conditioner) over N GPUs with device_map='auto' and keep "
                    "them resident (no offload); the video VAE streams from CPU onto cuda:0")
p.add_argument("--max_gpu_gb", default="21",
               help="per-GPU weight budget for --split_gpus, one number or one per GPU (e.g. 14,22: cuda:0 also "
                    "decodes the video)")
p.add_argument("--lora", help="few-step PEFT LoRA file in diffusers keys (lightx2v/Minimax-h3-Turbo, e.g. the FL2VA "
                              "4-step v0.1 one), fused into the transformer; set the jobs' steps to its NFE + 1")
p.add_argument("--lora_alpha", type=float, default=8, help="LoRA alpha (lightx2v's default is 8)")
p.add_argument("--no_audio", action="store_true",
               help="skip decoding the soundtrack and write a silent MP4 (H3 still denoises audio jointly with video)")
p.add_argument("--barrier", help="DIR:N:I - after loading, create DIR/ready.I and wait until N ready files exist, so that "
                                 "N processes (one per GPU) generate at the same time")
p.add_argument("--pdd", help="few-step PDD LoRA file (alibaba-pai/MiniMax-H3-Acc-LoRAs, e.g. the FL2VA 8-step one); "
                             "overrides every job's steps with what the LoRA was distilled for")
p.add_argument("--stats", help="append one JSON line per video (seconds, peak GPU memory) to this file")
args = p.parse_args()

RUN_FLAGS = ("jobs", "attn", "offload", "quant", "device", "stats", "split_gpus", "max_gpu_gb", "pdd", "lora", "lora_alpha", "barrier", "no_audio")
defaults = {k: v for k, v in vars(args).items() if k not in RUN_FLAGS}
if args.jobs:
    jobs = [{**defaults, **json.loads(line)} for line in open(args.jobs) if line.strip()]
else:
    jobs = [defaults]
if any(j["references"] for j in jobs):
    workflow = "ref2va"
elif any(j["image"] or j["last_image"] for j in jobs):
    workflow = "fl2va"
else:
    workflow = "t2va"
transformer_name = "transformer_ref" if workflow == "ref2va" else "transformer"
REFERENCE_TYPES = {
    MiniMaxH3VideoReference: (".mp4", ".mov", ".webm", ".mkv", ".avi"),
    MiniMaxH3AudioReference: (".wav", ".mp3", ".flac", ".m4a", ".ogg"),
}


def host_mem():
    info = dict(line.split(":", 1) for line in open("/proc/meminfo"))
    return f"host MemAvailable {int(info['MemAvailable'].split()[0]) / 2**20:.0f} GB"


def call_kwargs(job):
    kw = dict(
        prompt=job["prompt"],
        num_frames=round(job["seconds"] * 24),
        height=job["height"],
        width=job["width"],
        num_inference_steps=job["steps"],
    )
    for k in ("image", "last_image"):
        if job[k]:
            kw[k] = load_image(job[k])
    if job["references"]:
        kw["references"] = [load_reference(r, job["video_reference_audio"]) for r in job["references"]]
    return kw


def load_reference(path, keep_audio=True):
    for cls, exts in REFERENCE_TYPES.items():
        if path.lower().endswith(exts):
            ref = cls.from_file(path)
            if cls is MiniMaxH3VideoReference and not keep_audio:
                ref = dataclasses.replace(ref, audio=None)
            return ref
    return MiniMaxH3ImageReference.from_file(path)


def int8_config(lib, keep_bf16):
    from torchao.quantization import Int8WeightOnlyConfig

    return lib.TorchAoConfig(Int8WeightOnlyConfig(version=2), modules_to_not_convert=keep_bf16)


def load_big(component):
    """One of the two large components: int8 at load with --quant int8 (diffusers MiniMax-H3 docs, 24-32 GB
    recipe), spread over GPUs with --split_gpus."""
    kw = dict(dtype=torch.bfloat16)
    if args.split_gpus:
        budget = [float(x) for x in args.max_gpu_gb.split(",")]
        budget = budget * args.split_gpus if len(budget) == 1 else budget
        if component == "text_encoder":  # stage 1 decodes nothing, so every GPU can take the largest budget
            budget = [max(budget)] * args.split_gpus
        kw.update(device_map="auto", max_memory={i: f"{budget[i]}GiB" for i in range(args.split_gpus)})
    if component == "text_encoder":
        import transformers

        if args.quant == "int8":
            kw["quantization_config"] = int8_config(transformers, [
                "model.visual", "model.language_model.embed_tokens", "model.language_model.norm", "lm_head"])
        return transformers.Qwen3VLForConditionalGeneration.from_pretrained(REPO, subfolder="text_encoder", **kw)
    import diffusers

    if args.quant == "int8":
        kw["quantization_config"] = int8_config(diffusers, [
            "proj_in", "audio_proj_in", "context_embedder", "time_embedder", "time_proj",
            "token_refiner", "norm_out", "proj_out", "audio_proj_out"])
    return diffusers.MiniMaxH3Transformer3DModel.from_pretrained(REPO, subfolder=component, **kw)


def load(pipe, big):
    """load_components, with the big component loaded by load_big when it is quantized or split."""
    if args.quant != "none" or args.split_gpus:
        pipe.update_components(**{big: load_big(big)})
        pipe.load_components(names=[n for n in pipe.pretrained_component_names if n != big], dtype=torch.bfloat16)
    else:
        pipe.load_components(dtype=torch.bfloat16)


def stream_from_cpu(module, offload_type):
    from diffusers.hooks import apply_group_offloading

    module.requires_grad_(False)  # int8 tensors cannot serve the autograd path
    kw = dict(onload_device=torch.device(args.device), offload_device=torch.device("cpu"), use_stream=True)
    if offload_type == "block_level":
        kw["num_blocks_per_group"] = 1
    apply_group_offloading(module, offload_type=offload_type, **kw)


def add_pdd(transformer):
    """Few-step LoRA plus per-interval output heads (gen/vendor/minimax_h3_pdd.py); returns the steps to run."""
    import sys

    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "vendor"))
    from minimax_h3_pdd import LoRALinear, apply_pdd_lora

    heads = {n: getattr(transformer, n).weight.device for n in ("proj_out", "audio_proj_out")}
    nfe = apply_pdd_lora(transformer, args.pdd, rest.scheduler.config.shift, rest.audio_scheduler.config.shift)
    if args.split_gpus:  # device_map placed the backbone already; the new parameters start on the CPU
        for m in transformer.modules():
            if isinstance(m, LoRALinear):
                m.to(m.base.weight.device)
        for n, device in heads.items():
            getattr(transformer, n).to(device)
    return nfe + 1  # the scheduler counts the terminal sigma


def add_lora(transformer):
    """Fuse a PEFT LoRA into the transformer (as lightx2v's inference_minimax_h3.py does), so it costs nothing per step."""
    from peft import LoraConfig
    from safetensors.torch import load_file

    state = load_file(args.lora)
    rank = next(v.shape[0] for k, v in state.items() if ".lora_A." in k)
    targets = sorted({k.split(".lora_")[0].split(".", 2)[-1] for k in state})  # e.g. attn.to_q, ff.net.2
    suffixes = sorted({s for s in ("to_q", "to_k", "to_v", "to_out.0", "ff.net.0.proj", "ff.net.2")
                       if any(t.endswith(s) for t in targets)})
    transformer.add_adapter(LoraConfig(r=rank, lora_alpha=args.lora_alpha, init_lora_weights=False,
                                       target_modules=suffixes, use_rslora=False))
    result = transformer.load_state_dict(state, strict=False)
    missing = [k for k in result.missing_keys if ".lora_" in k]
    if result.unexpected_keys or missing:
        raise SystemExit(f"LoRA does not match: unexpected {result.unexpected_keys[:3]}, missing {missing[:3]}")
    transformer.set_adapters("default", weights=1.0)
    transformer.fuse_lora(lora_scale=1.0, safe_fusing=True, adapter_names=["default"])
    transformer.unload_lora()
    print(f"fused LoRA {args.lora}: {len(state)} tensors, rank {rank}, alpha {args.lora_alpha}", flush=True)


def required_inputs(pipe, kw):
    names = {i.name for i in pipe.blocks.inputs}
    return {k: v for k, v in kw.items() if k in names}


blocks = ModularPipeline.from_pretrained(REPO).blocks.get_workflow(workflow)
# The conditioner needs `keyframes` from the resize step in fl2va, so it gets that step too (the rest repeats it).
enc_blocks = {"text_encoder": blocks.sub_blocks.pop("text_encoder")}
if "before_encode" in blocks.sub_blocks:
    enc_blocks = {"before_encode": blocks.sub_blocks["before_encode"], **enc_blocks}
enc_blocks = SequentialPipelineBlocks.from_blocks_dict(enc_blocks)

# Stage 1: prompts -> encodings.
t0 = time.time()
conditioner = enc_blocks.init_pipeline(REPO)
load(conditioner, "text_encoder")
if args.split_gpus:
    pass  # already placed by device_map
elif args.offload == "group":
    stream_from_cpu(conditioner.text_encoder.model, "leaf_level")
else:
    conditioner.text_encoder.to(args.device)
states = [conditioner(**required_inputs(conditioner, call_kwargs(j))) for j in jobs]
del conditioner
gc.collect()
torch.cuda.empty_cache()
print(f"[stage1] encoded {len(jobs)} prompts in {time.time() - t0:.0f}s, {host_mem()}", flush=True)

# Stage 2: encodings -> videos.
t0 = time.time()
manager = ComponentsManager()
rest = blocks.init_pipeline(REPO, components_manager=None if args.offload == "group" or args.split_gpus else manager)
load(rest, transformer_name)
if args.lora:
    if args.quant != "none":
        raise SystemExit("--lora fuses into bf16 weights; use it without --quant")
    add_lora(getattr(rest, transformer_name))
if args.pdd:
    steps = add_pdd(getattr(rest, transformer_name))
    for job in jobs:
        job["steps"] = steps
# load_components only logs a failed component, so stop here instead of failing mid-pipeline.
missing = [n for n in (transformer_name, "vae", "audio_vae", "scheduler", "audio_scheduler") if getattr(rest, n, None) is None]
if missing:
    raise SystemExit(f"components failed to load: {missing} (HF_HUB_OFFLINE=1 breaks sharded loading)")
if args.split_gpus:
    # The video VAE (10 GB) does not fit next to the transformer; it is used briefly, so stream it layer by layer.
    from diffusers.hooks import apply_group_offloading

    apply_group_offloading(rest.vae, onload_device=torch.device("cuda:0"), offload_device=torch.device("cpu"),
                           offload_type="leaf_level")
    # The forward index_selects the output heads' result with indices made on cuda:0, but device_map may have
    # put the heads on another GPU: bring their outputs back.
    for name in ("proj_out", "audio_proj_out"):
        getattr(getattr(rest, transformer_name), name).register_forward_hook(lambda m, i, out: out.to("cuda:0"))
    rest.audio_vae.to("cuda:0")
elif args.offload == "group":
    stream_from_cpu(getattr(rest, transformer_name), "block_level")
    rest.vae.to(args.device)
    rest.audio_vae.to(args.device)
else:
    manager.enable_auto_cpu_offload(device=args.device, memory_reserve_margin="12GB")
if args.attn != "native":
    try:
        getattr(rest, transformer_name).set_attention_backend(args.attn)
    except Exception as e:
        print(f"attention backend {args.attn} unavailable, using SDPA: {e!r}"[:300])
print(f"[stage2] {workflow} loaded in {time.time() - t0:.0f}s, {host_mem()}", flush=True)

# Time spent inside the transformer (the denoising steps), to tell it from VAE decoding and the rest.
denoise = {"seconds": 0.0}


def _tic(module, inputs):
    torch.cuda.synchronize()
    denoise["start"] = time.time()


def _toc(module, inputs, output):
    torch.cuda.synchronize()
    denoise["seconds"] += time.time() - denoise["start"]


getattr(rest, transformer_name).register_forward_pre_hook(_tic)
getattr(rest, transformer_name).register_forward_hook(_toc)

if args.barrier:
    folder, n, i = args.barrier.split(":")
    open(os.path.join(folder, f"ready.{i}"), "w").close()
    while sum(os.path.exists(os.path.join(folder, f"ready.{k}")) for k in range(int(n))) < int(n):
        time.sleep(5)
    print(f"[barrier] all {n} processes loaded", flush=True)

for job, state in zip(jobs, states):
    t0 = time.time()
    denoise["seconds"] = 0.0
    results = rest(
        state=state,
        **required_inputs(rest, call_kwargs(job)),
        generator=torch.Generator().manual_seed(job["seed"]),
        output=["videos"] if args.no_audio else ["videos", "audio", "sampling_rate"],
    )
    os.makedirs(os.path.dirname(job["out"]) or ".", exist_ok=True)
    encode_video(
        results["videos"][0],
        fps=24,
        output_path=job["out"],
        audio=None if args.no_audio else results["audio"][0],
        audio_sample_rate=None if args.no_audio else results["sampling_rate"],
    )
    seconds = time.time() - t0
    if args.stats:
        with open(args.stats, "a") as f:
            f.write(json.dumps({
                "out": job["out"], "seconds": round(seconds, 1), "denoise_seconds": round(denoise["seconds"], 1),
                "start": round(t0, 1), "end": round(time.time(), 1),
                "peak_alloc_gb": [round(torch.cuda.max_memory_allocated(i) / 2**30, 2) for i in range(torch.cuda.device_count())],
                "peak_reserved_gb": [round(torch.cuda.max_memory_reserved(i) / 2**30, 2) for i in range(torch.cuda.device_count())],
            }) + "\n")
    print(
        f"saved {job['out']} in {seconds:.0f}s, peak GPU {torch.cuda.max_memory_allocated() / 2**30:.1f} GB,"
        f" {host_mem()}",
        flush=True,
    )
