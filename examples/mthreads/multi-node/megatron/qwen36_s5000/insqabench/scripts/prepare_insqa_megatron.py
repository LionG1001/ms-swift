#!/usr/bin/env python3
"""Prepare a real InsQABench SFT run using the pinned historical Megatron CLI."""
import argparse
import hashlib
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--base-argv", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=8)
    parser.add_argument("--length", type=int, default=4096)
    parser.add_argument("--global-batch", type=int, default=32)
    parser.add_argument("--micro-batch", type=int, default=1)
    layouts = {
        "pp1ep8": (8, (40,)),
        "pp2ep8": (8, (19, 21)),
        "pp4ep4": (4, (10, 10, 10, 10)),
        "pp4ep4-tail8": (4, (10, 11, 11, 8)),
    }
    parser.add_argument("--profile", choices=layouts, default="pp2ep8")
    parser.add_argument("--main-grads-dtype", choices=("fp32", "bf16"), default="fp32")
    parser.add_argument("--dynamic", action="store_true")
    parser.add_argument("--packing", choices=("0", "1"), default="0")
    parser.add_argument("--expert-transport", choices=("ace", "deepep", "alltoall"), default="ace")
    parser.add_argument("--save-every", type=int, default=0)
    parser.add_argument("--stage-recompute", default="")
    parser.add_argument("--packed-kkt", choices=("0", "1"), default="0")
    parser.add_argument("--tiled-vocab-ce", choices=("0", "1"), default="0")
    parser.add_argument("--head-recompute-rows", type=int, default=0)
    parser.add_argument("--save-activation-layers", default="")
    parser.add_argument("--ep-overlap", choices=("0", "1"), default="0")
    parser.add_argument("--shared-expert-overlap", choices=("0", "1"), default="0")
    parser.add_argument("--adam-moments", choices=("fp32", "bf16"), default="fp32")
    args = parser.parse_args()
    experts, decoder_layers = layouts[args.profile]
    pipeline = len(decoder_layers)
    layout = "E" + "|".join(f"t*{count}" for count in decoder_layers) + "L"
    if min(args.steps, args.length, args.global_batch, args.micro_batch) <= 0:
        parser.error("steps, length, global batch and micro batch must be positive")
    if args.global_batch % (16 // pipeline * args.micro_batch):
        parser.error("global batch must be divisible by DP × micro batch")
    if args.save_every < 0:
        parser.error("save interval must be non-negative")
    stage_recompute = []
    if args.stage_recompute:
        try:
            stage_recompute = [int(value) for value in args.stage_recompute.split(",")]
        except ValueError:
            parser.error("stage recompute counts must be integers")
        if (len(stage_recompute) != pipeline
                or any(not 0 <= count <= layers for count, layers in zip(stage_recompute, decoder_layers))):
            parser.error("stage recompute requires one valid count per stage")
    if args.packed_kkt == "1" and (args.packing != "1" or args.micro_batch != 1 or args.length != 16384):
        parser.error("packed KKT requires 16K packing with micro batch 1")
    if (not 0 <= args.head_recompute_rows < args.length
            or (args.head_recompute_rows and args.tiled_vocab_ce != "1")):
        parser.error("head recompute needs tiled cross-entropy and a row count below the sequence length")
    ep_overlap = args.ep_overlap == "1"
    shared_overlap = args.shared_expert_overlap == "1"
    if shared_overlap and (ep_overlap or args.profile != "pp1ep8" or args.expert_transport != "ace"):
        parser.error("Shared-expert overlap requires the serial PP1/EP8 ACE schedule.")
    if ep_overlap and (args.profile != "pp1ep8" or args.expert_transport != "ace"
                       or args.main_grads_dtype != "bf16" or args.packing != "1"
                       or args.length != 16384 or args.micro_batch != 1
                       or stage_recompute != [39] or args.save_activation_layers):
        parser.error("Packed EP overlap requires the default PP1/EP8 BF16 16K ACE recipe.")
    model_config = (args.model / "config.json").read_bytes()
    retained = []
    if args.save_activation_layers:
        try:
            retained = [int(value) for value in args.save_activation_layers.split(",")]
        except ValueError:
            parser.error("activation retention layer numbers must be integers")
        kinds = json.loads(model_config)["text_config"]["layer_types"]
        if (pipeline != 1 or stage_recompute or args.packing != "1" or args.length != 16384
                or retained != sorted(set(retained))
                or any(not 1 <= layer <= len(kinds) or kinds[layer - 1] != "full_attention" for layer in retained)):
            parser.error("activation retention needs 16K packed PP1 and distinct, sorted full-attention layers")
    payload = args.source.read_bytes()
    digest = hashlib.sha256(payload).hexdigest()
    if digest != "25e585d781fc625dfe1b17365613c846ad0506d2491e5c1e00d897c273b64ef2":
        raise ValueError("Expected the pinned original commonsense training split")
    rows = json.loads(payload)
    if not isinstance(rows, list) or len(rows) != 8922:
        raise ValueError("Expected 8,922 training records")
    lines = args.base_argv.read_text(encoding="utf-8").splitlines()
    if len(lines) % 2 or any(not value.startswith("--") for value in lines[::2]):
        raise ValueError("Expected one CLI flag/value per pair of lines")
    options = dict(zip(lines[::2], lines[1::2]))
    if len(options) != len(lines) // 2:
        raise ValueError("Duplicate CLI flag in base argv")
    run = args.run_dir.resolve()
    run.mkdir(exist_ok=False)
    messages = run / "messages.jsonl"
    with messages.open("x", encoding="utf-8") as out:
        for index, row in enumerate(rows, 1):
            if not isinstance(row, dict) or any(
                not isinstance(row.get(key), str) for key in ("system", "instruction", "output")
            ):
                raise ValueError(f"Invalid system, instruction or output field at record {index}")
            turns = [{"role": "system", "content": row["system"]},
                     {"role": "user", "content": row["instruction"]},
                     {"role": "assistant", "content": row["output"]}]
            out.write(json.dumps({"messages": turns}, ensure_ascii=False) + "\n")
    for key in ("--loss_scale", "--use_chat_template"):
        options.pop(key, None)
    options.update({
        "--dataset": str(messages), "--output_dir": str(run / "output"),
        "--max_length": str(args.length), "--global_batch_size": str(args.global_batch),
        "--micro_batch_size": str(args.micro_batch), "--train_iters": str(args.steps),
        "--lr_decay_iters": str(args.steps),
        "--pipeline_model_parallel_size": str(pipeline),
        "--expert_model_parallel_size": str(experts),
        "--pipeline_model_parallel_layout": layout,
        "--recompute_granularity": "full", "--recompute_method": "uniform",
        "--recompute_num_layers": "1", "--main_grads_dtype": args.main_grads_dtype,
        "--cross_entropy_fusion_impl": "native",
        "--megatron_extra_kwargs": json.dumps({"variable_seq_lengths": args.dynamic and args.packing == "0"}),
    })
    if args.save_every:
        options.update({"--save_steps": str(args.save_every), "--no_save_optim": "false",
                        "--no_save_rng": "false"})
    if stage_recompute:
        options.update({"--recompute_method": "block", "--recompute_num_layers": str(min(decoder_layers))})
    if args.adam_moments == "bf16":
        options.update({
            "--use_precision_aware_optimizer": "true", "--main_params_dtype": "fp32",
            "--exp_avg_dtype": "bf16", "--exp_avg_sq_dtype": "bf16",
        })
    if ep_overlap or shared_overlap:
        extra = json.loads(options["--megatron_extra_kwargs"])
        extra["overlap_moe_expert_parallel_comm" if ep_overlap else "moe_shared_expert_overlap"] = True
        options["--megatron_extra_kwargs"] = json.dumps(extra)
    if args.packing == "1":
        options.update({
            "--packing": "true", "--padding_free": "true", "--packing_length": str(args.length),
            "--attention_backend": "flash", "--dataset_num_proc": "1", "--packing_num_proc": "1",
        })
    if args.expert_transport == "alltoall":
        options.update({"--moe_token_dispatcher_type": "alltoall", "--moe_enable_deepep": "false"})
    options["--model"] = str(args.model)
    (run / "argv.txt").write_text("".join(f"{key}\n{value}\n" for key, value in options.items()))
    messages_digest = hashlib.sha256(messages.read_bytes()).hexdigest()
    (run / "dataset.sha256").write_text(f"{digest}  {args.source.resolve()}\n{messages_digest}  {messages}\n")
    (run / "sft-model-config.json").write_bytes(model_config)
    manifest = dict(source=str(args.source), source_sha256=digest, records=len(rows),
                    messages_sha256=messages_digest,
                    conversion="system/user/assistant strings preserved in source order",
                    base_argv=str(args.base_argv),
                    base_argv_sha256=hashlib.sha256(args.base_argv.read_bytes()).hexdigest())
    if stage_recompute:
        manifest["stage_recompute_layers"] = stage_recompute
    if args.packed_kkt == "1":
        manifest["packed_separate_kkt"] = True
    if args.tiled_vocab_ce == "1":
        manifest["tiled_vocab_ce"] = True
    if args.head_recompute_rows:
        manifest["head_recompute_rows"] = args.head_recompute_rows
    if retained:
        manifest["retained_decoder_layers"] = retained
    if ep_overlap:
        manifest["packed_ep_schedule"] = True
    if shared_overlap:
        manifest["shared_expert_overlap"] = True
    if args.adam_moments == "bf16":
        manifest["adam_moments"] = "bf16"
    (run / "data-manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(run)


if __name__ == "__main__":
    main()
