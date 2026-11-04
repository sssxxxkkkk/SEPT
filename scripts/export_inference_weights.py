#!/usr/bin/env python3
"""Export a small, path-free ETAP/SEPT checkpoint for inference.

The exported artifact retains the original state_dict keys. It intentionally
omits the optimizer and scaler, so it cannot resume training.
"""

import argparse
import os
from pathlib import Path

import torch


CONFIG_KEYS = (
    "window_len", "stride", "resolution", "use_event_weighting",
    "event_weight_hidden", "event_weight_downsample", "event_weight_strength",
    "event_weight_normalize", "use_marginalized_prior", "marginal_obs_weight",
    "marginal_smooth_weight", "marginal_update_weight",
    "marginal_confidence_floor", "marginal_detach_state",
    "marginal_velocity_init", "marginal_velocity_clip",
    "marginal_feature_memory",
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", choices=("etap", "sept"), required=True)
    args = parser.parse_args()

    source = args.input.resolve(strict=True)
    output = args.output.resolve()
    if source == output:
        parser.error("--output must differ from --input")
    if output.exists():
        parser.error(f"output already exists: {output}")

    checkpoint = torch.load(source, map_location="cpu", weights_only=True, mmap=True)
    if not isinstance(checkpoint, dict):
        raise ValueError("Expected a mapping containing model weights")
    state = checkpoint.get("model", checkpoint)
    if not isinstance(state, dict) or not state or not all(
        torch.is_tensor(value) for value in state.values()
    ):
        raise ValueError("Expected checkpoint['model'] or a raw tensor state_dict")
    has_etap_buffers = "time_emb" in state and "pos_emb" in state
    if args.model == "sept" and has_etap_buffers:
        raise ValueError("This checkpoint has ETAP-only positional buffers")
    if args.model == "etap" and not has_etap_buffers:
        raise ValueError("This checkpoint lacks ETAP positional buffers")

    training_args = checkpoint.get("args") or {}
    if not isinstance(training_args, dict):
        raise ValueError("Checkpoint args must be a mapping")
    exported = {
        "model_name": args.model.upper(),
        "model": state,
        "args": {key: training_args[key] for key in CONFIG_KEYS if key in training_args},
    }
    for key in ("step", "best_epe", "best_step"):
        if key in checkpoint:
            exported[key] = checkpoint[key]

    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(output.name + ".tmp")
    if temporary.exists():
        parser.error(f"temporary file already exists: {temporary}")
    try:
        torch.save(exported, temporary)
        os.replace(temporary, output)
    finally:
        temporary.unlink(missing_ok=True)
    print(f"Exported {args.model.upper()} inference checkpoint: {output}")
    print(f"Parameters: {len(state)}; training optimizer/scaler omitted")


if __name__ == "__main__":
    main()
