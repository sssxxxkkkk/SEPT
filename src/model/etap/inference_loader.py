from copy import deepcopy
from pathlib import Path
from numbers import Number
from collections.abc import Mapping

import torch


SEPT_EVENT_ARGS = (
    "use_event_weighting",
    "event_weight_hidden",
    "event_weight_downsample",
    "event_weight_strength",
    "event_weight_normalize",
)

SEPT_MEMORY_ARGS = (
    "use_marginalized_prior",
    "marginal_obs_weight",
    "marginal_smooth_weight",
    "marginal_update_weight",
    "marginal_confidence_floor",
    "marginal_detach_state",
    "marginal_velocity_init",
    "marginal_velocity_clip",
    "marginal_feature_memory",
)

SEPT_MODEL_ARGS = SEPT_EVENT_ARGS + SEPT_MEMORY_ARGS

LEGACY_BEZIER_ARGS = (
    "use_bezier_trajectory",
    "bezier_degree",
    "bezier_hidden_dim",
    "bezier_max_residual",
)

# Training-only CLI/loss settings. They are not constructor arguments that
# should control inference behaviour.
TRAIN_ONLY_ARGS = (
    "marginal_prior_reg_weight",
)

COMMON_CHECKPOINT_ARGS = (
    "window_len",
    "stride",
)


def _normalize_model_type(model_type):
    model_type = str(model_type).strip().lower().replace("-", "_")
    aliases = {
        "etap": "etap",
        "sept": "sept",
    }
    if model_type not in aliases:
        raise ValueError(
            f"Unsupported model type '{model_type}'. "
            "Expected 'etap' or 'sept'."
        )
    return aliases[model_type]


def _normalize_resolution(value):
    if isinstance(value, int):
        return (value, value)
    if isinstance(value, (list, tuple)) and len(value) == 2:
        return tuple(value)
    raise ValueError(
        "model_resolution must be an int or a sequence of two integers"
    )


def _values_equal(a, b):
    if isinstance(a, (list, tuple)) or isinstance(b, (list, tuple)):
        try:
            return tuple(a) == tuple(b)
        except TypeError:
            return False

    if isinstance(a, Number) and isinstance(b, Number):
        if isinstance(a, float) or isinstance(b, float):
            return abs(float(a) - float(b)) <= 1e-8
    return a == b


def _load_checkpoint(checkpoint_path):
    checkpoint_path = Path(checkpoint_path)
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    try:
        checkpoint = torch.load(
            checkpoint_path,
            map_location="cpu",
            weights_only=True,
        )
    except TypeError:
        checkpoint = torch.load(
            checkpoint_path,
            map_location="cpu",
        )
    return checkpoint


def _get_checkpoint_args(checkpoint):
    if not isinstance(checkpoint, Mapping):
        return {}

    checkpoint_args = checkpoint.get("args")
    if checkpoint_args is None:
        return {}
    if isinstance(checkpoint_args, Mapping):
        return dict(checkpoint_args)
    
    if hasattr(checkpoint_args, "__dict__"):
        return vars(checkpoint_args)
    return {}


def _set_or_check(params, key, checkpoint_value):
    if key in params:
        if not _values_equal(params[key], checkpoint_value):
            raise ValueError(
                f"Model configuration mismatch for '{key}': "
                f"config={params[key]!r}, checkpoint={checkpoint_value!r}"
            )
    else:
        params[key] = checkpoint_value


def _resolve_model_config(model_config, checkpoint):
    config = deepcopy(model_config)
    model_type = _normalize_model_type(config.pop("type", "etap"))
    checkpoint_args = _get_checkpoint_args(checkpoint)

    for key in COMMON_CHECKPOINT_ARGS:
        if key in checkpoint_args:
            _set_or_check(config, key, checkpoint_args[key])

    if "resolution" in checkpoint_args:
        checkpoint_resolution = (
            int(checkpoint_args["resolution"]),
            int(checkpoint_args["resolution"]),
        )

        if "model_resolution" not in config:
            # If inference resolution is not explicitly configured,
            # fall back to the training resolution stored in checkpoint.
            config["model_resolution"] = checkpoint_resolution

        config.setdefault("model_resolution", (512, 512))
        config["model_resolution"] = _normalize_resolution(
            config["model_resolution"]
        )

    if model_type == "etap":
        for key in SEPT_MODEL_ARGS + LEGACY_BEZIER_ARGS + TRAIN_ONLY_ARGS:
            config.pop(key, None)

    elif model_type == "sept":
        # Preserve the previous loader convention: SEPT uses its constructor
        # default (64) rather than forwarding the legacy ETAP-only YAML field.
        config.pop("num_virtual_tracks", None)

        # Old configs must not reactivate the removed B¨¦zier branch.
        for key in LEGACY_BEZIER_ARGS:
            config.pop(key, None)

        # A loss coefficient has no role during inference.
        for key in TRAIN_ONLY_ARGS:
            config.pop(key, None)

        # Event weighting has trainable tensors.  If the checkpoint records
        # these settings, require the YAML to agree with the trained model.
        for key in SEPT_EVENT_ARGS:
            if key in checkpoint_args:
                _set_or_check(config, key, checkpoint_args[key])

        # Marginalized prior/memory has no trainable parameters.  Its settings
        # are intentionally controlled by the inference YAML so the same
        # compatible checkpoint can be evaluated with memory enabled/disabled.
        config.setdefault("cache_features", False)

    return model_type, config


def _extract_state_dict(checkpoint):
    if not isinstance(checkpoint, Mapping):
        raise RuntimeError("Unsupported checkpoint format")

    for key in ("model", "state_dict", "model_state_dict"):
        value = checkpoint.get(key)
        if isinstance(value, Mapping):
            return dict(value)

    if checkpoint and all(
        torch.is_tensor(value) for value in checkpoint.values()
    ):
        return dict(checkpoint)

    raise RuntimeError(
        "Could not find model weights in checkpoint. Expected "
        "checkpoint['model'], checkpoint['state_dict'], "
        "checkpoint['model_state_dict'], or a raw state_dict."
    )


def _strip_prefix(state_dict, prefix):
    if not prefix:
        return state_dict

    result = {}
    for key, value in state_dict.items():
        new_key = key[len(prefix):] if key.startswith(prefix) else key
        if new_key in result:
            return None
        result[new_key] = value
    return result


def _state_dict_score(state_dict, target_state_dict):
    score = 0
    for key, value in state_dict.items():
        if key not in target_state_dict:
            continue
        if torch.is_tensor(value) and value.shape == target_state_dict[key].shape:
            score += 1
    return score


def _normalize_state_dict(state_dict, model):
    target_state_dict = model.state_dict()
    prefixes = (
        "",
        "module.",
        "model.",
        "module.model.",
        "model.module.",
    )

    best_state = state_dict
    best_prefix = ""
    best_score = -1

    for prefix in prefixes:
        candidate = _strip_prefix(state_dict, prefix)
        if candidate is None:
            continue

        score = _state_dict_score(candidate, target_state_dict)
        if score > best_score:
            best_state = candidate
            best_prefix = prefix
            best_score = score

    return best_state, best_prefix, best_score


def _drop_legacy_bezier_state(state_dict):
    removed = [
        key for key in state_dict
        if key.startswith("bezier_head.")
    ]
    if not removed:
        return state_dict, []

    filtered = {
        key: value
        for key, value in state_dict.items()
        if not key.startswith("bezier_head.")
    }
    return filtered, removed


def load_tracker_from_checkpoint(model_config, checkpoint_path, device):
    checkpoint = _load_checkpoint(checkpoint_path)
    model_type, model_params = _resolve_model_config(
        model_config,
        checkpoint,
    )
    if isinstance(checkpoint, Mapping) and checkpoint.get("model_name") is not None:
        saved_type = _normalize_model_type(checkpoint["model_name"])
        if saved_type != model_type:
            raise ValueError(
                f"Checkpoint model_name={checkpoint['model_name']!r} "
                f"does not match model.type={model_type!r}"
            )

    if model_type == "etap":
        from src.model.etap.model import Etap
        tracker = Etap(**model_params)
    else:
        from src.model.etap.sept_model import SEPT
        tracker = SEPT(**model_params)

    state_dict = _extract_state_dict(checkpoint)
    state_dict, removed_prefix, matched_count = _normalize_state_dict(
        state_dict,
        tracker,
    )

    removed_legacy_keys = []
    if model_type == "sept":
        state_dict, removed_legacy_keys = _drop_legacy_bezier_state(
            state_dict
        )

    try:
        tracker.load_state_dict(state_dict, strict=True)
    except RuntimeError as exc:
        raise RuntimeError(
            f"Failed to load checkpoint '{checkpoint_path}'.\n"
            f"model.type={model_type}\n"
            f"matched_parameters={matched_count}\n"
            f"removed_prefix={removed_prefix or '<none>'}\n"
            f"removed_legacy_bezier_keys={len(removed_legacy_keys)}\n"
            f"model_params={model_params}\n"
            f"Original error:\n{exc}"
        ) from exc

    tracker = tracker.to(device)
    tracker.eval()

    print(f"Loaded model: {model_type}")
    print(f"Checkpoint: {checkpoint_path}")
    print(f"Model parameters: {model_params}")
    if removed_legacy_keys:
        print(
            "Ignored legacy B¨¦zier checkpoint tensors: "
            f"{len(removed_legacy_keys)}"
        )

    return tracker
