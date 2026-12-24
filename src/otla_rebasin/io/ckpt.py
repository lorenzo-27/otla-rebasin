from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path

import torch

TensorDict = dict[str, torch.Tensor]


def unwrap_state_dict(obj) -> TensorDict:
    """
    Accepts:
      - state_dict directly
      - {"state_dict": ...}
      - {"model": ...}
      - {"model_state_dict": ...}
    Returns dict[str, Tensor]
    """
    if isinstance(obj, dict):
        for k in ("state_dict", "model", "model_state_dict"):
            if k in obj and isinstance(obj[k], dict):
                obj = obj[k]
                break
    if not isinstance(obj, dict):
        raise TypeError(f"Unsupported checkpoint type: {type(obj)}")
    sd = {k: v for k, v in obj.items() if isinstance(v, torch.Tensor)}
    if not sd:
        raise ValueError("No tensors found in checkpoint")
    return sd


def strip_prefix(sd: Mapping[str, torch.Tensor], prefix: str) -> TensorDict:
    if not prefix:
        return dict(sd)
    out: TensorDict = {}
    for k, v in sd.items():
        if k.startswith(prefix):
            out[k[len(prefix) :]] = v
        else:
            out[k] = v
    return out


def normalize_common_prefixes(sd: Mapping[str, torch.Tensor]) -> TensorDict:
    sd2 = dict(sd)

    # Trainer wrapper used by finetune/full checkpoints.
    # Example: clip_model.model.visual.* -> visual.*
    if any(k.startswith("clip_model.model.") for k in sd2):
        sd2 = strip_prefix(sd2, "clip_model.model.")

    # Generic trainer wrapper.
    if any(k.startswith("clip_model.") for k in sd2):
        sd2 = strip_prefix(sd2, "clip_model.")

    # DDP wrapper
    if any(k.startswith("module.") for k in sd2):
        sd2 = strip_prefix(sd2, "module.")

    # TSV / common wrapper: state_dict saved from an object with attribute .model
    if any(k.startswith("model.") for k in sd2):
        sd2 = strip_prefix(sd2, "model.")

    return sd2


def align_to_base_keys(sd: Mapping[str, torch.Tensor], base: Mapping[str, torch.Tensor]) -> TensorDict:
    """
    Try to rename keys in sd so they match base's keyspace.
    Conservative: only renames when (new_key in base) and shapes match.
    """
    base_shapes = {k: tuple(v.shape) for k, v in base.items() if isinstance(v, torch.Tensor)}
    out: TensorDict = {}
    collisions: dict[str, str] = {}

    def try_add(old_k: str, new_k: str, v: torch.Tensor) -> bool:
        if new_k not in base_shapes:
            return False
        if tuple(v.shape) != base_shapes[new_k]:
            return False
        if new_k in out:
            collisions[new_k] = old_k
            return False
        out[new_k] = v
        return True

    def try_split_qkv(old_k: str, prefix_k: str, v: torch.Tensor) -> bool:
        if prefix_k.endswith(".attn.in_proj_weight"):
            stem = prefix_k[: -len(".in_proj_weight")]
            q_key = f"{stem}.q_proj.weight"
            k_key = f"{stem}.k_proj.weight"
            v_key = f"{stem}.v_proj.weight"
            if not all(key in base_shapes for key in (q_key, k_key, v_key)):
                return False
            if v.ndim != 2 or v.shape[0] % 3 != 0:
                return False
            q_chunk, k_chunk, v_chunk = torch.chunk(v, 3, dim=0)
            chunks = ((q_key, q_chunk), (k_key, k_chunk), (v_key, v_chunk))
        elif prefix_k.endswith(".attn.in_proj_bias"):
            stem = prefix_k[: -len(".in_proj_bias")]
            q_key = f"{stem}.q_proj.bias"
            k_key = f"{stem}.k_proj.bias"
            v_key = f"{stem}.v_proj.bias"
            if not all(key in base_shapes for key in (q_key, k_key, v_key)):
                return False
            if v.ndim != 1 or v.shape[0] % 3 != 0:
                return False
            q_chunk, k_chunk, v_chunk = torch.chunk(v, 3, dim=0)
            chunks = ((q_key, q_chunk), (k_key, k_chunk), (v_key, v_chunk))
        else:
            return False

        for new_k, chunk in chunks:
            if tuple(chunk.shape) != base_shapes[new_k]:
                return False
            if new_k in out:
                collisions[new_k] = old_k
                return False
        for new_k, chunk in chunks:
            out[new_k] = chunk
        return True

    for k, v in sd.items():
        if not isinstance(v, torch.Tensor):
            continue

        # 1) exact match
        if try_add(k, k, v):
            continue

        # 2) common wrapper strip already handled, but safe if sd wasn't normalized
        if k.startswith("model.") and try_add(k, k[len("model.") :], v):
            continue
        if k.startswith("module.") and try_add(k, k[len("module.") :], v):
            continue
        if k.startswith("clip_model.model.") and try_add(k, k[len("clip_model.model.") :], v):
            continue
        if k.startswith("clip_model.") and try_add(k, k[len("clip_model.") :], v):
            continue

        # 3) Visual prefix swap for transformer blocks only (your reported issue)
        # tuned has visual.transformer.* but base expects transformer.*
        if k.startswith("visual.transformer."):
            cand = "transformer." + k[len("visual.transformer.") :]
            if try_add(k, cand, v):
                continue

        # 4) opposite direction (base has visual.transformer.* but tuned has transformer.*)
        if k.startswith("transformer."):
            cand = "visual.transformer." + k[len("transformer.") :]
            if try_add(k, cand, v):
                continue

        # 5) old fused attention -> patched q/k/v split when base is qkv-patched
        split_candidates = [k]
        if k.startswith("model."):
            split_candidates.append(k[len("model.") :])
        if k.startswith("module."):
            split_candidates.append(k[len("module.") :])
        if k.startswith("clip_model.model."):
            split_candidates.append(k[len("clip_model.model.") :])
        if k.startswith("clip_model."):
            split_candidates.append(k[len("clip_model.") :])
        if k.startswith("visual.transformer."):
            split_candidates.append("transformer." + k[len("visual.transformer.") :])
        if k.startswith("transformer."):
            split_candidates.append("visual.transformer." + k[len("transformer.") :])

        if any(try_split_qkv(k, cand, v) for cand in dict.fromkeys(split_candidates)):
            continue

        # otherwise ignore unmatched keys (base stays base for those)
        # if you want, you can store them somewhere for debugging

    return out


def load_ckpt(path: str, *, include_prefixes: tuple[str, ...] | None = None) -> TensorDict:
    checkpoint_path = Path(path).expanduser()
    if checkpoint_path.is_dir() or checkpoint_path.suffix == ".safetensors":
        try:
            from safetensors import safe_open
        except ImportError as exc:
            raise ImportError("Loading safetensors checkpoints requires the `safetensors` package.") from exc

        def selected(key: str) -> bool:
            return include_prefixes is None or any(key.startswith(prefix) for prefix in include_prefixes)

        def load_safetensors_keys(file_path: Path, keys: set[str] | None = None) -> TensorDict:
            tensors: TensorDict = {}
            with safe_open(str(file_path), framework="pt", device="cpu") as handle:
                for key in handle.keys():
                    if selected(key) and (keys is None or key in keys):
                        tensors[key] = handle.get_tensor(key)
            return tensors

        if checkpoint_path.is_file():
            return normalize_common_prefixes(load_safetensors_keys(checkpoint_path))

        index_path = checkpoint_path / "model.safetensors.index.json"
        single_path = checkpoint_path / "model.safetensors"
        if index_path.is_file():
            with index_path.open(encoding="utf-8") as handle:
                index = json.load(handle)
            weight_map = index.get("weight_map")
            if not isinstance(weight_map, dict) or not weight_map:
                raise ValueError(f"Invalid or empty safetensors weight map: {index_path}")
            selected_weight_map = {
                str(key): str(shard_name)
                for key, shard_name in weight_map.items()
                if selected(str(key))
            }
            if not selected_weight_map:
                raise ValueError(
                    f"No tensors in {index_path} matched include_prefixes={include_prefixes!r}"
                )
            shard_names = sorted(set(selected_weight_map.values()))
            obj: TensorDict = {}
            for shard_name in shard_names:
                shard_path = checkpoint_path / shard_name
                if not shard_path.is_file():
                    raise FileNotFoundError(f"Missing safetensors shard referenced by index: {shard_path}")
                shard_keys = {key for key, name in selected_weight_map.items() if name == shard_name}
                shard = load_safetensors_keys(shard_path, shard_keys)
                overlap = set(obj).intersection(shard)
                if overlap:
                    raise ValueError(f"Duplicate tensor keys across safetensors shards: {sorted(overlap)[:10]}")
                obj.update(shard)
            return normalize_common_prefixes(obj)
        if single_path.is_file():
            return normalize_common_prefixes(load_safetensors_keys(single_path))
        raise FileNotFoundError(
            f"Checkpoint directory contains neither {index_path.name} nor {single_path.name}: {checkpoint_path}"
        )

    obj = torch.load(checkpoint_path, map_location="cpu")
    sd = unwrap_state_dict(obj)
    if include_prefixes is not None:
        sd = {key: value for key, value in sd.items() if any(key.startswith(prefix) for prefix in include_prefixes)}
        if not sd:
            raise ValueError(f"No checkpoint tensors matched include_prefixes={include_prefixes!r}")
    return normalize_common_prefixes(sd)


def load_into_model(model, sd: Mapping[str, torch.Tensor], *, strict: bool = False) -> tuple[int, int]:
    """
    Loads sd into model with strict=False by default.
    Returns (missing, unexpected) counts.
    """
    missing, unexpected = model.load_state_dict(dict(sd), strict=strict)
    if strict and (missing or unexpected):
        raise RuntimeError(
            f"Strict load failed.\nmissing({len(missing)}): {missing[:20]}\n"
            f"unexpected({len(unexpected)}): {unexpected[:20]}"
        )
    return len(missing), len(unexpected)
