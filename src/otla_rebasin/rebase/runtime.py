from __future__ import annotations

import itertools
from typing import Any

INT_SWEEP_KEYS: frozenset[str] = frozenset(
    {"kernel_size", "support_shot", "otla_max_rows", "num_batches", "seed"}
)
OPTIONAL_INT_SWEEP_KEYS: frozenset[str] = frozenset(
    {"otla_max_rows", "num_batches"}
)
BOOL_SWEEP_KEYS: frozenset[str] = frozenset({"transport_bias"})


METHOD_SWEEP_KEYS = {
    **{
        method: (
            "num_batches", "seed", "layer_matching", "kernel_size",
            "transport_bias",
            "otla_reg",
            "otla_top_p", "otla_max_rows",
        )
        for method in ("theseus", "bico")
    },
}


def _safe_sweep_name(value: Any) -> str:
    if value is None:
        return "none"
    raw = str(value).replace(".", "p").replace("-", "m")
    out = "".join(ch if (ch.isalnum() or ch in {"-", "_"}) else "_" for ch in raw)
    out = out.strip("_")
    return out if out else "value"


def _coerce_sweep_value(key: str, value: Any) -> bool | int | float | str | None:
    if key in {"layer_matching"}:
        if not isinstance(value, str):
            raise ValueError(f"Rebase sweep key {key!r} expects string values, got {value!r}.")
        return value
    if key in BOOL_SWEEP_KEYS:
        if not isinstance(value, bool):
            raise ValueError(f"Rebase sweep key {key!r} expects boolean values, got {value!r}.")
        return value
    if key == "transport_update":
        normalized = str(value).strip().lower()
        if normalized not in {"closed_form", "procrustes"}:
            raise ValueError("Rebase sweep key 'transport_update' expects one of: closed_form, procrustes.")
        return normalized
    if value is None and key in OPTIONAL_INT_SWEEP_KEYS:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"Rebase sweep key '{key}' expects numeric values, got {value!r}.")
    if key in INT_SWEEP_KEYS:
        as_float = float(value)
        if not as_float.is_integer():
            raise ValueError(f"Rebase sweep key '{key}' expects integer values, got {value!r}.")
        integer = int(as_float)
        if key in {"kernel_size", "num_batches"} and integer <= 0:
            raise ValueError(f"Rebase sweep key {key!r} expects positive integer values.")
        return integer
    number = float(value)
    if key == "otla_top_p" and not 0.0 < number <= 1.0:
        raise ValueError("otla_top_p must be in (0, 1].")
    return number


def expand_method_param_sweeps(
    method_name: str,
    method_params: dict[str, Any],
    *,
    base_name: str | None = None,
) -> list[dict[str, Any]]:
    """Expand supported list-valued method parameters into Cartesian run specs."""
    base_name = method_name if base_name is None else base_name
    sweep_keys = METHOD_SWEEP_KEYS.get(str(method_name))
    if sweep_keys is None:
        return [{"name": str(base_name), "method_params": dict(method_params), "sweep_params": {}}]

    base_params = dict(method_params)
    sweep_values: dict[str, list[bool | int | float | str | None]] = {}
    for key in sweep_keys:
        if key not in base_params:
            continue
        raw = base_params[key]
        if isinstance(raw, (list, tuple)):
            if not raw:
                raise ValueError(f"Rebase sweep key '{key}' must be a non-empty list when provided.")
            sweep_values[key] = [_coerce_sweep_value(key, value) for value in raw]
        else:
            base_params[key] = _coerce_sweep_value(key, raw)

    if not sweep_values:
        return [{"name": str(base_name), "method_params": base_params, "sweep_params": {}}]

    out: list[dict[str, Any]] = []
    keys = [key for key in sweep_keys if key in sweep_values]
    for combo in itertools.product(*(sweep_values[key] for key in keys)):
        params = dict(base_params)
        sweep_params = {key: value for key, value in zip(keys, combo, strict=True)}
        params.update(sweep_params)
        suffix = "__".join(f"{key}_{_safe_sweep_name(value)}" for key, value in sweep_params.items())
        out.append(
            {
                "name": f"{base_name}_{suffix}",
                "method_params": params,
                "sweep_params": sweep_params,
            }
        )
    return out


def resolve_rebase_method_config(cfg: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    method_name = str(cfg.get("method", "theseus"))
    method_params = cfg.get("method_params", {})
    if method_params is None:
        method_params = {}
    if not isinstance(method_params, dict):
        raise ValueError("config['method_params'] must be a dict when provided.")

    out = dict(method_params)
    if method_name in METHOD_SWEEP_KEYS and "seed" not in out and cfg.get("seed") is not None:
        # Keep list-valued run seeds intact until the sweep expansion below.
        # The vision entrypoint normally fans multi-value sweeps out before
        # resolving an individual run, while singleton lists are normalized
        # here just like list-valued method parameters.
        out["seed"] = cfg["seed"]
    sweep_specs = expand_method_param_sweeps(method_name, out)
    if len(sweep_specs) == 1:
        out = dict(sweep_specs[0]["method_params"])
    return method_name, out


def format_rebase_method_label(method_name: str, method_params: dict[str, Any]) -> str:
    batches = int(method_params.get("num_batches", 1))
    seq_align = str(method_params.get("seq_align", "interpolate2d"))
    return f"{method_name}(batches={batches}, align={seq_align})"
