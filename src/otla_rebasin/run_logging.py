from __future__ import annotations

import json
import math
import time
import traceback
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .io.utils import atomic_write_json

DEFAULT_LOGGING_CONFIG: dict[str, Any] = {
    "use_wandb": False,
    "project": None,
    "entity": None,
    "tags": [],
    "mode": "online",
    "local_log_dir": None,
    "log_every_n_steps": 50,
    "run_name": None,
}


def _json_safe(value: Any) -> Any:
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_json_safe(v) for v in value]
    if hasattr(value, "item"):
        try:
            return value.item()
        except Exception:
            pass
    if hasattr(value, "tolist"):
        try:
            return value.tolist()
        except Exception:
            pass
    return repr(value)


def merge_logging_config(
    raw_cfg: dict[str, Any] | None,
    overrides: dict[str, Any] | None = None,
) -> dict[str, Any]:
    cfg = dict(DEFAULT_LOGGING_CONFIG)
    if isinstance(raw_cfg, dict):
        for key, value in raw_cfg.items():
            if key == "tags" and value is not None:
                cfg[key] = [str(v) for v in value]
            elif value is not None:
                cfg[key] = value
    if isinstance(overrides, dict):
        for key, value in overrides.items():
            if value is None:
                continue
            if key == "tags":
                cfg[key] = [str(v) for v in value]
            else:
                cfg[key] = value
    cfg["use_wandb"] = bool(cfg.get("use_wandb", False))
    cfg["tags"] = [str(v) for v in cfg.get("tags", [])]
    cfg["mode"] = str(cfg.get("mode", "online"))
    cfg["log_every_n_steps"] = int(cfg.get("log_every_n_steps", 50))
    return cfg


def default_summary_path(
    *,
    entrypoint: str,
    logging_cfg: dict[str, Any],
    default_parent: str | Path | None = None,
    timestamp: int | None = None,
) -> Path:
    ts = int(time.time()) if timestamp is None else int(timestamp)
    if logging_cfg.get("local_log_dir"):
        parent = Path(str(logging_cfg["local_log_dir"]))
    elif default_parent is not None:
        parent = Path(default_parent)
    else:
        parent = Path("outputs/runs") / entrypoint.replace(".", "/")
    parent.mkdir(parents=True, exist_ok=True)
    stem = str(logging_cfg.get("run_name") or f"run_{ts}")
    safe_stem = "".join(ch if (ch.isalnum() or ch in "._-") else "_" for ch in stem).strip("._")
    if not safe_stem:
        safe_stem = f"run_{ts}"
    return parent / f"{safe_stem}.json"


def summary_events_path(summary_path: str | Path) -> Path:
    p = Path(summary_path)
    if p.suffix:
        return p.with_name(f"{p.stem}.events.jsonl")
    return p.with_name(f"{p.name}.events.jsonl")


def _append_jsonl(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(_json_safe(payload), sort_keys=True))
        f.write("\n")


class RunLogger:
    def log_event(
        self,
        event_type: str,
        metrics: dict[str, Any] | None = None,
        *,
        step: int | None = None,
        context: dict[str, Any] | None = None,
    ) -> None:
        raise NotImplementedError

    def log_summary(self, summary_dict: dict[str, Any]) -> None:
        raise NotImplementedError

    def finish(self, status: str, error: Any = None) -> None:
        raise NotImplementedError


class NullRunLogger(RunLogger):
    def log_event(self, *args, **kwargs):
        pass

    def log_summary(self, summary_dict):
        pass

    def finish(self, status, error=None):
        pass


@dataclass
class LocalRunLogger(RunLogger):
    entrypoint: str
    summary_path: Path
    metadata: dict[str, Any]

    def __post_init__(self) -> None:
        self.events_path = summary_events_path(self.summary_path)
        self.created_unix = int(time.time())
        self.finished_unix: int | None = None
        self.status = "running"
        self.error: Any = None
        self.summary_payload: dict[str, Any] | None = None

    def _summary_doc(self) -> dict[str, Any]:
        base = dict(self.summary_payload or {})
        base["run_logging"] = {
            "entrypoint": self.entrypoint,
            "summary_path": str(self.summary_path),
            "events_path": str(self.events_path),
            "status": self.status,
            "error": _json_safe(self.error),
            "created_unix": self.created_unix,
            "finished_unix": self.finished_unix,
            "metadata": _json_safe(self.metadata),
        }
        return _json_safe(base)

    def log_event(
        self,
        event_type: str,
        metrics: dict[str, Any] | None = None,
        *,
        step: int | None = None,
        context: dict[str, Any] | None = None,
    ) -> None:
        payload = {
            "ts": time.time(),
            "event_type": event_type,
            "step": step,
            "metrics": _json_safe(metrics or {}),
            "context": _json_safe(context or {}),
        }
        _append_jsonl(self.events_path, payload)

    def log_summary(self, summary_dict: dict[str, Any]) -> None:
        self.summary_payload = _json_safe(summary_dict)
        atomic_write_json(str(self.summary_path), self._summary_doc())

    def finish(self, status: str, error: Any = None) -> None:
        self.status = str(status)
        self.finished_unix = int(time.time())
        if error is not None:
            self.error = _json_safe(error)
        atomic_write_json(str(self.summary_path), self._summary_doc())
        self.log_event(
            "run_finished",
            metrics={},
            context={
                "status": self.status,
                "error": self.error,
            },
        )


@dataclass
class WandbRunLogger(RunLogger):
    entrypoint: str
    logging_cfg: dict[str, Any]
    metadata: dict[str, Any]

    def __post_init__(self) -> None:
        import wandb

        resolved = self.metadata.get("resolved_config", {})
        self._run = wandb.init(
            project=self.logging_cfg.get("project"),
            entity=self.logging_cfg.get("entity"),
            tags=list(self.logging_cfg.get("tags", [])),
            mode=self.logging_cfg.get("mode", "offline"),
            name=self.logging_cfg.get("display_name", self.logging_cfg.get("run_name")),
            group=self.logging_cfg.get("group"),
            job_type=self.entrypoint,
            dir=self.logging_cfg.get("local_log_dir"),
            config=_json_safe({
                **{key: resolved.get(key) for key in ("experiment", "direction", "matching", "method", "seed")},
                "method_params": resolved.get("method_params", {}),
                "environment": self.metadata.get("environment", {}),
            }),
        )
        self._run.define_metric("alpha/value")
        self._run.define_metric("validation/*", step_metric="alpha/value")

    def log_event(
        self,
        event_type: str,
        metrics: dict[str, Any] | None = None,
        *,
        step: int | None = None,
        context: dict[str, Any] | None = None,
    ) -> None:
        fields = dict(metrics or {})
        if event_type == "alpha_eval_end":
            for task, score in (context or {}).get("per_task_rebased", {}).items():
                fields[f"validation/{task}/accuracy"] = score
        if fields:
            self._run.log(_json_safe(fields))

    def log_summary(self, summary_dict: dict[str, Any]) -> None:
        metrics = {}
        tests = summary_dict.get("test_results") or {}
        if "avg_rebased" in tests:
            metrics["test/vision/macro_accuracy"] = tests["avg_rebased"]
        for task, value in tests.get("per_task_rebased", {}).items():
            metrics[f"test/vision/{task}/accuracy"] = value
        for task, value in tests.get("per_task_baseline", {}).items():
            metrics[f"test/vision/{task}/baseline_accuracy"] = value
        for metric, value in (summary_dict.get("harness_results") or {}).items():
            metrics[f"validation/{metric}"] = value
        for metric, value in (summary_dict.get("harness_test_results") or {}).items():
            metrics[f"test/{metric}"] = value
        for task, alpha in summary_dict.get("selected_alpha_by_task", {}).items():
            metrics[f"selected_alpha/{task}"] = alpha
        if "best_alpha" in summary_dict:
            metrics["selected_alpha"] = summary_dict["best_alpha"]
        self._run.summary.update(_json_safe(metrics))

    def finish(self, status: str, error: Any = None) -> None:
        self._run.summary.update({"status": str(status), "error": _json_safe(error)})
        self._run.finish(exit_code=0 if str(status) == "success" else 1)


@dataclass
class CompositeRunLogger(RunLogger):
    loggers: list[RunLogger]

    def log_event(
        self,
        event_type: str,
        metrics: dict[str, Any] | None = None,
        *,
        step: int | None = None,
        context: dict[str, Any] | None = None,
    ) -> None:
        for logger in self.loggers:
            logger.log_event(event_type, metrics, step=step, context=context)

    def log_summary(self, summary_dict: dict[str, Any]) -> None:
        for logger in self.loggers:
            logger.log_summary(summary_dict)

    def finish(self, status: str, error: Any = None) -> None:
        for logger in self.loggers:
            logger.finish(status, error=error)


def start_run(
    *,
    entrypoint: str,
    logging_cfg: dict[str, Any],
    metadata: dict[str, Any],
    summary_path: str | Path | None = None,
) -> RunLogger:
    resolved_summary_path = (
        Path(summary_path)
        if summary_path is not None
        else default_summary_path(entrypoint=entrypoint, logging_cfg=logging_cfg)
    )
    local = LocalRunLogger(entrypoint=entrypoint, summary_path=resolved_summary_path, metadata=metadata)
    local.log_summary({})
    local.log_event("run_started", context=metadata)
    if not logging_cfg.get("use_wandb"):
        return local
    try:
        remote = WandbRunLogger(entrypoint=entrypoint, logging_cfg=logging_cfg, metadata=metadata)
    except Exception as exc:
        warnings.warn(f"W&B initialization failed: {exc}", RuntimeWarning, stacklevel=2)
        local.log_event("wandb_unavailable", context={"error": str(exc)})
        return local
    return CompositeRunLogger([local, remote])


def finish_with_error(logger: RunLogger | None, exc: Exception) -> None:
    if logger is None:
        return
    logger.finish(
        "failed",
        error={
            "message": str(exc),
            "type": type(exc).__name__,
            "traceback": traceback.format_exc(),
        },
    )
