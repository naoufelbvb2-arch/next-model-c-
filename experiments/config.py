"""Validated experiment configuration & dependency-light YAML/JSON loader (`v6.1.0-locked`)."""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

EXPERIMENT_SCHEMA_VERSION: str = "6.1.0-locked"
VALID_MODEL_KINDS: tuple[str, ...] = ("spring_v6", "dense_transformer")
VALID_PRESETS: tuple[str, ...] = ("preset_mini", "preset_1m", "preset_10m")
VALID_DEVICES: tuple[str, ...] = ("auto", "cpu", "cuda")
VALID_COMPUTE_DTYPES: tuple[str, ...] = ("auto", "bfloat16", "float32", "float64")
VALID_FORMAT_KINDS: tuple[str, ...] = ("text", "qa", "instruction_output")


def _check_int(name: str, val: Any, min_val: int | None = None) -> int:
    if isinstance(val, bool) or not isinstance(val, int):
        raise TypeError(f"{name} must be an int, got {type(val).__name__}.")
    if min_val is not None and val < min_val:
        raise ValueError(f"{name} must be >= {min_val}, got {val}.")
    return val


def _check_float(name: str, val: Any, min_incl: float | None = None) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise TypeError(f"{name} must be a real number, got {type(val).__name__}.")
    fval = float(val)
    if not math.isfinite(fval):
        raise ValueError(f"{name} must be finite, got {val!r}.")
    if min_incl is not None and fval < min_incl:
        raise ValueError(f"{name} must be >= {min_incl}, got {fval}.")
    return fval


def _check_str(name: str, val: Any, choices: tuple[str, ...] | None = None) -> str:
    if not isinstance(val, str) or not val.strip():
        raise ValueError(f"{name} must be a non-empty string, got {val!r}.")
    if choices is not None and val not in choices:
        raise ValueError(f"{name} must be one of {choices}, got {val!r}.")
    return val


def _parse_yaml_scalar(raw: str) -> Any:
    """Parse a scalar YAML value (strings, ints, floats, bools, null, inline lists, empty dict)."""
    val = raw.strip()
    if val == "" or val in ("null", "Null", "NULL", "~"):
        return None
    if val in ("true", "True", "TRUE"):
        return True
    if val in ("false", "False", "FALSE"):
        return False
    if len(val) >= 2 and ((val[0] == '"' and val[-1] == '"') or (val[0] == "'" and val[-1] == "'")):
        return json.loads(val) if val[0] == '"' else val[1:-1]
    if val == "{}":
        return {}
    if val.startswith("[") and val.endswith("]"):
        inner = val[1:-1].strip()
        return [] if not inner else [_parse_yaml_scalar(part) for part in inner.split(",")]
    try:
        return int(val.replace("_", ""))
    except ValueError:
        pass
    try:
        f = float(val.replace("_", ""))
        if math.isfinite(f):
            return f
    except ValueError:
        pass
    return val


def _strip_yaml_comment(line: str) -> str:
    in_sq = False
    in_dq = False
    for idx, ch in enumerate(line):
        if ch == "'" and not in_dq:
            in_sq = not in_sq
        elif ch == '"' and not in_sq:
            in_dq = not in_dq
        elif ch == "#" and not in_sq and not in_dq and (idx == 0 or line[idx - 1].isspace()):
            return line[:idx]
    return line


def _is_list_item(content: str) -> bool:
    return content == "-" or content.startswith("- ")


def parse_minimal_yaml(text: str) -> dict[str, Any]:
    """Fallback parser for the indentation-based YAML subset used in `experiments/configs/*.yaml`."""
    lines: list[tuple[int, str]] = []
    for raw_line in text.splitlines():
        cleaned = _strip_yaml_comment(raw_line).rstrip()
        if cleaned.strip():
            indent = len(cleaned) - len(cleaned.lstrip(" "))
            lines.append((indent, cleaned.lstrip(" ")))

    def _parse_block(idx: int, min_indent: int) -> tuple[Any, int]:
        if idx >= len(lines):
            return {}, idx
        if _is_list_item(lines[idx][1]):
            items: list[Any] = []
            list_indent = lines[idx][0]
            while idx < len(lines) and lines[idx][0] == list_indent and _is_list_item(lines[idx][1]):
                rest = lines[idx][1][1:].strip()
                idx += 1
                if not rest:
                    sub, idx = _parse_block(idx, list_indent + 1)
                    items.append(sub)
                elif (": " in rest or rest.endswith(":")) and not (rest.startswith('"') or rest.startswith("'")):
                    k, v_str = rest.split(":", 1)
                    entry: dict[str, Any] = {k.strip(): _parse_yaml_scalar(v_str)}
                    if idx < len(lines) and lines[idx][0] > list_indent:
                        sub, idx = _parse_block(idx, lines[idx][0])
                        if not isinstance(sub, dict):
                            raise ValueError("Expected mapping inside YAML list entry.")
                        entry.update(sub)
                    items.append(entry)
                else:
                    items.append(_parse_yaml_scalar(rest))
            return items, idx

        mapping: dict[str, Any] = {}
        map_indent = lines[idx][0]
        while idx < len(lines) and lines[idx][0] >= min_indent:
            cur_indent, content = lines[idx]
            if cur_indent < map_indent:
                break
            if cur_indent > map_indent or _is_list_item(content):
                raise ValueError(f"Unexpected YAML indentation near: {content!r}")
            if ":" not in content:
                raise ValueError(f"Expected 'key: value' near: {content!r}")
            k, v_str = content.split(":", 1)
            key = k.strip().strip("'\"")
            v_trimmed = v_str.strip()
            idx += 1
            if v_trimmed == "":
                if idx < len(lines) and (
                    lines[idx][0] > map_indent
                    or (lines[idx][0] == map_indent and _is_list_item(lines[idx][1]))
                ):
                    val, idx = _parse_block(idx, lines[idx][0])
                else:
                    val = None
            else:
                val = _parse_yaml_scalar(v_trimmed)
            mapping[key] = val
        return mapping, idx

    parsed, end_idx = _parse_block(0, 0)
    if end_idx != len(lines) or not isinstance(parsed, dict):
        raise ValueError("Top-level YAML document must be a single well-indented mapping.")
    return parsed


def load_yaml_or_json(path: str | Path) -> dict[str, Any]:
    """Load a `.yaml`, `.yml`, or `.json` config file (uses PyYAML if installed, else `parse_minimal_yaml`)."""
    src = Path(path)
    text = src.read_text(encoding="utf-8")
    if src.suffix.lower() == ".json":
        obj = json.loads(text)
    else:
        try:
            import yaml  # type: ignore[import-untyped]
        except ImportError:
            obj = parse_minimal_yaml(text)
        else:
            obj = yaml.safe_load(text)
    if not isinstance(obj, dict):
        raise ValueError(f"Config file {src} must deserialize to a mapping, got {type(obj).__name__}.")
    return obj


@dataclass(frozen=True)
class PhaseSpec:
    """Single continual-learning domain phase (strictly untagged raw UTF-8 byte stream)."""

    name: str
    dataset_id: str
    train_bytes: int
    val_bytes: int
    prompt: str
    dataset_config: str | None = None
    train_split: str = "train"
    val_split: str | None = None
    format_kind: str = "text"

    def __post_init__(self) -> None:
        _check_str("phase.name", self.name)
        _check_str("phase.dataset_id", self.dataset_id)
        _check_int("phase.train_bytes", self.train_bytes, min_val=64)
        _check_int("phase.val_bytes", self.val_bytes, min_val=64)
        _check_str("phase.prompt", self.prompt)
        _check_str("phase.train_split", self.train_split)
        _check_str("phase.format_kind", self.format_kind, VALID_FORMAT_KINDS)
        if self.dataset_config is not None:
            _check_str("phase.dataset_config", self.dataset_config)
        if self.val_split is not None:
            _check_str("phase.val_split", self.val_split)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> PhaseSpec:
        return cls(
            name=data["name"],
            dataset_id=data["dataset_id"],
            dataset_config=data.get("dataset_config"),
            train_split=data.get("train_split", "train"),
            val_split=data.get("val_split"),
            format_kind=data.get("format_kind", "text"),
            train_bytes=data["train_bytes"],
            val_bytes=data["val_bytes"],
            prompt=data["prompt"],
        )


@dataclass(frozen=True)
class ExperimentConfig:
    """Validated top-level configuration for a 3-phase Level 6B/6C/6D continual benchmark."""

    name: str
    phases: tuple[PhaseSpec, ...]
    model_kind: str = "spring_v6"
    preset: str = "preset_10m"
    model_overrides: dict[str, Any] = field(default_factory=dict)
    seed: int = 20266100
    device: str = "auto"
    compute_dtype: str = "auto"
    batch_size: int = 32
    chunk_bytes: int = 256
    eval_batch_size: int = 16
    hot_plug_before_phase3: int = 2
    relax_steps: int = 5
    checkpoint_every_steps: int = 200
    profile_warmup_steps: int = 3
    profile_steps: int = 5
    vram_probe_seq_lens: tuple[int, ...] = (128, 512, 2048)
    generation_bytes: int = 128
    generation_temperature: float = 0.8
    output_dir: str = "runs/level6b"

    def __post_init__(self) -> None:
        _check_str("name", self.name)
        _check_str("model_kind", self.model_kind, VALID_MODEL_KINDS)
        _check_str("preset", self.preset, VALID_PRESETS)
        _check_str("device", self.device, VALID_DEVICES)
        _check_str("compute_dtype", self.compute_dtype, VALID_COMPUTE_DTYPES)
        _check_str("output_dir", self.output_dir)
        _check_int("seed", self.seed, min_val=0)
        _check_int("batch_size", self.batch_size, min_val=1)
        _check_int("chunk_bytes", self.chunk_bytes, min_val=8)
        _check_int("eval_batch_size", self.eval_batch_size, min_val=1)
        _check_int("hot_plug_before_phase3", self.hot_plug_before_phase3, min_val=0)
        _check_int("relax_steps", self.relax_steps, min_val=0)
        _check_int("checkpoint_every_steps", self.checkpoint_every_steps, min_val=0)
        _check_int("profile_warmup_steps", self.profile_warmup_steps, min_val=0)
        _check_int("profile_steps", self.profile_steps, min_val=0)
        _check_int("generation_bytes", self.generation_bytes, min_val=0)
        _check_float("generation_temperature", self.generation_temperature, min_incl=0.0)
        if not isinstance(self.model_overrides, dict):
            raise TypeError("model_overrides must be a dict.")
        if len(self.phases) != 3:
            raise ValueError(f"Expected exactly 3 continual phases for 3x3 BPB matrix, got {len(self.phases)}.")
        names = [p.name for p in self.phases]
        if len(set(names)) != 3:
            raise ValueError(f"Phase names must be unique, got {names}.")
        for seq_len in self.vram_probe_seq_lens:
            _check_int("vram_probe_seq_lens item", seq_len, min_val=8)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["vram_probe_seq_lens"] = list(self.vram_probe_seq_lens)
        d["phases"] = [asdict(p) for p in self.phases]
        return d

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ExperimentConfig:
        raw_phases = data.get("phases")
        if not isinstance(raw_phases, (list, tuple)):
            raise ValueError("Config must specify 'phases' as a list of 3 phase mappings.")
        phases = tuple(PhaseSpec.from_dict(p) for p in raw_phases)
        raw_seq_lens = data.get("vram_probe_seq_lens", (128, 512, 2048))
        if not isinstance(raw_seq_lens, (list, tuple)):
            raise TypeError("vram_probe_seq_lens must be a list or tuple of ints.")
        seq_lens = tuple(raw_seq_lens)
        overrides = dict(data.get("model_overrides") or {})
        return cls(
            name=data["name"],
            phases=phases,
            model_kind=data.get("model_kind", "spring_v6"),
            preset=data.get("preset", "preset_10m"),
            model_overrides=overrides,
            seed=data.get("seed", 20266100),
            device=data.get("device", "auto"),
            compute_dtype=data.get("compute_dtype", "auto"),
            batch_size=data.get("batch_size", 32),
            chunk_bytes=data.get("chunk_bytes", 256),
            eval_batch_size=data.get("eval_batch_size", 16),
            hot_plug_before_phase3=data.get("hot_plug_before_phase3", 2),
            relax_steps=data.get("relax_steps", 5),
            checkpoint_every_steps=data.get("checkpoint_every_steps", 200),
            profile_warmup_steps=data.get("profile_warmup_steps", 3),
            profile_steps=data.get("profile_steps", 5),
            vram_probe_seq_lens=seq_lens,
            generation_bytes=data.get("generation_bytes", 128),
            generation_temperature=data.get("generation_temperature", 0.8),
            output_dir=data.get("output_dir", "runs/level6b"),
        )

    @classmethod
    def from_file(cls, path: str | Path) -> ExperimentConfig:
        return cls.from_dict(load_yaml_or_json(path))
