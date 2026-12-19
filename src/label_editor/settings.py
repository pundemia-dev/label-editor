"""Persistent per-user editor settings.

Settings are stored outside of datasets and output folders.  The file is
atomic to avoid losing shortcuts after an interrupted save.
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .keymap import Keymap, default_bindings, detect_platform


SETTINGS_VERSION = 1


@dataclass
class Settings:
    mask_model: str = "MobileSAM"
    device: str = "GPU"
    bindings: dict[str, str] = field(default_factory=default_bindings)
    load_error: str = ""


def config_dir() -> Path:
    override = os.environ.get("LABEL_EDITOR_CONFIG_DIR", "").strip()
    if override:
        return Path(override).expanduser()
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Application Support" / "label-editor"
    if sys.platform.startswith("win"):
        base = os.environ.get("APPDATA")
        return Path(base) / "label-editor" if base else Path.home() / ".label-editor"
    base = os.environ.get("XDG_CONFIG_HOME")
    return (Path(base) / "label-editor") if base else (Path.home() / ".config" / "label-editor")


def settings_path() -> Path:
    override = os.environ.get("LABEL_EDITOR_CONFIG", "").strip()
    if override:
        return Path(override).expanduser()
    return config_dir() / "settings.json"


def user_models_dir() -> Path:
    return config_dir() / "models"


def model_presets_path() -> Path:
    return config_dir() / "models.json"


def discover_user_models() -> list[Path]:
    """Return custom ``.pt`` models placed in ``<config>/models``."""
    directory = user_models_dir()
    if not directory.is_dir():
        return []
    return sorted(
        path for path in directory.glob("*.pt") if path.is_file()
    )


def _resolve_model_path(value: str) -> Path:
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = config_dir() / path
    return path.resolve()


def load_model_presets() -> list[dict[str, Any]]:
    """Read optional user model presets from ``<config>/models.json``.

    Format::

        {"models": [
            {"name": "my model", "path": "models/my.pt",
             "classes": "my_class", "conf": 0.4, "imgsz": 1280}
        ]}
    """
    path = model_presets_path()
    if not path.exists():
        return []
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, UnicodeError):
        return []
    if isinstance(raw, dict):
        items = raw.get("models", [])
    else:
        items = raw
    if not isinstance(items, list):
        return []
    presets: list[dict[str, Any]] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        model_text = str(item.get("path") or item.get("model") or "").strip()
        if not model_text:
            continue
        try:
            resolved = _resolve_model_path(model_text)
        except OSError:
            continue
        preset: dict[str, Any] = {
            "path": str(resolved),
            "name": str(item.get("name") or resolved.name),
        }
        classes = str(item.get("classes") or "").strip()
        if classes:
            preset["classes"] = classes
        try:
            conf = float(item["conf"])
        except (KeyError, TypeError, ValueError):
            conf = None
        if conf is not None:
            preset["conf"] = max(0.0, min(1.0, conf))
        try:
            imgsz = int(item["imgsz"])
        except (KeyError, TypeError, ValueError):
            imgsz = None
        if imgsz is not None and imgsz > 0:
            preset["imgsz"] = imgsz
        presets.append(preset)
    return presets


def default_settings(platform: str | None = None) -> Settings:
    platform = platform or detect_platform()
    return Settings(bindings=default_bindings(platform))


def _clean_loaded_bindings(raw: Any, platform: str) -> dict[str, str]:
    merged: dict[str, str] = {}
    if isinstance(raw, dict):
        for action_id, value in raw.items():
            if not isinstance(action_id, str):
                continue
            if value is None:
                merged[action_id] = ""
            elif isinstance(value, str):
                merged[action_id] = value
    keymap = Keymap(merged, platform=platform)
    return dict(keymap.bindings)


def load_settings(path: Path | None = None) -> Settings:
    path = path or settings_path()
    platform = detect_platform()
    defaults = default_settings(platform)
    if not path.exists():
        return defaults
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, UnicodeError) as exc:
        defaults.load_error = f"Настройки не прочитаны: {exc}"
        return defaults
    if not isinstance(raw, dict):
        defaults.load_error = "Настройки не прочитаны: ожидался JSON-объект"
        return defaults
    platform = detect_platform()
    mask_model = raw.get("masks", {}).get("model") if isinstance(raw.get("masks"), dict) else raw.get("mask_model")
    if not isinstance(mask_model, str) or not mask_model:
        mask_model = defaults.mask_model
    device = raw.get("compute", {}).get("device") if isinstance(raw.get("compute"), dict) else raw.get("device")
    if not isinstance(device, str) or not device:
        device = defaults.device
    bindings = _clean_loaded_bindings(raw.get("bindings"), platform)
    result = Settings(
        mask_model=mask_model,
        device=device,
        bindings=bindings,
    )
    if raw.get("version") not in (None, SETTINGS_VERSION):
        result.load_error = (
            f"Настройки версии {raw.get('version')!r} прочитаны частично"
        )
    return result


def save_settings(settings: Settings, path: Path | None = None) -> None:
    path = path or settings_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "version": SETTINGS_VERSION,
        "masks": {"model": settings.mask_model},
        "compute": {"device": settings.device},
        "bindings": dict(settings.bindings),
    }
    fd, tmp_name = tempfile.mkstemp(
        prefix=".settings-",
        suffix=".json.tmp",
        dir=str(path.parent),
        text=True,
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, path)
    except Exception:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise
