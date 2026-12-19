"""Configurable, platform-aware keyboard shortcuts.

The module is intentionally GUI-free.  It turns key presses into stable
``mod+shift+x`` strings, parses/validates user assignments and exposes the
registry used by both the application and the settings dialog.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from typing import Any, Iterable, Mapping


@dataclass(frozen=True, slots=True)
class ActionSpec:
    action_id: str
    title: str
    category: str
    description: str
    default: str | None
    fixed: bool = False


# Keep the order: it is also the order in the "Горячие клавиши" settings tab.
ACTIONS: tuple[ActionSpec, ...] = (
    ActionSpec(
        "tool.select",
        "Выбор / правка",
        "Инструменты",
        "Выбирать бокс, двигать его и менять размер за ручки.",
        "v",
    ),
    ActionSpec(
        "tool.new",
        "Новый бокс",
        "Инструменты",
        "Рисовать новый бокс. На видео создаётся новый трек. Инструмент остаётся активным.",
        "b",
    ),
    ActionSpec(
        "tool.into_track",
        "Бокс в выбранный трек",
        "Инструменты",
        "Добавить или заменить бокс выбранного трека на текущем кадре. Только для видео.",
        "t",
    ),
    ActionSpec(
        "tool.region_into_track",
        "Область → в существующие треки",
        "Нейросеть",
        "Распознать область и обновить только существующие треки: новые треки не создаются.",
        "r",
    ),
    ActionSpec(
        "tool.region_new_track",
        "Область → новые треки",
        "Нейросеть",
        "Распознать область и создать новые треки/боксы для найденных объектов.",
        "e",
    ),
    ActionSpec(
        "nn.full_frame",
        "Весь кадр → NN",
        "Нейросеть",
        "Запустить детектор на всём текущем кадре или изображении.",
        "w",
    ),
    ActionSpec(
        "nn.full_video",
        "Авторазметка всего видео",
        "Нейросеть",
        "Запустить выбранную YOLO-модель по всем кадрам видео и сохранить результат в новую папку.",
        "shift+w",
    ),
    ActionSpec(
        "mask.refine",
        "Уточнить по маске",
        "Нейросеть",
        "Уточнить выбранный бокс маской; с включённым «Всё видео» запускает или останавливает пакетную обработку.",
        "q",
    ),
    ActionSpec(
        "view.fit",
        "Вписать кадр",
        "Навигация",
        "Вернуть масштаб и центрировать кадр.",
        "f",
    ),
    ActionSpec(
        "nav.step_prev",
        "Предыдущий кадр",
        "Навигация",
        "Шаг на один кадр видео или на одно фото назад.",
        "a",
    ),
    ActionSpec(
        "nav.step_next",
        "Следующий кадр",
        "Навигация",
        "Шаг на один кадр видео или на одно фото вперёд.",
        "d",
    ),
    ActionSpec(
        "nav.step10_prev",
        "На 10 кадров назад",
        "Навигация",
        "Шаг на 10 кадров или 10 фото назад.",
        "shift+a",
    ),
    ActionSpec(
        "nav.step10_next",
        "На 10 кадров вперёд",
        "Навигация",
        "Шаг на 10 кадров или 10 фото вперёд.",
        "shift+d",
    ),
    ActionSpec(
        "nav.first",
        "Первый кадр",
        "Навигация",
        "Перейти к первому кадру видео или первому фото.",
        "shift+z",
    ),
    ActionSpec(
        "nav.last",
        "Последний кадр",
        "Навигация",
        "Перейти к последнему кадру видео или последнему фото.",
        "shift+c",
    ),
    ActionSpec(
        "transport.play_pause",
        "Пуск / пауза",
        "Навигация",
        "Воспроизвести или остановить видео.",
        "space",
    ),
    ActionSpec(
        "box.delete",
        "Удалить бокс",
        "Правка",
        "Удалить выбранный бокс на текущем кадре.",
        "x",
    ),
    ActionSpec(
        "track.delete",
        "Удалить трек",
        "Правка",
        "Удалить выбранный трек со всех кадров. Действие можно отменить.",
        "shift+x",
    ),
    ActionSpec(
        "track.prolong_prev",
        "Продлить трек назад",
        "Правка",
        "Скопировать текущий бокс трека на предыдущий кадр и перейти к нему.",
        "z",
    ),
    ActionSpec(
        "track.prolong_next",
        "Продлить трек вперёд",
        "Правка",
        "Скопировать текущий бокс трека на следующий кадр и перейти к нему.",
        "c",
    ),
    ActionSpec(
        "track.fill_gaps",
        "Заполнить пропуски трека",
        "Правка",
        "Линейно интерполировать боксы между соседними кадрами трека.",
        "g",
    ),
    ActionSpec(
        "track.id_edit",
        "Перейти к номеру трека",
        "Правка",
        "Перевести фокус в поле ID выбранного трека и выделить текст.",
        None,
    ),
    ActionSpec(
        "selection.clear",
        "Отмена / снять выделение",
        "Правка",
        "Отменить перетаскивание, выйти из активного инструмента или снять выделение. Клавиша закреплена.",
        "escape",
        fixed=True,
    ),
    ActionSpec(
        "app.undo",
        "Отменить",
        "Файл",
        "Отменить последнее изменение разметки.",
        "mod+z",
    ),
    ActionSpec(
        "app.redo",
        "Повторить",
        "Файл",
        "Повторить отменённое изменение.",
        "mod+shift+z",
    ),
    ActionSpec(
        "app.save",
        "Сохранить",
        "Файл",
        "Сохранить разметку в текущую папку.",
        "mod+s",
    ),
    ActionSpec(
        "app.save_as",
        "Сохранить в папку…",
        "Файл",
        "Выбрать папку и сохранить разметку.",
        "mod+shift+s",
    ),
    ActionSpec(
        "app.open_file",
        "Открыть файл…",
        "Файл",
        "Открыть видео или изображение.",
        "mod+o",
    ),
    ActionSpec(
        "app.open_folder",
        "Открыть папку…",
        "Файл",
        "Открыть папку с изображениями.",
        "mod+shift+o",
    ),
    ActionSpec(
        "app.load_labels",
        "Загрузить разметку…",
        "Файл",
        "Загрузить готовую разметку JSON или CVAT XML.",
        "mod+l",
    ),
    ActionSpec(
        "app.settings",
        "Настройки",
        "Интерфейс",
        "Открыть настройки модели маски, вычислений и горячих клавиш.",
        "mod+comma",
    ),
    ActionSpec(
        "app.help",
        "Справка",
        "Интерфейс",
        "Открыть краткую справку и список горячих клавиш.",
        "f1",
    ),
)

ACTION_BY_ID: dict[str, ActionSpec] = {action.action_id: action for action in ACTIONS}

_MODIFIER_ORDER = ("mod", "ctrl", "alt", "shift")
_MODIFIER_ALIASES = {
    "mod": "mod",
    "ctrl": "ctrl",
    "control": "ctrl",
    "cmd": "cmd",
    "command": "cmd",
    "alt": "alt",
    "option": "alt",
    "shift": "shift",
}

_SPECIAL_KEYS = {
    "space",
    "left",
    "right",
    "up",
    "down",
    "home",
    "end",
    "delete",
    "backspace",
    "return",
    "escape",
    "tab",
    "pageup",
    "pagedown",
    "insert",
    "comma",
    "period",
    "slash",
    "minus",
    "equal",
    "bracketleft",
    "bracketright",
    "backslash",
    "semicolon",
    "apostrophe",
    "grave",
    "plus",
    "underscore",
    "asterisk",
    "ampersand",
    "numbersign",
    "exclam",
    "at",
    "dollar",
    "percent",
    "asciicircum",
    "parenleft",
    "parenright",
    "braceleft",
    "braceright",
    "bar",
    "colon",
    "quotedbl",
    "less",
    "greater",
    "question",
    "asciitilde",
    *{f"f{i}" for i in range(1, 13)},
}

_SHIFTED_KEY_MAP = {
    "exclam": "1",
    "at": "2",
    "numbersign": "3",
    "dollar": "4",
    "percent": "5",
    "asciicircum": "6",
    "ampersand": "7",
    "asterisk": "8",
    "parenleft": "9",
    "parenright": "0",
    "underscore": "minus",
    "plus": "equal",
    "braceleft": "bracketleft",
    "braceright": "bracketright",
    "bar": "backslash",
    "colon": "semicolon",
    "quotedbl": "apostrophe",
    "less": "comma",
    "greater": "period",
    "question": "slash",
    "asciitilde": "grave",
}

_CYRILLIC_TO_LATIN = {
    "й": "q",
    "ц": "w",
    "у": "e",
    "к": "r",
    "е": "t",
    "н": "y",
    "г": "u",
    "ш": "i",
    "щ": "o",
    "з": "p",
    "ф": "a",
    "ы": "s",
    "в": "d",
    "а": "f",
    "п": "g",
    "р": "h",
    "о": "j",
    "л": "k",
    "д": "l",
    "ж": "semicolon",
    "э": "apostrophe",
    "я": "z",
    "ч": "x",
    "с": "c",
    "м": "v",
    "и": "b",
    "т": "n",
    "ь": "m",
    "б": "comma",
    "ю": "period",
    "ё": "grave",
}

_MODIFIER_KEYNAMES = {
    "shift_l",
    "shift_r",
    "control_l",
    "control_r",
    "alt_l",
    "alt_r",
    "meta_l",
    "meta_r",
    "super_l",
    "super_r",
    "caps_lock",
    "num_lock",
    "command",
    "option",
    "win_l",
    "win_r",
}

_DISPLAY_KEYS = {
    "space": "Пробел",
    "left": "←",
    "right": "→",
    "up": "↑",
    "down": "↓",
    "home": "Home",
    "end": "End",
    "delete": "Delete",
    "backspace": "Backspace",
    "return": "Enter",
    "escape": "Esc",
    "tab": "Tab",
    "pageup": "PageUp",
    "pagedown": "PageDown",
    "insert": "Insert",
    "comma": ",",
    "period": ".",
    "slash": "/",
    "minus": "-",
    "equal": "=",
    "bracketleft": "[",
    "bracketright": "]",
    "backslash": "\\",
    "semicolon": ";",
    "apostrophe": "'",
    "grave": "`",
    "plus": "+",
    "underscore": "_",
    "asterisk": "*",
    "ampersand": "&",
    "numbersign": "#",
    "exclam": "!",
    "at": "@",
    "dollar": "$",
    "percent": "%",
    "asciicircum": "^",
    "parenleft": "(",
    "parenright": ")",
    "braceleft": "{",
    "braceright": "}",
    "bar": "|",
    "colon": ":",
    "quotedbl": '"',
    "less": "<",
    "greater": ">",
    "question": "?",
    "asciitilde": "~",
}


def detect_platform() -> str:
    if sys.platform == "darwin":
        return "darwin"
    if sys.platform.startswith("win"):
        return "win32"
    return "linux"


def _key_from_keysym(keysym: str) -> tuple[str, bool] | None:
    """Return (canonical key token, add_shift) for a Tk keysym."""
    raw = (keysym or "").strip()
    if not raw:
        return None
    name = raw.lower()
    if name in _MODIFIER_KEYNAMES:
        return None
    if name == "kp_enter":
        return "return", False
    if name == "iso_left_tab":
        return "tab", True
    if name in _CYRILLIC_TO_LATIN:
        return _CYRILLIC_TO_LATIN[name], False
    if name in _SHIFTED_KEY_MAP:
        return _SHIFTED_KEY_MAP[name], True
    if len(name) == 1 and (name.isalpha() or name.isdigit()):
        return name, False
    if name in _SPECIAL_KEYS:
        return name, False
    return None


def _normalize_saved_key(token: str) -> str:
    token = token.strip().lower()
    if token in _CYRILLIC_TO_LATIN:
        return _CYRILLIC_TO_LATIN[token]
    if token in _SHIFTED_KEY_MAP:
        return _SHIFTED_KEY_MAP[token]
    if token in ("enter", "kp_enter"):
        return "return"
    if token in ("esc", "escape"):
        return "escape"
    if token in ("del", "delete"):
        return "delete"
    if token in ("backspace", "back_space"):
        return "backspace"
    if token in ("page_up", "pageup"):
        return "pageup"
    if token in ("page_down", "pagedown"):
        return "pagedown"
    if token in ("up", "down", "left", "right", "home", "end", "tab", "insert"):
        return token
    if token in _SPECIAL_KEYS:
        return token
    if len(token) == 1 and (token.isalpha() or token.isdigit()):
        return token
    raise ValueError(f"неизвестная клавиша: {token!r}")


def parse_chord(text: str, platform: str | None = None) -> str:
    """Normalize a user-written chord to ``mod+shift+a``."""
    platform = platform or detect_platform()
    value = (text or "").strip()
    if not value:
        return ""
    parts = [part.strip().lower() for part in value.split("+")]
    if any(not part for part in parts):
        raise ValueError(f"некорректная комбинация: {text!r}")
    key = _normalize_saved_key(parts[-1])
    mods: set[str] = set()
    for token in parts[:-1]:
        canonical = _MODIFIER_ALIASES.get(token)
        if canonical is None:
            raise ValueError(f"неизвестный модификатор: {token!r}")
        if canonical == "cmd":
            if platform != "darwin":
                raise ValueError("Command доступен только в macOS")
            canonical = "mod"
        if canonical == "ctrl":
            if platform == "darwin":
                mods.add("ctrl")
            else:
                # Ctrl and the platform's primary modifier are the same key.
                mods.add("mod")
        elif canonical == "mod":
            # On non-mac systems ``mod`` is Ctrl; on mac it is Command.
            mods.add("mod")
        else:
            mods.add(canonical)
    ordered = [modifier for modifier in _MODIFIER_ORDER if modifier in mods]
    return "+".join([*ordered, key])


def canonical_bindings() -> dict[str, str]:
    return {
        action.action_id: (
            parse_chord(action.default, "linux") if action.default else ""
        )
        for action in ACTIONS
    }


def default_bindings(platform: str | None = None) -> dict[str, str]:
    platform = platform or detect_platform()
    result: dict[str, str] = {}
    for action in ACTIONS:
        result[action.action_id] = (
            parse_chord(action.default, platform) if action.default else ""
        )
    return result


def chord_from_event(event: Any, platform: str | None = None) -> str | None:
    """Convert a Tk key event into a canonical chord, or None for modifiers."""
    platform = platform or detect_platform()
    parsed = _key_from_keysym(getattr(event, "keysym", ""))
    if parsed is None:
        return None
    key, extra_shift = parsed
    state = int(getattr(event, "state", 0) or 0)
    mods: set[str] = set()
    if state & 0x0001:
        mods.add("shift")
    if platform == "darwin":
        if state & 0x0004:
            mods.add("ctrl")
        if state & 0x0008:  # Mod1 on Aqua is Command
            mods.add("mod")
        if state & 0x0010:  # Mod2 on Aqua is Option
            mods.add("alt")
    else:
        if state & 0x0004:
            mods.add("mod")
        if state & 0x0008:
            mods.add("alt")
    if extra_shift:
        mods.add("shift")
    ordered = [modifier for modifier in _MODIFIER_ORDER if modifier in mods]
    return "+".join([*ordered, key])


def display_chord(chord: str, platform: str | None = None) -> str:
    platform = platform or detect_platform()
    if not chord:
        return "не назначено"
    try:
        normalized = parse_chord(chord, platform)
    except ValueError:
        return chord
    if not normalized:
        return "не назначено"
    parts = normalized.split("+")
    key = parts[-1]
    mods = parts[:-1]
    shown_mods = []
    for modifier in mods:
        if modifier == "mod":
            shown_mods.append("⌘" if platform == "darwin" else "Ctrl")
        elif modifier == "ctrl":
            shown_mods.append("Ctrl")
        elif modifier == "alt":
            shown_mods.append("⌥" if platform == "darwin" else "Alt")
        elif modifier == "shift":
            shown_mods.append("Shift")
    shown_key = _DISPLAY_KEYS.get(key, key.upper() if len(key) == 1 else key)
    return "+".join([*shown_mods, shown_key])


class Keymap:
    """Effective shortcuts for all registered actions."""

    def __init__(
        self,
        bindings: Mapping[str, str] | None = None,
        platform: str | None = None,
    ) -> None:
        self.platform = platform or detect_platform()
        self.bindings = default_bindings(self.platform)
        if bindings:
            for action_id, chord in bindings.items():
                if action_id not in ACTION_BY_ID:
                    continue
                try:
                    value = parse_chord(str(chord), self.platform) if chord else ""
                except ValueError:
                    continue
                self.bindings[action_id] = value

    def binding(self, action_id: str) -> str:
        return self.bindings.get(action_id, "")

    def display(self, action_id: str) -> str:
        return display_chord(self.bindings.get(action_id, ""), self.platform)

    def action_for_event(self, event: Any) -> str | None:
        chord = chord_from_event(event, self.platform)
        if not chord:
            return None
        for action_id, current in self.bindings.items():
            if current and current == chord:
                return action_id
        return None

    def conflict(self, action_id: str, chord: str) -> str | None:
        normalized = parse_chord(chord, self.platform) if chord else ""
        if not normalized:
            return None
        for other_id, current in self.bindings.items():
            if other_id != action_id and current == normalized:
                return other_id
        return None

    def set_binding(self, action_id: str, chord: str) -> None:
        spec = ACTION_BY_ID.get(action_id)
        if spec is None:
            raise KeyError(action_id)
        if spec.fixed:
            raise ValueError(f"клавиша для «{spec.title}» закреплена")
        self.bindings[action_id] = parse_chord(chord, self.platform) if chord else ""

    def reset(self) -> None:
        self.bindings = default_bindings(self.platform)

    def overrides(self, base: Mapping[str, str] | None = None) -> dict[str, str]:
        base = base or default_bindings(self.platform)
        return {
            action_id: chord
            for action_id, chord in self.bindings.items()
            if base.get(action_id, "") != chord
        }

    def actions(self) -> Iterable[ActionSpec]:
        return ACTIONS
