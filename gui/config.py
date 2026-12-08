from __future__ import annotations

import json
import os
from pathlib import Path


DEFAULTS = {
    "width": 900,
    "height": 320,
    "font_size": 28,
    "opacity": 0.88,
    "show_source": True,
}


class GuiConfig:
    def __init__(self):
        base = Path(os.environ.get("XDG_CONFIG_HOME", Path.home() / ".config"))
        self.path = base / "live-subtitle" / "gui.json"
        self.data = dict(DEFAULTS)
        self.load()

    def load(self) -> None:
        try:
            loaded = json.loads(self.path.read_text())
        except (OSError, ValueError):
            return
        if isinstance(loaded, dict):
            self.data.update({k: v for k, v in loaded.items() if k in DEFAULTS})

    def save(self) -> None:
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(json.dumps(self.data, indent=2, ensure_ascii=False))
        except OSError:
            pass

    def get(self, key):
        return self.data.get(key, DEFAULTS.get(key))

    def update(self, **values) -> None:
        self.data.update(values)
        self.save()
