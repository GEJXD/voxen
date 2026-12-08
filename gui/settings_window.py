from __future__ import annotations

import gi

gi.require_version("Gtk", "4.0")
gi.require_version("Adw", "1")
from gi.repository import Adw, Gtk


TARGETS = [
    ("auto", "自动（中文 ↔ 英文）"),
    ("zh", "中文"),
    ("en", "English"),
    ("ja", "日本語"),
    ("ko", "한국어"),
    ("fr", "Français"),
    ("de", "Deutsch"),
    ("es", "Español"),
    ("ru", "Русский"),
    ("pt", "Português"),
    ("it", "Italiano"),
]


class SettingsWindow(Adw.PreferencesWindow):
    def __init__(self, main, backend, cfg):
        super().__init__(transient_for=main, modal=False)
        self.set_title("首选项")
        self.set_default_size(540, 700)
        self.set_search_enabled(False)
        self._main = main
        self._backend = backend
        self._cfg = cfg
        self._loading = True
        self._device_entries: list[tuple[str, str]] = []
        self._build()
        self._load_devices()
        self._sync_target(main.target)
        self._loading = False

    # ------------------------------------------------------------------ UI
    def _build(self) -> None:
        page = Adw.PreferencesPage(title="字幕", icon_name="emblem-system-symbolic")

        audio = Adw.PreferencesGroup(
            title="音频源",
            description="系统声音选 Output 的 monitor；说话人声音选 microphone。",
        )
        self.device_row = Adw.ComboRow(title="捕获设备")
        self.device_row.connect("notify::selected", self._on_device_selected)
        audio.add(self.device_row)
        page.add(audio)

        translation = Adw.PreferencesGroup(
            title="翻译",
            description="自动：中文/粤语 → 英语，其它语言 → 中文。",
        )
        self.target_row = Adw.ComboRow(title="目标语言")
        self.target_row.set_model(Gtk.StringList(strings=[label for _, label in TARGETS]))
        self.target_row.connect("notify::selected", self._on_target_selected)
        translation.add(self.target_row)
        page.add(translation)

        appearance = Adw.PreferencesGroup(title="显示")
        self.source_switch = Adw.SwitchRow(title="显示原文", subtitle="在译文上方显示识别原文")
        self.source_switch.set_active(bool(self._cfg.get("show_source")))
        self.source_switch.connect("notify::active", self._on_show_source)
        appearance.add(self.source_switch)

        font_row = Adw.ActionRow(title="字号", subtitle="译文大小")
        self.font_scale = Gtk.Scale.new_with_range(Gtk.Orientation.HORIZONTAL, 16, 52, 1)
        self.font_scale.set_value(self._cfg.get("font_size"))
        self.font_scale.set_size_request(190, -1)
        self.font_scale.set_draw_value(True)
        self.font_scale.set_digits(0)
        self.font_scale.connect("value-changed", self._on_font)
        font_row.add_suffix(self.font_scale)
        appearance.add(font_row)

        opacity_row = Adw.ActionRow(title="不透明度")
        self.opacity_scale = Gtk.Scale.new_with_range(Gtk.Orientation.HORIZONTAL, 0.25, 1.0, 0.01)
        self.opacity_scale.set_value(self._cfg.get("opacity"))
        self.opacity_scale.set_size_request(190, -1)
        self.opacity_scale.set_draw_value(True)
        self.opacity_scale.set_digits(2)
        self.opacity_scale.connect("value-changed", self._on_opacity)
        opacity_row.add_suffix(self.opacity_scale)
        appearance.add(opacity_row)
        page.add(appearance)

        history = Adw.PreferencesGroup(title="历史")
        history_row = Adw.ActionRow(title="字幕历史", subtitle="查看本次会话的全部原文与译文", activatable=True)
        history_row.connect("activated", lambda *_: self._main.show_history())
        history.add(history_row)
        page.add(history)

        backend = Adw.PreferencesGroup(title="服务")
        backend.add(Adw.ActionRow(title="服务地址", subtitle=self._backend.base_url))
        backend.add(Adw.ActionRow(
            title="模型",
            subtitle="Qwen3-ASR-1.7B + Hy-MT3-1.8B StreamRevise",
        ))
        page.add(backend)
        self.add(page)

    def _load_devices(self) -> None:
        self._device_entries = [
            ("default", "默认系统声音（跟随默认输出）"),
            ("mic", "默认麦克风"),
        ]
        self._loading = True
        self.device_row.set_model(Gtk.StringList(strings=[label for _, label in self._device_entries]))
        self._sync_device(self._main.device_requested or self._main.device)
        self._loading = False
        self._backend.call_async(
            self._backend.devices,
            on_success=self._on_devices_loaded,
            on_error=self._on_devices_error,
        )

    def _on_devices_loaded(self, data: dict) -> None:
        entries: list[tuple[str, str]] = [
            ("default", "默认系统声音（跟随默认输出）"),
            ("mic", "默认麦克风"),
        ]
        for item in data.get("devices", []):
            name = item.get("name", "")
            if not name:
                continue
            prefix = "系统" if item.get("monitor") else "麦克"
            desc = item.get("description") or name
            if len(desc) > 74:
                desc = desc[:71] + "…"
            entries.append((name, f"{prefix} · {desc}"))
        seen: set[str] = set()
        deduped = []
        for name, label in entries:
            if name in seen:
                continue
            seen.add(name)
            deduped.append((name, label))
        self._device_entries = deduped
        self._loading = True
        self.device_row.set_model(Gtk.StringList(strings=[label for _, label in deduped]))
        self._sync_device(self._main.device_requested or self._main.device)
        self._loading = False

    def _on_devices_error(self, exc: Exception) -> None:
        self.device_row.set_subtitle(str(exc))

    # --------------------------------------------------------------- signals
    def _on_device_selected(self, row, _pspec) -> None:
        if self._loading:
            return
        idx = row.get_selected()
        if idx == Gtk.INVALID_LIST_POSITION or idx >= len(self._device_entries):
            return
        name, _label = self._device_entries[idx]
        row.set_subtitle("切换中…")
        self._backend.call_async(
            self._backend.set_device, name,
            on_error=self._on_device_error,
        )

    def _on_device_error(self, exc: Exception) -> None:
        self._show_error("切换音源失败", str(exc))
        self._sync_device(self._main.device_requested or self._main.device)

    def _on_target_selected(self, row, _pspec) -> None:
        if self._loading:
            return
        idx = row.get_selected()
        if idx == Gtk.INVALID_LIST_POSITION or idx >= len(TARGETS):
            return
        target, _label = TARGETS[idx]
        self._backend.call_async(
            self._backend.set_target, target,
            on_error=self._on_target_error,
        )

    def _on_target_error(self, exc: Exception) -> None:
        self._show_error("切换语言失败", str(exc))
        self._sync_target(self._main.target)

    def _on_show_source(self, row, _pspec) -> None:
        if self._loading:
            return
        self._cfg.update(show_source=row.get_active())
        self._main.apply_appearance()

    def _on_font(self, scale) -> None:
        if self._loading:
            return
        self._cfg.update(font_size=round(scale.get_value()))
        self._main.apply_appearance()

    def _on_opacity(self, scale) -> None:
        if self._loading:
            return
        self._cfg.update(opacity=round(scale.get_value(), 2))
        self._main.apply_appearance()

    # ------------------------------------------------------------- syncing
    def sync_target(self, target: str) -> None:
        self._sync_target(target)

    def _sync_target(self, target: str) -> None:
        self._loading = True
        for idx, (code, _label) in enumerate(TARGETS):
            if code == target:
                self.target_row.set_selected(idx)
                break
        self._loading = False

    def sync_device(self, requested: str, actual: str) -> None:
        self._loading = True
        self._sync_device(requested or actual)
        self._loading = False

    def _sync_device(self, requested: str) -> None:
        for idx, (name, _label) in enumerate(self._device_entries):
            if name == requested:
                self.device_row.set_selected(idx)
                break
        self.device_row.set_subtitle(self._main.device)

    def _show_error(self, heading: str, body: str) -> None:
        dialog = Adw.AlertDialog(heading=heading, body=body)
        dialog.add_response("close", "关闭")
        dialog.present(self)
