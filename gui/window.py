from __future__ import annotations

import time
import gi

gi.require_version("Gtk", "4.0")
gi.require_version("Adw", "1")
gi.require_version("Gdk", "4.0")
from gi.repository import Adw, Gdk, GLib, Gtk, Pango

from app.prompts import display_name

from .history_window import HistoryWindow
from .settings_window import SettingsWindow

MAX_ROWS = 4
MAX_HISTORY = 500
DOT_CLASSES = ("dot-live", "dot-talk", "dot-warn", "dot-error")


def target_label(code: str) -> str:
    if not code:
        return "自动"
    return display_name(code)


class CaptionRow(Gtk.Box):
    def __init__(self, utt_id: int, show_source: bool):
        super().__init__(orientation=Gtk.Orientation.VERTICAL, spacing=3)
        self.utt_id = utt_id
        self._touched = False
        self.lang_label = ""
        self.add_css_class("caption-row")
        self.add_css_class("current")

        self.meta = Gtk.Label(xalign=0.0)
        self.meta.add_css_class("row-meta")
        self.meta.set_ellipsize(Pango.EllipsizeMode.END)

        self.src = Gtk.Label(xalign=0.0)
        self.src.set_wrap(True)
        self.src.set_wrap_mode(Pango.WrapMode.WORD_CHAR)
        self.src.add_css_class("source")
        self.src.set_visible(show_source)

        self.tgt = Gtk.Label(xalign=0.0)
        self.tgt.set_wrap(True)
        self.tgt.set_wrap_mode(Pango.WrapMode.WORD_CHAR)
        self.tgt.add_css_class("translation")
        self.tgt.add_css_class("waiting")
        self.tgt.set_text("···")

        self.append(self.meta)
        self.append(self.src)
        self.append(self.tgt)

    def set_show_source(self, show: bool) -> None:
        self.src.set_visible(show)

    def set_meta(self, lang_label: str, target_code: str) -> None:
        if lang_label:
            self.lang_label = lang_label
        self.meta.set_text(f"{self.lang_label or '—'}   →   {target_label(target_code)}")

    def set_source(self, text: str) -> None:
        if text:
            self.src.set_text(text)

    def set_translation(self, text: str, final: bool = False) -> None:
        if text:
            self._touched = True
            self.tgt.remove_css_class("waiting")
            self.tgt.set_text(text)
        if final:
            self.mark_final()

    def mark_final(self) -> None:
        self.remove_css_class("current")
        self.add_css_class("final")
        self.tgt.remove_css_class("waiting")


class MainWindow(Adw.ApplicationWindow):
    def __init__(self, app, backend, cfg):
        super().__init__(application=app, title="Live Subtitle")
        self.app = app
        self.backend = backend
        self.cfg = cfg
        self.set_default_size(int(cfg.get("width")), int(cfg.get("height")))
        self.set_size_request(460, 150)
        self.set_decorated(False)
        self.add_css_class("caption-window")

        self._rows: dict[int, CaptionRow] = {}
        self._history: dict[int, dict] = {}
        self._session = ""
        self._last_lang_label = "—"
        self._target = "auto"
        self.device = ""
        self.device_requested = ""
        self.speaking = False
        self.connected = False
        self._settings_window: SettingsWindow | None = None
        self._history_window: HistoryWindow | None = None

        self._provider = Gtk.CssProvider()
        display = Gdk.Display.get_default()
        if display is not None:
            Gtk.StyleContext.add_provider_for_display(
                display, self._provider, Gtk.STYLE_PROVIDER_PRIORITY_USER
            )

        self._build_ui()
        self.apply_appearance()
        self._install_shortcuts()
        self.connect("close-request", self._on_close)

    # ------------------------------------------------------------------ UI
    def _build_ui(self) -> None:
        surface = Gtk.Box(orientation=Gtk.Orientation.VERTICAL)
        surface.add_css_class("caption-surface")
        self.set_content(surface)

        bar = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=7)
        bar.add_css_class("topbar")
        self._dot = Gtk.Label(label="●")
        self._dot.add_css_class("status-dot")
        self._status = Gtk.Label(label="连接中…")
        self._status.add_css_class("status-label")
        bar.append(self._dot)
        bar.append(self._status)

        self._meter = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=2)
        self._meter.set_valign(Gtk.Align.CENTER)
        self._meter.set_margin_start(4)
        self._meter_bars = []
        for _ in range(5):
            b = Gtk.Box()
            b.add_css_class("meter-bar")
            b.set_size_request(3, 3)
            b.set_valign(Gtk.Align.END)
            b.set_opacity(0.22)
            self._meter.append(b)
            self._meter_bars.append(b)
        bar.append(self._meter)

        spacer = Gtk.Box()
        spacer.set_hexpand(True)
        bar.append(spacer)

        self._direction = Gtk.Label(label="自动")
        self._direction.add_css_class("direction")
        bar.append(self._direction)

        mic = self._icon_button(
            "audio-input-microphone-symbolic",
            "切换系统声音 / 麦克风",
            self._toggle_mic,
        )
        bar.append(mic)
        history = self._icon_button(
            "document-open-recent-symbolic",
            "字幕历史 (Ctrl+H)",
            self.show_history,
        )
        bar.append(history)
        settings = self._icon_button(
            "emblem-system-symbolic",
            "首选项 (Ctrl+,)",
            self.open_settings,
        )
        bar.append(settings)
        close = self._icon_button("window-close-symbolic", "关闭", self.close)
        bar.append(close)

        handle = Gtk.WindowHandle()
        handle.set_child(bar)
        surface.append(handle)

        self._error = Gtk.Label(xalign=0.0)
        self._error.set_wrap(True)
        self._error.add_css_class("error-banner")
        self._error.set_visible(False)
        surface.append(self._error)

        self._scrolled = Gtk.ScrolledWindow()
        self._scrolled.set_policy(Gtk.PolicyType.NEVER, Gtk.PolicyType.AUTOMATIC)
        self._scrolled.set_vexpand(True)
        self._scrolled.set_hexpand(True)
        self._scrolled.add_css_class("caption-scroll")

        self._lines = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=0)
        self._lines.add_css_class("caption-box")
        self._lines.set_valign(Gtk.Align.END)
        self._lines.set_vexpand(True)
        self._scrolled.set_child(self._lines)

        overlay = Gtk.Overlay()
        overlay.set_child(self._scrolled)
        overlay.set_vexpand(True)
        self._empty = self._build_empty()
        overlay.add_overlay(self._empty)
        surface.append(overlay)

        self._footer = Gtk.Label(xalign=0.0)
        self._footer.add_css_class("footer")
        self._footer.set_ellipsize(Pango.EllipsizeMode.END)
        self._footer.set_text("等待音频服务…")
        surface.append(self._footer)

    def _icon_button(self, icon: str, tooltip: str, callback) -> Gtk.Button:
        button = Gtk.Button.new_from_icon_name(icon)
        button.add_css_class("icon-button")
        button.add_css_class("flat")
        button.set_tooltip_text(tooltip)
        button.connect("clicked", lambda *_: callback())
        return button

    def _build_empty(self) -> Gtk.Widget:
        box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=9)
        box.set_halign(Gtk.Align.CENTER)
        box.set_valign(Gtk.Align.CENTER)
        box.set_vexpand(True)
        box.set_can_target(False)
        icon = Gtk.Image.new_from_icon_name("audio-volume-high-symbolic")
        icon.set_pixel_size(44)
        icon.set_opacity(0.28)
        title = Gtk.Label(label="播放声音，字幕会出现在这里")
        title.add_css_class("empty-title")
        sub = Gtk.Label(label="CAPTURING SYSTEM AUDIO")
        sub.add_css_class("empty-sub")
        box.append(icon)
        box.append(title)
        box.append(sub)
        return box

    def _install_shortcuts(self) -> None:
        controller = Gtk.ShortcutController()
        for trigger, action in (
            ("<Control>comma", "app.settings"),
            ("<Control>h", "app.history"),
            ("F11", "app.fullscreen"),
            ("Escape", "app.unfullscreen"),
        ):
            shortcut = Gtk.Shortcut(
                trigger=Gtk.ShortcutTrigger.parse_string(trigger),
                action=Gtk.NamedAction.new(action),
            )
            controller.add_shortcut(shortcut)
        self.add_controller(controller)

    # ------------------------------------------------------------- appearance
    def apply_appearance(self) -> None:
        show_source = bool(self.cfg.get("show_source"))
        for row in self._rows.values():
            row.set_show_source(show_source)
        opacity = float(self.cfg.get("opacity"))
        font = int(self.cfg.get("font_size"))
        source_font = max(12, round(font * 0.53))
        css = (
            f".caption-surface {{ background-color: rgba(5, 7, 12, {opacity:.2f}); }}\n"
            f".translation {{ font-size: {font}px; }}\n"
            f".source {{ font-size: {source_font}px; }}\n"
        )
        self._provider.load_from_data(css.encode())

    def _on_close(self, *_args):
        self.cfg.update(width=self.get_width(), height=self.get_height())

    @property
    def target(self) -> str:
        return self._target

    # ----------------------------------------------------------------- status
    def _set_status(self, text: str, mode: str = "") -> None:
        self._status.set_text(text)
        for cls in DOT_CLASSES:
            self._dot.remove_css_class(cls)
        if mode:
            self._dot.add_css_class(f"dot-{mode}")

    def set_connected(self, connected: bool) -> None:
        self.connected = connected
        if connected:
            self._error.set_visible(False)
            self._set_status("识别中" if self.speaking else "监听中", "talk" if self.speaking else "live")
        else:
            self._set_status("未连接 · 重试中", "warn")
            self._show_error("无法连接字幕服务，请确认后台已启动。")

    def _show_error(self, message: str) -> None:
        self._error.set_text(message)
        self._error.set_visible(True)

    def _update_direction(self) -> None:
        self._direction.set_text(f"{self._last_lang_label}  →  {target_label(self._target)}")

    def _update_footer(self) -> None:
        if not self.device:
            return
        req = self.device_requested
        if req in ("default", "system", "speaker", "sink"):
            text = f"默认系统声音  ·  {self.device}"
        elif req in ("mic", "microphone", "input"):
            text = f"默认麦克风  ·  {self.device}"
        else:
            text = self.device
        self._footer.set_text(text)

    # --------------------------------------------------------------- events
    def handle_event(self, event: dict) -> None:
        kind = event.get("type")
        if kind == "init":
            self._handle_init(event)
        elif kind == "status":
            if event.get("state") == "error":
                self._set_status("错误", "error")
                if event.get("error"):
                    self._show_error(event["error"])
            elif self.connected:
                if event.get("state") == "running":
                    self._error.set_visible(False)
                self._set_status("识别中" if self.speaking else "监听中", "talk" if self.speaking else "live")
        elif kind == "device":
            self.device = event.get("device", self.device)
            self.device_requested = event.get("requested", self.device_requested)
            self._update_footer()
            if event.get("pending"):
                self._set_status("切换音源…", "warn")
            elif self.connected:
                self._set_status("识别中" if self.speaking else "监听中", "talk" if self.speaking else "live")
            if self._settings_window is not None and self._settings_window.get_surface() is not None:
                self._settings_window.sync_device(self.device_requested, self.device)
        elif kind == "target":
            self._set_target(event.get("target", "auto"))
        elif kind == "speech":
            self.speaking = bool(event.get("active"))
            if self.connected:
                self._set_status("识别中" if self.speaking else "监听中", "talk" if self.speaking else "live")
        elif kind == "level":
            self._update_meter(float(event.get("value", 0.0)))
        elif kind == "start":
            self._ensure_row(event)
            self._set_target(event.get("target", self._target))
            self._last_lang_label = event.get("lang_label") or "—"
            row = self._rows.get(event.get("id"))
            if row is not None:
                row.set_meta(self._last_lang_label, self._target)
            self._update_direction()
        elif kind == "asr":
            row = self._ensure_row(event)
            if row is not None:
                self._last_lang_label = event.get("lang_label") or self._last_lang_label
                self._set_target(event.get("target", self._target))
                row.set_meta(self._last_lang_label, self._target)
                row.set_source(event.get("text", ""))
                if event.get("final"):
                    row.mark_final()
                self._update_direction()
                self._scroll_bottom()
        elif kind == "mt":
            row = self._rows.get(event.get("id"))
            if row is None:
                return
            self._set_target(event.get("target", self._target))
            row.set_meta(row.lang_label, self._target)
            row.set_translation(event.get("text", ""), bool(event.get("final")))
            self._update_history_translation(event)
            self._scroll_bottom()
        elif kind == "final":
            row = self._ensure_row(event)
            if row is not None:
                if event.get("lang_label"):
                    self._last_lang_label = event["lang_label"]
                self._set_target(event.get("target", self._target))
                row.set_source(event.get("text", ""))
                row.set_meta(self._last_lang_label, self._target)
                row.mark_final()
                self._update_direction()
            self._update_history_final(event)
            self._scroll_bottom()
        elif kind == "drop":
            self._remove_row(event.get("id"))
        elif kind == "reset":
            self._clear_rows()
        elif kind == "error":
            self._set_status("错误", "error")
            self._show_error(event.get("message", "未知错误"))

    def _handle_init(self, event: dict) -> None:
        new_session = event.get("session", "")
        if new_session and self._session and new_session != self._session:
            self._clear_rows()
            self._history.clear()
            self._refresh_history()
        if new_session:
            self._session = new_session
        self.device = event.get("device", self.device)
        self.device_requested = event.get("device_requested", self.device_requested or self.device)
        self._update_footer()
        self._set_target(event.get("target", "auto"))
        self.set_connected(True)

    def _set_target(self, target: str) -> None:
        if not target:
            target = "auto"
        changed = target != self._target
        self._target = target
        if changed:
            self._update_direction()
            if self._settings_window is not None and self._settings_window.get_surface() is not None:
                self._settings_window.sync_target(target)

    # ------------------------------------------------------------------ rows
    def _ensure_row(self, event: dict):
        utt_id = event.get("id")
        if utt_id is None:
            return None
        row = self._rows.get(utt_id)
        if row is not None:
            return row
        row = CaptionRow(utt_id, bool(self.cfg.get("show_source")))
        self._rows[utt_id] = row
        self._lines.append(row)
        while len(self._rows) > MAX_ROWS:
            oldest = next(iter(self._rows))
            old_row = self._rows.pop(oldest)
            self._lines.remove(old_row)
        self._empty.set_visible(False)
        self._scroll_bottom()
        return row

    def _remove_row(self, utt_id) -> None:
        row = self._rows.pop(utt_id, None)
        if row is not None:
            self._lines.remove(row)
        if not self._rows:
            self._empty.set_visible(True)

    def _clear_rows(self) -> None:
        for row in self._rows.values():
            self._lines.remove(row)
        self._rows.clear()
        self._empty.set_visible(True)

    def _scroll_bottom(self) -> None:
        GLib.idle_add(self._do_scroll_bottom)

    def _do_scroll_bottom(self) -> bool:
        adj = self._scrolled.get_vadjustment()
        adj.set_value(max(0.0, adj.get_upper() - adj.get_page_size()))
        return False

    def _update_meter(self, level: float) -> None:
        if level <= 0:
            n = 0
        else:
            n = min(5, max(0, round((level * 40 + 1) ** 0.5)))
        for i, bar in enumerate(self._meter_bars):
            height = 4 + i * 2 if i < n else 3
            bar.set_size_request(3, height)
            bar.set_opacity(1.0 if i < n else 0.22)

    # --------------------------------------------------------------- history
    def _history_entry(self, utt_id) -> dict:
        entry = self._history.get(utt_id)
        if entry is None:
            entry = {
                "id": utt_id,
                "time": time.strftime("%H:%M:%S"),
                "src": "",
                "tgt": "",
                "lang_label": self._last_lang_label,
                "target_label": target_label(self._target),
            }
            self._history[utt_id] = entry
            while len(self._history) > MAX_HISTORY:
                self._history.pop(next(iter(self._history)))
        return entry

    def _update_history_final(self, event: dict) -> None:
        entry = self._history_entry(event.get("id"))
        entry["src"] = event.get("text", "")
        entry["lang_label"] = event.get("lang_label") or self._last_lang_label
        entry["target_label"] = target_label(event.get("target", self._target))
        self._refresh_history()

    def _update_history_translation(self, event: dict) -> None:
        if not event.get("final"):
            return
        entry = self._history_entry(event.get("id"))
        entry["tgt"] = event.get("text", "")
        entry["target_label"] = event.get("target_label") or target_label(self._target)
        self._refresh_history()

    def _refresh_history(self) -> None:
        if self._history_window is not None:
            self._history_window.refresh(list(self._history.values()))

    # ------------------------------------------------------------- openers
    def open_settings(self) -> None:
        win = self._settings_window
        if win is not None and win.get_surface() is None:
            self._settings_window = None
            win = None
        if win is None:
            win = SettingsWindow(self, self.backend, self.cfg)
            self._settings_window = win
            win.connect("close-request", self._on_settings_close)
            win.connect("destroy", self._on_settings_destroy)
        win.present()

    def _on_settings_close(self, win) -> bool:
        if self._settings_window is win:
            self._settings_window = None
        return False

    def _on_settings_destroy(self, win) -> None:
        if self._settings_window is win:
            self._settings_window = None

    def show_history(self) -> None:
        win = self._history_window
        if win is not None and win.get_surface() is None:
            self._history_window = None
            win = None
        if win is None:
            win = HistoryWindow(self)
            self._history_window = win
            win.connect("close-request", self._on_history_close)
            win.connect("destroy", self._on_history_destroy)
        win.refresh(list(self._history.values()))
        win.present()

    def _on_history_close(self, win) -> bool:
        if self._history_window is win:
            self._history_window = None
        return False

    def _on_history_destroy(self, win) -> None:
        if self._history_window is win:
            self._history_window = None

    def _toggle_mic(self) -> None:
        actual = self.device or ""
        if actual.endswith(".monitor"):
            target = "mic"
        else:
            target = "default"
        self.backend.call_async(
            self.backend.set_device, target,
            on_error=lambda exc: self._show_error(str(exc)),
        )
