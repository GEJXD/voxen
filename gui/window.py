from __future__ import annotations

from itertools import islice

import gi

gi.require_version("Gtk", "4.0")
gi.require_version("Adw", "1")
gi.require_version("Gdk", "4.0")
from gi.repository import Adw, GLib, Gtk, Pango

from app.prompts import target_name_zh
from app.transcript import MAX_ROWS as MAX_HISTORY
from app.transcript import Transcript

from .history_window import HistoryWindow
from .settings_window import SettingsWindow

MAX_ROWS = 4


def _caption_label(style: str) -> Gtk.Label:
    label = Gtk.Label(xalign=0, wrap=True, wrap_mode=Pango.WrapMode.WORD_CHAR, selectable=True)
    label.add_css_class(style)
    return label


class CaptionRow(Gtk.Box):
    def __init__(self):
        super().__init__(orientation=Gtk.Orientation.VERTICAL, spacing=3)
        self.add_css_class("caption-row")
        self.meta = Gtk.Label(xalign=0, ellipsize=Pango.EllipsizeMode.END)
        self.meta.add_css_class("row-meta")
        self.src = _caption_label("source")
        self.tgt = _caption_label("translation")
        self.append(self.meta)
        self.append(self.src)
        self.append(self.tgt)

    def update(self, entry: dict, show_source: bool) -> None:
        src, tgt = entry.get("src", ""), entry.get("tgt", "")
        lang = entry.get("lang_label") or "识别中"
        target = entry.get("target_label") or target_name_zh(entry.get("target", ""))
        self.meta.set_text(f"{lang}  →  {target}" if target else lang)
        if self.src.get_text() != src:
            self.src.set_text(src)
        failed = entry.get("failed")
        self.src.set_visible(bool(src and (show_source or failed)))
        if failed:
            text = "翻译失败 · 已保留原文"
        elif tgt:
            text = tgt
        else:
            text = "正在翻译…" if src else "正在识别…"
        if self.tgt.get_text() != text:
            self.tgt.set_text(text)
        self.tgt.set_selectable(bool(tgt))
        self.tgt.set_css_classes(["translation", "failed" if failed else "ready" if tgt else "waiting"])


class MainWindow(Adw.ApplicationWindow):
    def __init__(self, app, backend, cfg):
        super().__init__(application=app, title="Voxen · 实时字幕")
        self.backend = backend
        self.cfg = cfg
        self.set_default_size(int(cfg.get("width")), int(cfg.get("height")))
        self.set_size_request(460, 172)
        self.set_decorated(False)
        self.add_css_class("caption-window")

        self._rows: dict[int, CaptionRow] = {}
        self._transcript = Transcript()
        self._session = ""
        self._target = "auto"
        self.device = ""
        self.device_requested = ""
        self.speaking = False
        self.connected = False
        self._state = "connecting"
        self._problem = ""
        self._switching = False
        self._pausing = False
        self._settings_window: SettingsWindow | None = None
        self._history_window: HistoryWindow | None = None
        self._provider = Gtk.CssProvider()
        Gtk.StyleContext.add_provider_for_display(
            self.get_display(), self._provider, Gtk.STYLE_PROVIDER_PRIORITY_APPLICATION + 1
        )
        self._build_ui()
        self.apply_appearance()
        self._update_status()
        self.connect("close-request", self._on_close)

    def _build_ui(self) -> None:
        surface = Gtk.Box(orientation=Gtk.Orientation.VERTICAL)
        surface.add_css_class("caption-surface")
        self.set_content(surface)
        self._toasts = Adw.ToastOverlay()
        surface.append(self._build_bar())
        self._error = Gtk.Label(xalign=0, ellipsize=Pango.EllipsizeMode.END, selectable=True)
        self._error.add_css_class("error-banner")
        surface.append(self._error)

        self._lines = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, valign=Gtk.Align.END, vexpand=True)
        self._lines.add_css_class("caption-box")
        viewport = Gtk.Viewport(scroll_to_focus=False, child=self._lines)
        scrolled = Gtk.ScrolledWindow(child=viewport, vexpand=True, hexpand=True)
        scrolled.set_policy(Gtk.PolicyType.NEVER, Gtk.PolicyType.AUTOMATIC)
        scrolled.get_vadjustment().connect("changed", self._queue_scroll)
        self._empty = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=5,
                              halign=Gtk.Align.CENTER, valign=Gtk.Align.CENTER)
        self._empty_icon = Gtk.Image(pixel_size=27)
        self._empty_icon.add_css_class("empty-icon")
        self._empty_title = Gtk.Label()
        self._empty_title.add_css_class("empty-title")
        self._empty_sub = Gtk.Label(ellipsize=Pango.EllipsizeMode.END)
        self._empty_sub.add_css_class("empty-sub")
        self._empty.append(self._empty_icon)
        self._empty.append(self._empty_title)
        self._empty.append(self._empty_sub)
        overlay = Gtk.Overlay(child=scrolled)
        overlay.add_overlay(self._empty)
        self._toasts.set_child(overlay)
        surface.append(self._toasts)

        footer = Gtk.Box(spacing=6)
        footer.add_css_class("caption-footer")
        self._source_icon = Gtk.Image(pixel_size=13)
        self._footer = Gtk.Label(xalign=0, hexpand=True, ellipsize=Pango.EllipsizeMode.END)
        self._count = Gtk.Label()
        self._timings = Gtk.Label(ellipsize=Pango.EllipsizeMode.END)
        self._timings.set_tooltip_text("当前识别间隔和最近一次翻译首次提前推送耗时，不含采集和排队")
        footer.append(self._source_icon)
        footer.append(self._footer)
        footer.append(self._timings)
        footer.append(self._count)
        surface.append(footer)

    def _build_bar(self) -> Gtk.WindowHandle:
        bar = Gtk.Box(spacing=5)
        bar.add_css_class("topbar")
        meter = Gtk.Box(spacing=2, valign=Gtk.Align.CENTER)
        self._meter_bars = []
        for height in (8, 15, 21, 13, 7):
            segment = Gtk.Box(valign=Gtk.Align.CENTER)
            segment.add_css_class("meter-bar")
            segment.set_size_request(3, height)
            meter.append(segment)
            self._meter_bars.append(segment)
        bar.append(meter)
        brand = Gtk.Label(label="Voxen")
        brand.add_css_class("wordmark")
        bar.append(brand)
        self._status = Gtk.Label()
        bar.append(self._status)
        self._direction = Gtk.Label(hexpand=True, xalign=1, ellipsize=Pango.EllipsizeMode.END)
        self._direction.add_css_class("direction")
        bar.append(self._direction)
        self._pause = self._icon_button("media-playback-pause-symbolic", "暂停", self.toggle_pause)
        self._pause.add_css_class("pause-button")
        bar.append(self._pause)
        self._mic = self._icon_button("audio-input-microphone-symbolic", "切换音源", self._toggle_mic)
        bar.append(self._mic)
        bar.append(self._icon_button("document-open-recent-symbolic", "字幕历史与导出 (Ctrl+H)", self.show_history))
        bar.append(self._icon_button("emblem-system-symbolic", "首选项 (Ctrl+,)", self.open_settings))
        bar.append(self._icon_button("window-close-symbolic", "关闭 (Ctrl+Q)", self.close))
        return Gtk.WindowHandle(child=bar)

    @staticmethod
    def _icon_button(icon: str, tooltip: str, callback) -> Gtk.Button:
        button = Gtk.Button(icon_name=icon, tooltip_text=tooltip)
        button.add_css_class("icon-button")
        button.add_css_class("flat")
        button.connect("clicked", lambda *_: callback())
        return button

    def apply_appearance(self) -> None:
        for key, row in self._rows.items():
            row.update(self._transcript.rows[key], self.cfg.get("show_source"))
        opacity = float(self.cfg.get("opacity"))
        font = int(self.cfg.get("font_size"))
        source_font = max(14, round(font * 0.63))
        css = (
            f".caption-surface {{ background-color: rgba(13, 20, 26, {opacity:.2f}); }}\n"
            f".translation.ready {{ font-size: {font}px; }}\n"
            f".caption-row .source {{ font-size: {source_font}px; }}\n"
        )
        self._provider.load_from_data(css.encode())

    def _on_close(self, *_args):
        if not self.is_fullscreen() and not self.is_maximized():
            self.cfg.update(width=self.get_width(), height=self.get_height())
        Gtk.StyleContext.remove_provider_for_display(self.get_display(), self._provider)

    @property
    def target(self) -> str:
        return self._target

    def set_connected(self, connected: bool) -> None:
        # The socket opening does not mean controls are ready. Wait for init.
        self.connected = False
        self._state = "connecting" if connected else "offline"
        self.speaking = self._switching = self._pausing = False
        self._problem = ""
        self._update_status()

    def _update_status(self) -> None:
        state = self._state
        file_input = self.device_requested == "file"
        microphone = self.device_requested in ("mic", "microphone", "input") or (
            self.device_requested not in ("default", "system", "speaker", "sink", "file")
            and self.device and not self.device.endswith(".monitor")
        )
        if state == "offline":
            status, mode = "重连中", "warn"
            icon, title, hint = "network-offline", "字幕服务连接中断", "请确认服务已启动，Voxen 会自动重连"
        elif not self.connected:
            status, mode = "连接中", "muted"
            icon, title, hint = "network-transmit-receive", "正在连接字幕服务", self.backend.base_url
        elif state == "error":
            status, mode = "出错了", "danger"
            icon, title = "dialog-warning", "暂时无法生成字幕"
            hint = "请检查音频文件和服务状态" if file_input else "请检查音源设置或服务状态"
        elif state == "draining":
            status, mode = "收尾中", "live"
            icon, title, hint = "audio-x-generic", "文件已读完", "正在等待最后的识别和翻译结果"
        elif state == "finished":
            status, mode = "处理完成", "live"
            icon, title, hint = "emblem-ok", "文件处理完成", "当前没有字幕记录"
        elif self._switching:
            status, mode = "切换中", "warn"
            icon, title, hint = "audio-card", "正在切换音源", "稍后将继续生成字幕"
        elif state == "paused":
            status, mode = "已暂停", "warn"
            icon, title, hint = "media-playback-pause", "文件已暂停" if file_input else "采集已暂停", "按 Ctrl+P 继续"
        else:
            status, mode = "识别中" if self.speaking else "处理中" if file_input else "监听中", "live"
            if file_input:
                icon, title, hint = "audio-x-generic", "正在处理音频文件", self.device
            elif microphone:
                icon, title, hint = "audio-input-microphone", "请对着麦克风说话", "识别到语音后，这里会显示实时字幕"
            else:
                icon, title, hint = "audio-volume-high", "等待系统声音", "播放含有人声的音频或视频，即可开始翻译"
        self._status.set_text(status)
        self._status.set_css_classes(["status-label", mode])
        self._empty_icon.set_from_icon_name(icon + "-symbolic")
        self._empty_title.set_text(title)
        self._empty_sub.set_text(hint)
        self._error.set_visible(bool(self._problem))
        self._error.set_text(self._problem)
        self._error.set_tooltip_text(self._problem or None)
        if state != "running":
            self._update_meter(0)
        paused = state == "paused"
        self._pause.set_icon_name("media-playback-start-symbolic" if paused else "media-playback-pause-symbolic")
        action = "继续" if paused else "暂停"
        self._pause.set_tooltip_text(action + ("处理文件" if file_input else "采集音频") + " (Ctrl+P)")
        self._pause.set_sensitive(self.connected and state in ("running", "paused") and not self._pausing and not self._switching)
        self._mic.set_sensitive(self.connected and not file_input and not self._switching)
        self._next_device = "default" if microphone else "mic"
        self._mic.set_icon_name("audio-volume-high-symbolic" if microphone else "audio-input-microphone-symbolic")
        self._mic.set_tooltip_text("文件模式下无法切换音源" if file_input else "切换至系统声音" if microphone else "切换至麦克风")
        self._source_icon.set_from_icon_name("audio-x-generic-symbolic" if file_input else
                                             "audio-input-microphone-symbolic" if microphone else "audio-volume-high-symbolic")
        source = "音频文件" if file_input else "麦克风" if microphone else "系统声音"
        self._footer.set_text(f"{source}   ·   {self.device}" if self.device else self.backend.base_url)
        self._footer.set_tooltip_text(self._footer.get_text())
        if self._settings_window:
            self._settings_window.set_connected(self.connected)
        if self._history_window:
            self._history_window.set_connected(self.connected)

    def _update_meter(self, level: float) -> None:
        n = min(5, round((level * 40 + 1) ** 0.5)) if level > 0 else 0
        for i, segment in enumerate(self._meter_bars):
            segment.set_opacity(1 if i < n else 0.48)

    def handle_event(self, event: dict) -> None:
        kind = event.get("type")
        if "asr_interval_sec" in event:
            timing = f"间隔 {event['asr_interval_sec']:g} s"
            if event.get("mt_first_ms") is not None:
                timing += f"  ·  首段 {event['mt_first_ms']} ms"
            if timing != self._timings.get_text():
                self._timings.set_text(timing)
        if kind == "init":
            session = event.get("session", "")
            if "rows" in event or session != self._session:
                self._transcript.rows = {row["id"]: row for row in event.get("rows", [])[-MAX_HISTORY:]}
                self._sync_rows()
                self._refresh_history()
            self._session = session
            self.connected = True
            self._switching = self._pausing = False
            self._set_target(event.get("target", "auto"))
            self._set_device(event.get("device_requested", ""), event.get("device", ""))
            self._handle_status(event)
        elif kind == "status":
            self._handle_status(event)
        elif kind == "device":
            self._switching = bool(event.get("pending"))
            self._set_device(event.get("requested", self.device_requested), event.get("device", self.device))
            self._update_status()
        elif kind == "target":
            self._set_target(event.get("target", "auto"))
        elif kind == "speech":
            self.speaking = bool(event.get("active"))
            self._update_status()
        elif kind == "level" and self._state == "running":
            self._update_meter(event.get("value", 0))
        elif kind in ("start", "asr", "final", "mt", "drop", "clear", "reset"):
            if not self._transcript.apply(event):
                return
            if kind in ("start", "drop", "clear", "reset"):
                if kind == "start" and self._state == "running" and self._problem:
                    self._problem = ""
                    self._update_status()
                self._sync_rows()
                self._refresh_history()
            else:
                key = event["id"]
                row = self._transcript.rows[key]
                if key in self._rows:
                    self._rows[key].update(row, self.cfg.get("show_source"))
                if row["final"] and (kind == "final" or event.get("final") or event.get("failed")):
                    self._refresh_history()
        elif kind == "error":
            self._problem = event.get("message", "")
            self._update_status()

    def _handle_status(self, event: dict) -> None:
        self._state = event.get("state", "running")
        self._problem = event.get("error") or ""
        self.speaking = bool(event.get("speaking"))
        if self._state == "error":
            self._switching = False
        self._update_status()

    def _set_device(self, requested: str, actual: str) -> None:
        self.device_requested = requested
        self.device = actual
        if self._settings_window:
            self._settings_window.sync_device(requested, actual)

    def _set_target(self, target: str) -> None:
        self._target = target or "auto"
        name = "自动" if self._target == "auto" else target_name_zh(self._target)
        self._direction.set_text(f"译入  ·  {name}")
        if self._settings_window:
            self._settings_window.sync_target(self._target)

    def _sync_rows(self) -> None:
        visible = list(islice(reversed(self._transcript.rows), MAX_ROWS))
        for key in list(self._rows):
            if key not in visible:
                self._lines.remove(self._rows.pop(key))
        previous = None
        for key in reversed(visible):
            row = self._rows.get(key)
            if row is None:
                row = self._rows[key] = CaptionRow()
                self._lines.insert_child_after(row, previous)
            elif row.get_prev_sibling() != previous:
                self._lines.reorder_child_after(row, previous)
            row.update(self._transcript.rows[key], self.cfg.get("show_source"))
            row.set_css_classes(["caption-row", "latest" if key == visible[0] else "earlier"])
            previous = row
        self._empty.set_visible(not visible)
        self._count.set_text(f"{len(self._transcript.rows)} 条字幕" if visible else "")

    @staticmethod
    def _queue_scroll(adjustment) -> None:
        # GtkViewport computes its child offset before emitting “changed”.
        # Move after allocation, when changing the value triggers a fresh layout.
        GLib.idle_add(adjustment.set_value, max(0, adjustment.get_upper() - adjustment.get_page_size()))

    def _refresh_history(self) -> None:
        if self._history_window:
            self._history_window.refresh(self._transcript.rows.values())

    def open_settings(self) -> None:
        if self._settings_window is None:
            self._settings_window = SettingsWindow(self, self.backend, self.cfg)
            self._settings_window.connect("close-request", lambda *_: setattr(self, "_settings_window", None))
        self._settings_window.present()

    def show_history(self) -> None:
        if self._history_window is None:
            self._history_window = HistoryWindow(self)
            self._history_window.connect("close-request", lambda *_: setattr(self, "_history_window", None))
            self._refresh_history()
        self._history_window.present()

    def toggle_pause(self) -> None:
        if not self._pause.get_sensitive():
            return
        self._pausing = True
        self._pause.set_sensitive(False)
        self.backend.call_async(self.backend.set_paused, self._state != "paused",
                                on_success=self._pause_done, on_error=self._command_failed)

    def _pause_done(self, _result) -> None:
        self._pausing = False
        self._update_status()

    def _command_failed(self, exc: Exception) -> None:
        self._pausing = self._switching = False
        self._update_status()
        self._toasts.add_toast(Adw.Toast(title=str(exc), use_markup=False))

    def _toggle_mic(self) -> None:
        if not self._mic.get_sensitive():
            return
        self._switching = True
        self._update_status()
        self.backend.call_async(self.backend.set_device, self._next_device, on_error=self._command_failed)
