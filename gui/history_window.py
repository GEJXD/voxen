from __future__ import annotations

from datetime import datetime

import gi

gi.require_version("Gtk", "4.0")
gi.require_version("Adw", "1")
from gi.repository import Adw, Gio, GLib, Gtk, Pango

from app.transcript import render_export, timestamp


class HistoryWindow(Adw.Window):
    def __init__(self, main):
        super().__init__(transient_for=main, modal=False, destroy_with_parent=True)
        self.set_title("字幕历史")
        self.set_default_size(740, 610)
        self._main = main
        self._entries = ()
        self._filtered = []
        self._rendered = []
        self._offsets = []
        self._toasts = Adw.ToastOverlay()
        toolbar = Adw.ToolbarView()
        header = Adw.HeaderBar()
        self._title = Adw.WindowTitle(title="字幕历史")
        header.set_title_widget(self._title)
        self._clear = Gtk.Button(icon_name="user-trash-symbolic", tooltip_text="清空本次会话的字幕")
        self._clear.connect("clicked", self._confirm_clear)
        header.pack_start(self._clear)
        self._copy_button = Gtk.Button(icon_name="edit-copy-symbolic", tooltip_text="复制筛选结果（仅定稿）")
        self._copy_button.connect("clicked", self._copy)
        header.pack_end(self._copy_button)
        toolbar.add_top_bar(header)

        tools = Gtk.Box(spacing=8)
        tools.add_css_class("history-tools")
        self._search = Gtk.SearchEntry(placeholder_text="搜索原文或译文", hexpand=True)
        self._search.set_key_capture_widget(self)
        self._search.connect("changed", self._filter)
        tools.append(self._search)
        self._mode = Gtk.DropDown.new_from_strings(["双语", "仅原文", "仅译文"])
        self._mode.connect("notify::selected", self._filter)
        tools.append(self._mode)
        self._format = Gtk.DropDown.new_from_strings(["TXT", "SRT", "VTT"])
        self._format.set_tooltip_text("导出格式")
        tools.append(self._format)
        self._save_button = Gtk.Button(label="导出", tooltip_text="保存筛选结果（仅定稿）")
        self._save_button.add_css_class("suggested-action")
        self._save_button.connect("clicked", self._save)
        tools.append(self._save_button)
        toolbar.add_top_bar(tools)

        self._text = Gtk.TextView(editable=False, cursor_visible=False, wrap_mode=Gtk.WrapMode.WORD_CHAR,
                                  left_margin=22, right_margin=22, top_margin=14, bottom_margin=14)
        self._text.add_css_class("history-text")
        self._buffer = self._text.get_buffer()
        self._buffer.create_tag("meta", foreground="#73dcca", scale=0.82, pixels_below_lines=5)
        self._buffer.create_tag("source", foreground="#b9c7d2", pixels_below_lines=4)
        self._buffer.create_tag("translation", weight=Pango.Weight.SEMIBOLD)
        self._buffer.create_tag("pending", foreground="#e1b875", scale=0.92)
        self._scrolled = Gtk.ScrolledWindow(child=self._text, vexpand=True)
        self._scrolled.set_policy(Gtk.PolicyType.NEVER, Gtk.PolicyType.AUTOMATIC)
        self._empty = Adw.StatusPage(icon_name="document-open-recent-symbolic")
        overlay = Gtk.Overlay(child=self._scrolled)
        overlay.add_overlay(self._empty)
        toolbar.set_content(overlay)
        self._toasts.set_child(toolbar)
        self.set_content(self._toasts)

    @property
    def _display_mode(self) -> str:
        return ("both", "source", "translation")[self._mode.get_selected()]

    def set_connected(self, connected: bool) -> None:
        self._clear.set_sensitive(connected and bool(self._entries))

    def refresh(self, entries) -> None:
        self._entries = entries
        self.set_connected(self._main.connected)
        self._filter()

    def _filter(self, *_args) -> None:
        query = self._search.get_text().strip().casefold()
        mode = self._display_mode
        self._filtered = []
        rendered = []
        total = 0
        for row in self._entries:
            if not row["final"]:
                continue
            total += 1
            src = row["src"] if mode != "translation" else ""
            tgt = row["tgt"] if mode != "source" and row["mt_final"] else ""
            if query and query not in src.casefold() and query not in tgt.casefold():
                continue
            if mode == "translation" and not tgt:
                continue
            self._filtered.append(row)
            notice = ""
            if not tgt and mode == "both":
                notice = "翻译失败" if row["failed"] else "正在翻译…"
            rendered.append((row["start_ms"], row["lang_label"], row["target_label"], src, tgt, notice))
        self._title.set_subtitle(f"{len(rendered)} / {total} 条已定稿")
        self._copy_button.set_sensitive(bool(rendered))
        self._save_button.set_sensitive(bool(rendered))
        self._empty.set_visible(not rendered)
        self._text.set_visible(bool(rendered))
        if not rendered:
            self._empty.set_title("没有匹配的字幕" if total else "还没有定稿字幕")
            self._empty.set_description("请更改搜索词或显示语言" if total else "语音识别完成后，字幕会自动保存在这里。")
        if self._rendered == rendered:
            return
        # Keep unchanged text (and any selection) intact as new lines arrive.
        keep = 0
        for old, new in zip(self._rendered, rendered):
            if old != new:
                break
            keep += 1
        adj = self._scrolled.get_vadjustment()
        follow = not query and adj.get_upper() - adj.get_page_size() - adj.get_value() < 12
        if keep < len(self._rendered):
            start = self._buffer.get_iter_at_offset(self._offsets[keep])
            self._buffer.delete(start, self._buffer.get_end_iter())
        del self._offsets[keep:]
        for start_ms, lang, target, src, tgt, notice in rendered[keep:]:
            self._offsets.append(self._buffer.get_char_count())
            self._append(f"{timestamp(start_ms)}   ·   {lang} → {target}\n", "meta")
            if src:
                self._append(src + "\n", "source")
            if tgt:
                self._append(tgt + "\n", "translation")
            elif notice:
                self._append(notice + "\n", "pending")
            self._buffer.insert(self._buffer.get_end_iter(), "\n")
        self._rendered = rendered
        if follow:
            self._text.scroll_to_iter(self._buffer.get_end_iter(), 0, True, 0, 1)

    def _append(self, text: str, tag: str) -> None:
        self._buffer.insert_with_tags_by_name(self._buffer.get_end_iter(), text, tag)

    def _toast(self, title: str) -> None:
        self._toasts.add_toast(Adw.Toast(title=title, use_markup=False))

    def _copy(self, _button) -> None:
        self.get_clipboard().set(render_export(self._filtered, "txt", self._display_mode))
        self._toast(f"已复制 {len(self._filtered)} 条字幕")

    def _save(self, _button) -> None:
        fmt = ("txt", "srt", "vtt")[self._format.get_selected()]
        content = render_export(self._filtered, fmt, self._display_mode).encode("utf-8")
        dialog = Gtk.FileDialog(title="导出字幕", initial_name=f"Voxen-{datetime.now():%Y%m%d-%H%M%S}.{fmt}")
        dialog.save(self, None, self._save_selected, content)

    def _save_selected(self, dialog, result, content: bytes) -> None:
        try:
            file = dialog.save_finish(result)
        except GLib.Error as exc:
            if not exc.matches(Gtk.dialog_error_quark(), Gtk.DialogError.DISMISSED):
                self._toast(f"无法选择文件：{exc.message}")
            return
        file.replace_contents_bytes_async(GLib.Bytes.new(content), None, False, Gio.FileCreateFlags.NONE,
                                          None, self._saved)

    def _saved(self, file, result) -> None:
        try:
            file.replace_contents_finish(result)
        except GLib.Error as exc:
            self._toast(f"保存失败：{exc.message}")
        else:
            self._toast(f"已保存 {file.get_basename()}")

    def _confirm_clear(self, _button) -> None:
        dialog = Adw.AlertDialog(heading="清空本次会话的全部字幕？",
                                 body="这会清空所有已连接设备上的字幕，包括未显示的记录。此操作无法撤销。")
        dialog.add_response("cancel", "取消")
        dialog.add_response("clear", "全部清空")
        dialog.set_response_appearance("clear", Adw.ResponseAppearance.DESTRUCTIVE)
        dialog.set_default_response("cancel")
        dialog.set_close_response("cancel")
        dialog.connect("response", self._clear_response)
        dialog.present(self)

    def _clear_response(self, _dialog, response: str) -> None:
        if response == "clear" and self._main.connected:
            backend = self._main.backend
            backend.call_async(backend.clear_history, on_error=lambda exc: self._toast(f"清空失败：{exc}"))
