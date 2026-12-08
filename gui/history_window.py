from __future__ import annotations

import gi

gi.require_version("Gtk", "4.0")
gi.require_version("Adw", "1")
from gi.repository import Adw, GLib, Gtk


class HistoryWindow(Adw.Window):
    def __init__(self, main):
        super().__init__(transient_for=main, modal=False)
        self.set_title("字幕历史")
        self.set_default_size(760, 680)

        toolbar = Adw.ToolbarView()
        header = Adw.HeaderBar()
        copy_button = Gtk.Button.new_from_icon_name("edit-copy-symbolic")
        copy_button.set_tooltip_text("复制全部历史")
        copy_button.connect("clicked", self._copy)
        header.pack_end(copy_button)
        toolbar.add_top_bar(header)

        self._text = Gtk.TextView()
        self._text.set_editable(False)
        self._text.set_cursor_visible(False)
        self._text.set_wrap_mode(Gtk.WrapMode.WORD_CHAR)
        self._text.set_left_margin(22)
        self._text.set_right_margin(22)
        self._text.set_top_margin(16)
        self._text.set_bottom_margin(16)
        self._text.add_css_class("history-text")

        scrolled = Gtk.ScrolledWindow()
        scrolled.set_policy(Gtk.PolicyType.NEVER, Gtk.PolicyType.AUTOMATIC)
        scrolled.set_vexpand(True)
        scrolled.set_child(self._text)
        toolbar.set_content(scrolled)
        self.set_content(toolbar)
        self._scrolled = scrolled
        self._plain = ""

    def _copy(self, _button=None):
        clipboard = self.get_clipboard()
        clipboard.set(self._plain)

    def refresh(self, entries) -> None:
        if not entries:
            text = "还没有已定稿的字幕。"
        else:
            chunks = []
            for entry in entries:
                stamp = entry.get("time", "")
                lang = entry.get("lang_label") or "—"
                target = entry.get("target_label") or "—"
                chunks.append(
                    f"[{stamp}]  {lang} → {target}\n"
                    f"{entry.get('src', '')}\n"
                    f"{entry.get('tgt', '') or '（尚未翻译）'}\n"
                )
            text = "\n".join(chunks)
        self._plain = text
        self._text.get_buffer().set_text(text)
        vadj = self._scrolled.get_vadjustment()
        GLib.idle_add(lambda: vadj.set_value(vadj.get_upper() - vadj.get_page_size()))
