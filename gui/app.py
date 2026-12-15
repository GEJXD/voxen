from __future__ import annotations

import argparse
import logging
import os
import sys
from pathlib import Path

import gi

gi.require_version("Gtk", "4.0")
gi.require_version("Adw", "1")
from gi.repository import Adw, Gdk, Gio, GLib, Gtk

from .client import Backend
from .config import GuiConfig
from .window import MainWindow

APP_ID = "io.github.hsin.LiveSubtitle"
log = logging.getLogger(__name__)


class LiveSubtitleApp(Adw.Application):
    def __init__(self, url: str):
        super().__init__(application_id=APP_ID, flags=Gio.ApplicationFlags.DEFAULT_FLAGS)
        self.url = url
        self.cfg = GuiConfig()
        self.window: MainWindow | None = None
        self.backend = Backend(url, self._on_event, self._on_connection)

    def do_startup(self) -> None:
        Adw.Application.do_startup(self)
        self.get_style_manager().set_color_scheme(Adw.ColorScheme.FORCE_DARK)
        logging.basicConfig(
            level=logging.INFO,
            format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
            datefmt="%H:%M:%S",
        )
        provider = Gtk.CssProvider()
        provider.load_from_path(str(Path(__file__).with_name("style.css")))
        display = Gdk.Display.get_default()
        if display is not None:
            Gtk.StyleContext.add_provider_for_display(
                display, provider, Gtk.STYLE_PROVIDER_PRIORITY_APPLICATION
            )
        self._add_actions()

    def _add_actions(self) -> None:
        for name, callback, accel in (
            ("settings", lambda *_: self.window and self.window.open_settings(), "<Control>comma"),
            ("history", lambda *_: self.window and self.window.show_history(), "<Control>h"),
            ("pause", lambda *_: self.window and self.window.toggle_pause(), "<Control>p"),
            ("fullscreen", lambda *_: self._toggle_fullscreen(), "F11"),
            ("unfullscreen", lambda *_: self.window and self.window.unfullscreen(), "Escape"),
            ("quit", lambda *_: self.quit(), "<Control>q"),
        ):
            action = Gio.SimpleAction.new(name, None)
            action.connect("activate", callback)
            self.add_action(action)
            self.set_accels_for_action(f"app.{name}", [accel])

    def do_activate(self) -> None:
        if self.window is None:
            self.window = MainWindow(self, self.backend, self.cfg)
            self.backend.start()
        self.window.present()
        log.info("GUI ready")

    def do_shutdown(self) -> None:
        self.cfg.save()
        self.backend.stop()
        Adw.Application.do_shutdown(self)

    def _toggle_fullscreen(self) -> None:
        if self.window is None:
            return
        if self.window.is_fullscreen():
            self.window.unfullscreen()
        else:
            self.window.fullscreen()

    def _on_event(self, event: dict) -> None:
        if self.window is not None:
            self.window.handle_event(event)

    def _on_connection(self, connected: bool) -> None:
        if self.window is not None:
            self.window.set_connected(connected)


def main() -> None:
    parser = argparse.ArgumentParser(description="Voxen 实时字幕", allow_abbrev=False)
    parser.add_argument("--url", default=os.environ.get("LIVE_SUBTITLE_URL") or "http://127.0.0.1:8765",
                        help="连接已有的字幕服务（HTTP / HTTPS 地址）")
    args, _unknown = parser.parse_known_args()
    GLib.set_application_name("Voxen")
    app = LiveSubtitleApp(args.url)
    app.run([sys.argv[0]])


if __name__ == "__main__":
    main()
