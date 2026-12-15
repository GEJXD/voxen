"""GTK integration test; run with .venv-gui/bin/python -m unittest gui.test_surface."""

import importlib.util
import os
import shutil
import subprocess
import sys
import tempfile
import unittest


class SubtitleSurfaceTest(unittest.TestCase):
    @unittest.skipUnless(shutil.which("gtk4-broadwayd") and importlib.util.find_spec("gi")
                         and importlib.util.find_spec("websockets"), "requires GUI environment and GTK Broadway")
    def test_live_subtitles(self):
        # Import GTK only in the child: it binds a display on first import.
        with tempfile.TemporaryDirectory() as root:
            env = dict(PATH=os.environ["PATH"], HOME=root, XDG_CONFIG_HOME=root, XDG_RUNTIME_DIR=root,
                       DBUS_SESSION_BUS_ADDRESS=f"unix:path={root}/no-bus", GSETTINGS_BACKEND="memory",
                       GDK_BACKEND="broadway", BROADWAY_DISPLAY=":1", GSK_RENDERER="cairo", GTK_A11Y="none")
            with subprocess.Popen(["gtk4-broadwayd", "-u", f"{root}/http", ":1"], env=env) as server:
                try:
                    subprocess.run([sys.executable, "-B", "-m", "gui.test_surface", "--render"],
                                   env=env, timeout=10, check=True)
                finally:
                    server.terminate()


def _render():
    from .app import LiveSubtitleApp, MainWindow
    from gi.repository import GLib, Gtk

    app = LiveSubtitleApp("http://isolated.invalid")
    app.register()
    window = app.window = MainWindow(app, app.backend, app.cfg)
    window.present()
    send = window.handle_event
    rows = [dict(id=i, lang="en", lang_label="英语", target="zh", target_label="中文",
                 start_ms=3000*i, end_ms=3000*i+2000, src=f"Line {i}", tgt="",
                 final=i != 5, mt_final=False, failed=False) for i in range(1, 6)]
    send(dict(type="init", session="test", target="auto", rows=rows, state="running",
              device_requested="file", device="example.wav"))
    send(dict(type="mt", id=5, target="zh", text="最新字幕", final=False))
    send(dict(type="level", value=0.1, asr_interval_sec=0.65, mt_first_ms=12))
    assert "0.65 s" in window._timings.get_text() and "12 ms" in window._timings.get_text()
    send(dict(type="level", value=0.1, asr_interval_sec=1, mt_first_ms=None))
    assert "首段" not in window._timings.get_text()
    # Broadway has no browser consuming frames. Allocate before and after
    # pending idle callbacks, then snapshot only this window's content.
    window.set_default_size(470, 216)
    for _ in range(2):
        loop = GLib.MainLoop()
        GLib.idle_add(loop.quit, priority=GLib.PRIORITY_LOW)
        loop.run()
        window.allocate(470, 216, -1, None)
    snapshot = Gtk.Snapshot.new()
    window.snapshot_child(window.get_first_child(), snapshot)
    window.get_renderer().render_texture(snapshot.to_node())
    latest = window._rows[5].tgt
    viewport = window._lines.get_parent()
    ok, bounds = latest.compute_bounds(viewport)
    assert ok and 0 <= bounds.get_y() and bounds.get_y() + bounds.get_height() <= viewport.get_height()
    assert latest.get_selectable() and not window._mic.get_sensitive()
    assert window.target == "auto"

    window.show_history()
    history = window._history_window
    history._search.set_text("line 1")
    assert "正在翻译" in history._buffer.props.text
    history._mode.set_selected(1)
    assert "正在翻译" not in history._buffer.props.text
    history._mode.set_selected(0)
    send(dict(type="mt", id=1, target="zh", text="迟到的翻译", final=True))
    assert "迟到的翻译" in history._buffer.props.text and "Line 2" not in history._buffer.props.text
    send(dict(type="asr", id=5, lang="unknown", lang_label="", target="", target_label="", text="..."))
    send(dict(type="mt", id=5, target="zh", text="过期的翻译", final=True))
    assert "过期的翻译" not in latest.get_text()
    send(dict(type="reset"))
    assert 5 not in window._rows and "迟到的翻译" in history._buffer.props.text
    send(dict(type="status", state="finished"))
    assert not window._pause.get_sensitive()
    send(dict(type="clear"))
    assert not history._buffer.props.text and window._empty.get_visible()
    window.close()


if __name__ == "__main__":
    if sys.argv[1:] == ["--render"] and os.environ.get("GDK_BACKEND") == "broadway":
        _render()
    else:
        unittest.main()
