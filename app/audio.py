from __future__ import annotations

import json
import logging
import os
import subprocess
import threading
from collections.abc import Iterator

import numpy as np

SAMPLE_RATE = 16000
log = logging.getLogger(__name__)


class CaptureError(RuntimeError):
    pass


def _pactl(*args: str) -> str:
    return subprocess.run(
        ["pactl", *args], check=True, capture_output=True, timeout=5,
        encoding="utf-8", errors="replace", env={**os.environ, "LC_ALL": "C"},
    ).stdout


def _pactl_default(kind: str) -> str:
    try:
        out = _pactl(f"get-default-{kind}").strip()
    except (OSError, subprocess.SubprocessError) as exc:
        raise CaptureError(f"无法通过 pactl 获取默认设备 ({kind})：{exc}") from exc
    if not out:
        raise CaptureError(f"pactl 未返回默认设备 ({kind})")
    return out


def sources() -> list[str]:
    try:
        out = _pactl("list", "short", "sources")
    except (OSError, subprocess.SubprocessError):
        return []
    names = []
    for line in out.splitlines():
        parts = line.split(maxsplit=2)
        if len(parts) >= 2 and parts[0].isdigit():
            names.append(parts[1])
    return names


def resolve_device(spec: str) -> str:
    """Resolve a friendly device spec to a PulseAudio/PipeWire source name."""
    spec = (spec or "").strip() or "default"
    if spec in ("default", "system", "speaker", "sink"):
        return _pactl_default("sink") + ".monitor"
    if spec in ("mic", "microphone", "input"):
        return _pactl_default("source")
    return spec


def list_sources() -> list[dict]:
    """Return source descriptions in Pulse order, independent of UI locale."""
    try:
        devices = json.loads(_pactl("--format=json", "list", "sources"))
    except (subprocess.CalledProcessError, json.JSONDecodeError):
        # Older pactl versions only support text. LC_ALL=C fixes the field names.
        try:
            out = _pactl("list", "sources")
        except (OSError, subprocess.SubprocessError):
            return []
        devices = []
        for line in out.splitlines():
            key, _, value = line.strip().partition(":")
            if key == "Name":
                devices.append({"name": value.strip()})
            elif key == "Description" and devices:
                devices[-1]["description"] = value.strip()
    except (OSError, subprocess.SubprocessError):
        return []
    return [
        {"name": name, "description": item.get("description") or name,
         "monitor": name.endswith(".monitor")}
        for item in devices if (name := item.get("name"))
    ]


def check_device(name: str) -> None:
    known = sources()
    if known and name not in known:
        monitors = [s for s in known if s.endswith(".monitor")]
        hint = ", ".join(monitors) if monitors else "无"
        raise CaptureError(f"找不到音源 {name!r}；可用的系统声音监听源：{hint}")


class AudioCapture:
    """Capture a PulseAudio/PipeWire source (speaker monitor or mic) as 16 kHz mono."""

    def __init__(self, device: str, frame_ms: int = 100):
        self.requested = device
        self.frame_ms = frame_ms
        self.device = ""
        self.frame_samples = SAMPLE_RATE * frame_ms // 1000
        if self.frame_samples <= 0:
            raise ValueError("frame_ms must be positive")
        self._proc: subprocess.Popen[bytes] | None = None
        self._lock = threading.Lock()

    def start(self) -> None:
        with self._lock:
            if self._proc is not None:
                raise CaptureError("音频采集已启动")
            device = resolve_device(self.requested)
            check_device(device)
            cmd = [
                "parec",
                f"--device={device}",
                f"--rate={SAMPLE_RATE}",
                "--channels=1",
                "--format=s16le",
                f"--latency-msec={min(100, self.frame_ms)}",
                "--client-name=live-subtitle",
            ]
            try:
                self._proc = subprocess.Popen(
                    cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, bufsize=0,
                )
            except OSError as exc:
                raise CaptureError(f"无法启动 parec：{exc}") from exc
            self.device = device
        log.info("capturing %s (%d Hz mono, %d ms frames)", device, SAMPLE_RATE, self.frame_ms)

    def frames(self) -> Iterator[np.ndarray]:
        proc = self._proc
        if proc is None or proc.stdout is None:
            raise CaptureError("尚未启动音频采集")
        # Bind this reader to one process, even when stop/start occurs between
        # frames. Never hold the lifecycle lock across a blocking pipe read.
        return self._read_frames(proc)

    def _read_frames(self, proc: subprocess.Popen[bytes]) -> Iterator[np.ndarray]:
        stdout = proc.stdout
        assert stdout is not None
        raw = memoryview(bytearray(self.frame_samples * 2))
        samples = np.frombuffer(raw, dtype="<i2")
        while proc is self._proc:
            filled = 0
            while filled < len(raw):
                try:
                    n = stdout.readinto(raw[filled:])
                except (OSError, ValueError) as exc:
                    if proc is not self._proc:
                        return
                    raise CaptureError(f"读取音频失败：{exc}") from exc
                if proc is not self._proc:
                    return
                if not n:
                    code = proc.poll()
                    if code is not None:
                        raise CaptureError(f"parec 意外退出（状态码 {code}）")
                    raise CaptureError("parec 音频流已断开")
                filled += n
            yield np.multiply(samples, 1 / 32768, dtype=np.float32)

    def stop(self) -> None:
        with self._lock:
            proc, self._proc = self._proc, None
        if proc is None:
            return
        try:
            if proc.poll() is None:
                proc.terminate()
            try:
                proc.wait(timeout=1)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=3)
        finally:
            if proc.stdout is not None:
                proc.stdout.close()
