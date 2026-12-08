from __future__ import annotations

import logging
import re
import subprocess
from collections.abc import Iterator

import numpy as np

SAMPLE_RATE = 16000
log = logging.getLogger(__name__)


class CaptureError(RuntimeError):
    pass


def _pactl_default(kind: str) -> str:
    try:
        out = subprocess.run(
            ["pactl", f"get-default-{kind}"],
            check=True, capture_output=True, text=True, timeout=5,
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError) as exc:
        raise CaptureError(f"cannot query default {kind} via pactl: {exc}") from exc
    if not out:
        raise CaptureError(f"pactl returned an empty default {kind}")
    return out


def sources() -> list[str]:
    try:
        out = subprocess.run(
            ["pactl", "list", "short", "sources"],
            check=True, capture_output=True, text=True, timeout=5,
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return []
    names = []
    for line in out.splitlines():
        parts = line.split("\t")
        if len(parts) >= 2:
            names.append(parts[1])
    return names


def resolve_device(spec: str) -> str:
    """Resolve a friendly device spec to a PulseAudio/PipeWire source name."""
    spec = (spec or "default").strip()
    if spec in ("default", "system", "speaker", "sink"):
        return _pactl_default("sink") + ".monitor"
    if spec in ("mic", "microphone", "input"):
        return _pactl_default("source")
    return spec


def list_sources() -> list[dict]:
    """Sources with human-readable descriptions, newest Pulse ordering."""
    try:
        out = subprocess.run(
            ["pactl", "list", "sources"],
            check=True, capture_output=True, text=True, timeout=5,
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return []
    result: list[dict] = []
    cur: dict | None = None
    for line in out.splitlines():
        if line.startswith("Source #"):
            if cur:
                result.append(cur)
            cur = {"name": "", "description": ""}
            continue
        if cur is None:
            continue
        m = re.match(r"\s*Name:\s*(.+?)\s*$", line)
        if m and not cur["name"]:
            cur["name"] = m.group(1)
            continue
        m = re.match(r"\s*Description:\s*(.+?)\s*$", line)
        if m and not cur["description"]:
            cur["description"] = m.group(1)
    if cur:
        result.append(cur)
    for item in result:
        item["monitor"] = item["name"].endswith(".monitor")
        if not item["description"]:
            item["description"] = item["name"]
    return result


def check_device(name: str) -> None:
    known = sources()
    if known and name not in known:
        monitors = [s for s in known if s.endswith(".monitor")]
        hint = ", ".join(monitors) if monitors else "(none)"
        raise CaptureError(
            f"audio source {name!r} not found; available monitors: {hint}"
        )


class AudioCapture:
    """Capture a PulseAudio/PipeWire source (speaker monitor or mic) as 16 kHz mono."""

    def __init__(self, device: str, frame_ms: int = 100):
        self.requested = device
        self.frame_ms = frame_ms
        self.device = ""
        self.frame_samples = int(SAMPLE_RATE * frame_ms / 1000)
        self._proc: subprocess.Popen[bytes] | None = None

    def start(self) -> None:
        self.device = resolve_device(self.requested)
        check_device(self.device)
        cmd = [
            "parec",
            f"--device={self.device}",
            f"--rate={SAMPLE_RATE}",
            "--channels=1",
            "--format=s16le",
            "--latency-msec=100",
            "--client-name=live-subtitle",
        ]
        try:
            self._proc = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                bufsize=0,
            )
        except OSError as exc:
            raise CaptureError(f"cannot start parec: {exc}") from exc
        log.info("capturing %s (%d Hz mono, %d ms frames)", self.device, SAMPLE_RATE, self.frame_ms)

    def frames(self) -> Iterator[np.ndarray]:
        if self._proc is None or self._proc.stdout is None:
            raise CaptureError("capture is not started")
        byte_count = self.frame_samples * 2
        buf = bytearray()
        proc = self._proc
        stdout = proc.stdout
        while True:
            while len(buf) < byte_count:
                block = stdout.read(byte_count - len(buf))
                if not block:
                    if proc.poll() is not None:
                        raise CaptureError("parec exited unexpectedly")
                    raise CaptureError("parec closed its output stream")
                buf.extend(block)
            pcm = np.frombuffer(buf, dtype="<i2", count=self.frame_samples).astype(np.float32)
            del buf[:byte_count]
            pcm /= 32768.0
            yield pcm

    def stop(self) -> None:
        proc, self._proc = self._proc, None
        if proc is None:
            return
        proc.terminate()
        try:
            proc.wait(timeout=3)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=3)
