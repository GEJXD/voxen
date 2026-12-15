from __future__ import annotations

from collections.abc import Iterable

from .prompts import display_name

MAX_ROWS = 500


class Transcript:
    """Owned by the event loop. Snapshots and subscription happen in the same turn."""

    def __init__(self):
        self.rows: dict[int, dict] = {}

    def apply(self, event: dict) -> bool:
        kind = event["type"]
        if kind == "clear":
            self.rows.clear()
        elif kind == "reset":
            self.rows = {key: row for key, row in self.rows.items() if row["final"]}
        elif kind == "drop":
            self.rows.pop(event["id"], None)
        elif kind == "start":
            key = event["id"]
            if len(self.rows) >= MAX_ROWS:
                del self.rows[next(iter(self.rows))]
            self.rows[key] = {
                "id": key, "src": "", "tgt": "", "lang": event["lang"],
                "lang_label": event["lang_label"], "target": event["target"],
                "target_label": event["target_label"], "start_ms": event["start_ms"],
                "end_ms": None, "final": False, "mt_final": False, "failed": False,
            }
        elif kind in ("asr", "final", "mt"):
            row = self.rows.get(event["id"])
            if row is None:
                return False
            if kind == "mt":
                if event["target"] != row["target"] or row["mt_final"] or row["failed"]:
                    return False
                row["tgt"] = event["text"]
                row["failed"] = event.get("failed", False)
                row["mt_final"] = event["final"] and not row["failed"]
            else:
                if row["final"]:
                    return False
                if row["target"] != event["target"]:
                    row.update(tgt="", mt_final=False, failed=False)
                row.update(src=event["text"], lang=event["lang"], lang_label=event["lang_label"],
                           target=event["target"], target_label=event["target_label"])
                if kind == "final":
                    row.update(final=True, end_ms=event["end_ms"])
        return True

    def snapshot(self) -> list[dict]:
        return [row.copy() for row in self.rows.values()]


def timestamp(ms: int, sep: str = ".") -> str:
    seconds, fraction = divmod(ms, 1000)
    hours, seconds = divmod(seconds, 3600)
    minutes, seconds = divmod(seconds, 60)
    return f"{hours:02}:{minutes:02}:{seconds:02}{sep}{fraction:03}"


def render_export(rows: Iterable[dict], fmt: str, mode: str = "both") -> str:
    """Export finalized results only. Never label a partial translation as final."""
    if fmt not in ("txt", "srt", "vtt") or mode not in ("source", "translation", "both"):
        raise ValueError("unsupported transcript format or display mode")
    cues = []
    sep = "," if fmt == "srt" else "."
    for row in rows:
        if not row["final"]:
            continue
        lines = []
        if mode != "translation" and row["src"]:
            lines.append(row["src"])
        if mode != "source" and row["mt_final"] and row["tgt"]:
            lines.append(row["tgt"])
        if not lines:
            continue
        text = "\n".join(line.strip() for part in lines for line in part.splitlines() if line.strip())
        start = timestamp(row["start_ms"], sep)
        if fmt == "txt":
            header = f"[{start}] {display_name(row['lang'])} → {display_name(row['target'])}"
        else:
            end = timestamp(row["end_ms"], sep)
            header = f"{start} --> {end}"
            if fmt == "srt":
                header = f"{len(cues) + 1}\n{header}"
            else:
                text = text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
        cues.append(f"{header}\n{text}")
    return ("WEBVTT\n\n" if fmt == "vtt" else "") + "\n\n".join(cues) + ("\n" if cues else "")
