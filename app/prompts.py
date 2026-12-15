from __future__ import annotations

# Language names as emitted by Qwen3-ASR -> BCP-47-ish code.
_ASR_NAMES = {
    "arabic": "ar",
    "cantonese": "yue",
    "chinese": "zh",
    "czech": "cs",
    "danish": "da",
    "dutch": "nl",
    "english": "en",
    "filipino": "fil",
    "finnish": "fi",
    "french": "fr",
    "german": "de",
    "greek": "el",
    "hebrew": "he",
    "hindi": "hi",
    "hungarian": "hu",
    "indonesian": "id",
    "italian": "it",
    "japanese": "ja",
    "korean": "ko",
    "macedonian": "mk",
    "malay": "ms",
    "persian": "fa",
    "polish": "pl",
    "portuguese": "pt",
    "romanian": "ro",
    "russian": "ru",
    "spanish": "es",
    "swedish": "sv",
    "thai": "th",
    "turkish": "tr",
    "vietnamese": "vi",
}

# Qwen3-ASR 0.0.6 accepts English names for forced decoding. Hebrew is
# recognized by the display parser but isn't a supported forced language.
ASR_SOURCES = {"auto": None, **{code: name.capitalize() for name, code in _ASR_NAMES.items() if code != "he"}}

_DIALECTS = {
    "anhui", "dongbei", "fujian", "gansu", "guizhou", "hebei", "henan", "hubei",
    "hunan", "jiangxi", "ningxia", "shandong", "shaanxi", "shanxi", "sichuan",
    "tianjin", "yunnan", "zhejiang", "wu", "minnan",
}

# Target language names used by Hy-MT3 prompts (Chinese prompt -> Chinese names).
_TARGET_NAMES_ZH = {
    "zh": "中文",
    "en": "英语",
    "ja": "日语",
    "ko": "韩语",
    "fr": "法语",
    "de": "德语",
    "es": "西班牙语",
    "ru": "俄语",
    "pt": "葡萄牙语",
    "it": "意大利语",
    "ar": "阿拉伯语",
    "th": "泰语",
    "vi": "越南语",
    "tr": "土耳其语",
    "id": "印尼语",
    "ms": "马来语",
    "hi": "印地语",
    "nl": "荷兰语",
    "sv": "瑞典语",
    "da": "丹麦语",
    "fi": "芬兰语",
    "pl": "波兰语",
}

TARGETS = ("auto", *_TARGET_NAMES_ZH)

_DISPLAY_NAMES = {
    "zh": "中文", "yue": "粤语", "en": "English", "ja": "日本語", "ko": "한국어",
    "fr": "Français", "de": "Deutsch", "es": "Español", "ru": "Русский",
    "pt": "Português", "it": "Italiano", "ar": "العربية", "th": "ไทย",
    "vi": "Tiếng Việt", "tr": "Türkçe", "id": "Bahasa", "ms": "Melayu",
    "hi": "हिन्दी", "nl": "Nederlands", "sv": "Svenska", "da": "Dansk",
    "fi": "Suomi", "pl": "Polski", "cs": "Čeština", "fil": "Filipino",
    "fa": "فارسی", "el": "Ελληνικά", "hu": "Magyar", "mk": "Македонски",
    "ro": "Română", "he": "עברית", "unknown": "…",
}


_CJK_RE = None


def refine_language(code: str, text: str) -> str:
    """Language ID from streaming ASR is noisy on short/noisy audio.

    Fall back to the script of the hypothesis when it is strongly one script.
    """
    global _CJK_RE
    if _CJK_RE is None:
        import re
        _CJK_RE = re.compile(r"[\u3400-\u9fff]")
    cjk = len(_CJK_RE.findall(text))
    latin = sum(1 for ch in text if ("a" <= ch <= "z") or ("A" <= ch <= "Z"))
    if code not in ("zh", "yue", "en", "unknown"):
        return code
    if cjk and latin:
        ratio = cjk / (cjk + latin)
        if ratio >= 0.55:
            return "zh" if code != "yue" else "yue"
        if ratio <= 0.08 and latin >= 10:
            return "en"
    elif cjk:
        return "zh" if code != "yue" else "yue"
    elif latin >= 5:
        return "en"
    return code


def asr_lang_code(name: str | None) -> str:
    if not name:
        return "unknown"
    key = name.strip().casefold()
    if key in _ASR_NAMES:
        return _ASR_NAMES[key]
    if key in _DIALECTS:
        return "zh"
    # Qwen sometimes returns codes ("en", "zh") or mixed text.
    if key in _DISPLAY_NAMES:
        return key
    return "unknown"


def display_name(code: str) -> str:
    return _DISPLAY_NAMES.get(code, code.upper())


def target_code(source_code: str, requested: str) -> str:
    if requested != "auto":
        return requested
    if source_code in ("zh", "yue"):
        return "en"
    if source_code == "unknown":
        return ""
    return "zh"


def target_name_zh(code: str) -> str:
    return _TARGET_NAMES_ZH.get(code, code)


STREAM_INSTRUCTION = (
    "这是实时语音字幕翻译：结合上下文与上一版译文，尽量沿用仍然正确的前缀；"
    "进行中可输出半句且不猜后文，本句结束时补全结尾。"
)


def render_streaming_prompt(
    *,
    target_language: str,
    current_source: str,
    is_final: bool,
    history: list[str] | tuple[str, ...] = (),
    previous_translation: str = "",
    glossary: tuple[tuple[str, str], ...] = (),
) -> str:
    target = target_name_zh(target_language)
    bg_parts = [STREAM_INSTRUCTION]
    if glossary:
        source = current_source.casefold()
        matches = [f"{term} → {translation}" for term, translation in glossary if term.casefold() in source]
        if matches:
            bg_parts.append("本句术语对照（优先采用）：\n" + "\n".join(matches))

    hist_lines = [str(s).strip() for s in history if str(s or "").strip()]
    if hist_lines:
        bg_parts.append("前文上下文：\n" + "\n".join(hist_lines))

    prev_tgt = (previous_translation or "").strip()
    if prev_tgt:
        bg_parts.append("上一版译文：\n" + prev_tgt)

    state_label = "本句结束" if is_final else "进行中"
    bg_parts.append(f"状态：{state_label}")

    return (
        "【背景信息】\n"
        + "\n\n".join(bg_parts)
        + f"\n\n请结合背景信息将以下文本翻译为{target}，注意只需要输出翻译后的结果，不要额外解释。\n\n"
        + f"【待翻译文本】\n{current_source}"
    )
