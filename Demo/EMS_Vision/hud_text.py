"""
Turns the pipeline's raw labels into short, readable HUD text.

Port of the smart glasses app's HudText.kt, so the desktop preview and the
glasses word things the same way.

Feedback arrives as "label (0.62)", e.g. "chest_compressions (0.62)" or
"Cardiac Arrest (0.91)"; detections use model class names such as "dummy" or
"bp monitor".
"""

import re

_TRAILING_CONFIDENCE = re.compile(r"^(.*?)\s*\(\s*([0-9]*\.?[0-9]+)\s*\)\s*$")

ACRONYMS = {"aed", "bvm", "bp", "iv", "cpr", "ecg", "ekg", "spo2", "ems", "gcs",
            "stemi", "copd", "chf", "ob", "als", "bls", "etco2", "io", "im"}
SMALL_WORDS = {"a", "an", "and", "as", "at", "by", "for", "in", "of", "on", "or", "the", "to", "with"}
OBJECT_NAMES = {
    "dummy": "Manikin",
    "iv needle": "IV needle",
    "bp monitor": "BP monitor",
    "bvm": "BVM",
    "defib pads": "Defib pads",
    "hands": "Hands",
}
ACTION_NAMES = {
    "administer_shock_aed": "Administer shock",
    "turn_on_aed": "Turn on AED",
    "place_bvm": "Place BVM",
}
# Labels that mean "no confident action" and must not replace the last one.
NON_ACTIONS = {"", "not confident", "none", "unknown", "n/a"}
# The model's own "nothing happening" class: shown like an action, but kept out of the history.
NO_ACTION_LABELS = {"no action", "no_action"}


def parse(raw):
    """'label (0.62)' -> ('label', 0.62); no or out-of-range confidence -> (text, None)."""
    trimmed = (raw or "").strip()
    match = _TRAILING_CONFIDENCE.match(trimmed)
    if not match:
        return trimmed, None
    try:
        confidence = float(match.group(2))
    except ValueError:
        return trimmed, None
    if not 0.0 <= confidence <= 1.0:
        return trimmed, None
    return match.group(1).strip(), confidence


def is_non_action(label):
    key = (label or "").strip().lower()
    return key in NON_ACTIONS or key.startswith("buffering") or key.startswith("unavailable")


def is_no_action(label):
    return (label or "").strip().lower() in NO_ACTION_LABELS


def _sentence_case(raw):
    words = [w for w in re.split(r"\s+", raw.replace("_", " ").strip()) if w]
    out = []
    for i, word in enumerate(words):
        lower = word.lower()
        if lower in ACRONYMS:
            out.append(lower.upper())
        elif i == 0:
            out.append(lower[:1].upper() + lower[1:])
        else:
            out.append(lower)
    return " ".join(out)


def pretty_action(raw):
    """'chest_compressions' -> 'Chest compressions', 'turn_on_aed' -> 'Turn on AED'."""
    key = raw.strip().lower()
    return ACTION_NAMES.get(key) or _sentence_case(raw)


def pretty_object(raw):
    """'dummy' -> 'Manikin', 'bp monitor' -> 'BP monitor'."""
    key = raw.strip().lower().replace("_", " ")
    return OBJECT_NAMES.get(key) or _sentence_case(raw)


def pretty_protocol(raw):
    """Keeps the server's casing; all-lowercase names get title case."""
    text = re.sub(r"\s+", " ", raw.replace("_", " ").strip())
    if any(c.isupper() for c in text):
        return text
    out = []
    for i, word in enumerate(text.split(" ")):
        lower = word.lower()
        if lower in ACRONYMS:
            out.append(lower.upper())
        elif i > 0 and word in SMALL_WORDS:
            out.append(word)
        else:
            out.append(word[:1].upper() + word[1:])
    return " ".join(out)
