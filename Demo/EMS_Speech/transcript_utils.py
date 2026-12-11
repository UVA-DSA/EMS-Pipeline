"""
Transcript post-processing shared by every speech backend (Whisper, Google),
so the rest of the pipeline sees the same text and the same session log
whichever backend produced it.
"""
import os
import re
import time

# ---------------------------------------------------------------------------
# Number normalization
# ASR output is inconsistent: "5 compressions" vs "five compressions".
# Ground truth writes 1-9 as words and >=10 as digits, so we normalise both
# directions to match that convention before writing to the transcript log.
# ---------------------------------------------------------------------------

_DIGIT_TO_WORD = {
    "0": "zero", "1": "one", "2": "two", "3": "three", "4": "four",
    "5": "five", "6": "six", "7": "seven", "8": "eight", "9": "nine",
}

_WORD_TO_DIGIT = {v: k for k, v in _DIGIT_TO_WORD.items()}
# Also handle ordinals that Whisper sometimes emits
_ORDINAL_TO_DIGIT = {
    "first": "1", "second": "2", "third": "3", "fourth": "4", "fifth": "5",
    "sixth": "6", "seventh": "7", "eighth": "8", "ninth": "9",
}


def normalize_numbers(text: str) -> str:
    """
    Normalise number tokens in *text* to match ground-truth conventions:
      • Standalone digit 0-9  →  word  ("5" → "five")
      • Spoken word for 0-9  →  word  (already correct; kept for safety)
      • Digit ≥ 10           →  kept as digit  ("30" → "30")
      • Ordinals first-ninth →  digit ("third" → "3")
    Punctuation attached to a token is preserved ("five," stays "five,").
    """
    tokens = text.split()
    result = []
    for token in tokens:
        # Strip leading/trailing punctuation for lookup, preserve it
        stripped = token.strip(".,!?;:\"'")
        punct_lead = token[: len(token) - len(token.lstrip(".,!?;:\"'"))]
        punct_trail = token[len(stripped) + len(punct_lead):]

        lower = stripped.lower()

        if re.fullmatch(r'\d+', stripped):
            n = int(stripped)
            if n <= 9:
                # Single digit → word (str(n): "00"/"07" are digits too)
                replacement = _DIGIT_TO_WORD[str(n)]
            else:
                # ≥ 10 → keep as digit
                replacement = stripped
        elif lower in _WORD_TO_DIGIT:
            # Already a word for 0-9 — keep it (ground truth uses words)
            replacement = lower
        elif lower in _ORDINAL_TO_DIGIT:
            # "third" → "3"
            replacement = _ORDINAL_TO_DIGIT[lower]
        else:
            replacement = stripped  # unchanged

        # Re-attach punctuation, preserving original capitalisation for non-number words
        if replacement == stripped.lower() and not replacement.isdigit():
            # Preserve original capitalisation — guard against empty stripped
            # (happens when a token is entirely punctuation e.g. "--" or "...")
            if stripped and replacement and stripped[0].isupper() and len(stripped) > 1:
                replacement = replacement[0].upper() + replacement[1:]
        result.append(punct_lead + replacement + punct_trail)

    return " ".join(result)


def fmt_timestamp(seconds: float) -> str:
    """Format seconds as MM:SS.mmm to match ground-truth Start/End fields."""
    seconds = max(0.0, seconds)
    minutes = int(seconds // 60)
    secs    = seconds - minutes * 60
    return f"{minutes:02d}:{secs:06.3f}"


class TranscriptLog:
    """
    Timestamped transcript log, one per speech session:
        /tmp/ems_session_logs/transcript_<YYYYmmdd_HHMMSS>.tsv
    Format per line:  <start MM:SS.mmm>\t<end MM:SS.mmm>\t<utterance>
    (TSV header matches ground-truth field names for easy comparison.)
    """

    LOG_DIR = "/tmp/ems_session_logs"

    def __init__(self):
        os.makedirs(self.LOG_DIR, exist_ok=True)
        session_ts = time.strftime('%Y%m%d_%H%M%S')
        self.path = f"{self.LOG_DIR}/transcript_{session_ts}.tsv"
        self._f = open(self.path, "w", buffering=1)
        self._f.write("start\tend\tutterance\n")

    def write(self, start_s: float, end_s: float, text: str):
        if self._f is not None:
            self._f.write(f"{fmt_timestamp(start_s)}\t{fmt_timestamp(end_s)}\t{text}\n")

    def close(self):
        if self._f is not None:
            try:
                self._f.close()
            except Exception:
                pass
            self._f = None
