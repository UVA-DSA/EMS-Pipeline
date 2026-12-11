"""
claude_protocol_predictor.py

EMS protocol prediction with the Claude API, replacing the local EMSTinyBERT
model. Given the running scene transcript, Claude returns the 3 most likely
protocols with a confidence for each, highest first:

    p1, conf1
    p2, conf2
    p3, conf3

The protocol labels are the 43 labels EMSTinyBERT predicts
(``ungroup_p_node`` in EMS_Agent/Interface/default_sets.py), so everything
downstream (GUI protocol box, video HUD, smart-glasses feedback) sees the same
strings as before.

Latency choices:
  * Claude Opus 5 with thinking disabled: the answer starts right away.
    (Claude Opus 5.5 cannot run with thinking off, which is why this is
    Opus 5.)
  * Structured output: the reply is JSON whose "protocol" field can only be
    one of the 43 labels, so there is nothing to clean up or re-ask.
  * The system prompt (instructions + protocol list) never changes, so it is
    prompt-cached; each call only pays full price for the transcript.

Credentials: put the key in Demo/.env (copy Demo/.env.example; Demo/.gitignore
keeps .env out of git):
    ANTHROPIC_API_KEY=sk-ant-...
A key already set in the shell environment takes precedence over the file.

Quick test from the Demo/ folder:
    python -m EMS_Agent.claude_protocol_predictor "58 year old male, crushing chest pain radiating to the left arm"

This module does not import torch, so the pipeline can run without the local
model's dependencies when it uses Claude.
"""

import json
import os
import time
from pathlib import Path

import anthropic


# Demo/.env (this file is Demo/EMS_Agent/claude_protocol_predictor.py)
ENV_FILE = Path(__file__).resolve().parent.parent / ".env"


def load_env_file(path=None):
    """
    Read KEY=VALUE lines from a .env file (default: Demo/.env) into os.environ.

    Blank lines and # comments are skipped, an `export ` prefix and quotes
    around the value are allowed. Variables already set in the environment
    are left alone. Returns the names that were set from the file.
    """
    path = Path(path or ENV_FILE)
    if not path.is_file():
        return []
    loaded = []
    with open(path, "r") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            if line.startswith("export "):
                line = line[len("export "):]
            key, value = line.split("=", 1)
            key, value = key.strip(), value.strip()
            if len(value) >= 2 and value[0] == value[-1] and value[0] in "'\"":
                value = value[1:-1]
            if key and value and key not in os.environ:
                os.environ[key] = value
                loaded.append(key)
    return loaded


DEFAULT_MODEL = "claude-opus-5"
DEFAULT_EFFORT = "low"          # thinking is off; effort must stay at "high" or below
DEFAULT_TIMEOUT_S = 8.0         # a prediction later than this is stale for a live scene
DEFAULT_MAX_RETRIES = 1
TOP_K = 3

# Same labels, same order, as ungroup_p_node in EMS_Agent/Interface/default_sets.py.
# Copied here so this module does not import default_sets (which imports torch).
PROTOCOLS = [
    'airway - failed (protocol 3 - 16)',
    'environmental - heat exposure/heat exhaustion environmental - heat stroke (protocol 5 - 2)',
    'environmental - hypothermia (protocol 5 - 1)',
    'general - behavioral/patient restraint (protocol 3 - 4)',
    'general - cardiac arrest (protocol 2 - 7)',
    'general - cardiac arrest (protocol 8 - 2)',
    'general - pain control (protocol 3 - 10)',
    'general - pain control (protocol 9 - 8)',
    'hemorrhage control (protocol 4 - 14)',
    'injury - abdominal trauma (abdominal trauma) (protocol 4 - 2)',
    'injury - burns - thermal (protocol 10 - 2)',
    'injury - burns - thermal (protocol 4 - 3)',
    'injury - crush syndrome (protocol 4 - 4)',
    'injury - general trauma management (protocol 4 - 1)',
    'injury - head (protocol 10 - 4)',
    'injury - head (protocol 4 - 6)',
    'injury - thoracic (protocol 4 - 11)',
    'medical - abdominal pain (protocol 3 - 2)',
    'medical - allergic reaction/anaphylaxis (protocol 3 - 3)',
    'medical - allergic reaction/anaphylaxis (protocol 9 - 2)',
    'medical - altered mental status (protocol 3 - 15)',
    'medical - altered mental status (protocol 9 - 14)',
    'medical - bradycardia (protocol 2 - 9)',
    'medical - chest pain - cardiac suspected (protocol 2 - 1)',
    'medical - diabetic - hyperglycemia (protocol 3 - 7)',
    'medical - diabetic - hypoglycemia (protocol 3 - 8)',
    'medical - hypotension/shock (nontrauma) (protocol 3 - 13)',
    'medical - nausea/vomiting (protocol 3 - 9)',
    'medical - overdose/poisoning - calcium channel blocker (protocol 7 - 5)',
    'medical - overdose/poisoning - opioid (protocol 7 - 1)',
    'medical - overdose/poisoning - stimulant (protocol 7 - 2)',
    'medical - overdose/poisoning/toxic ingestion (protocol 9 - 9)',
    'medical - pulmonary edema/chf (protocol 2 - 3)',
    'medical - respiratory distress/asthma/copd/croup/reactive airway (respiratory distress - croup/epiglottits) (protocol 9 - 11)',
    'medical - respiratory distress/asthma/copd/croup/reactive airway (respiratory distress) (protocol 3 - 11)',
    'medical - seizure (protocol 3 - 12)',
    'medical - seizure (protocol 9 - 12)',
    'medical - st elevation myocardial infarction (acs/ami) (protocol 2 - 2)',
    'medical - stroke/tia (protocol 3 - 5)',
    'medical - supraventricular tachycardia (including atrial fibrillation) medical - tachycardia medical - ventricular tachycardia with a pulse (protocol 2 - 8)',
    'ob/gyn - childbirth/labor/delivery (protocol 6 - 2)',
    'ob/gyn - pre-term labor (pre-term labor) (protocol 6 - 12)',
    'spinal motion restriction (protocol 4 - 13)',
]

# Protocol -> chapter ("adult cardiovascular emergencies", "pediatric medical
# emergencies", ...), the same hierarchy file the TinyBERT graph uses.
_P2HIER_PATH = (Path(__file__).resolve().parent / "Interface" / "config_file"
                / "json files" / "multi-Graph" / "EMS" / "p2hier.json")


def _load_categories():
    try:
        with open(_P2HIER_PATH, "r") as f:
            p2hier = json.load(f)
    except (OSError, ValueError) as e:
        print(f"[ClaudeProtocol] Could not read {_P2HIER_PATH.name} ({e}); "
              f"listing protocols without chapters")
        return {}
    return {p: str(p2hier[p]).lower() for p in PROTOCOLS if p in p2hier}


def _protocol_list_text(categories):
    if not categories:
        return "\n".join(f"- {p}" for p in PROTOCOLS)
    groups = {}
    for p in PROTOCOLS:
        groups.setdefault(categories.get(p, "other"), []).append(p)
    sections = []
    for cat in sorted(groups):
        lines = "\n".join(f"- {p}" for p in groups[cat])
        sections.append(f"{cat}:\n{lines}")
    return "\n\n".join(sections)


def build_system_prompt():
    # Must stay byte-identical between calls so it is served from the prompt
    # cache: no timestamps, counters or other per-call values in here.
    return f"""You are the protocol-suggestion component of a real-time decision-support system used by EMS providers on scene. A wearable display shows your top suggestion to the provider while they work.

You will receive the running transcript of what is said on scene so far. It comes from live speech recognition, so expect misheard words, fragments, filler, and several speakers mixed together. It grows as the call goes on: use all of it, and when newer findings change the picture (for example the patient becomes pulseless), let the newer findings decide.

Choose the {TOP_K} protocols from the list below that most likely apply to this patient right now, ordered from most to least likely. For each, give a confidence between 0 and 1: your probability that the protocol applies to this patient. A patient can need more than one protocol, so the confidences are independent and do not need to add up to 1. Keep confidences low while the transcript is short or ambiguous, and still return {TOP_K} protocols even when it holds no clinical information yet.

Several conditions have an adult and a pediatric version, told apart by their chapter. Choose a pediatric version only when the transcript indicates the patient is younger than 18; if no age is given, assume an adult.

Copy each protocol name exactly as written in the list, and use {TOP_K} different protocols.

Protocols, grouped by chapter:

{_protocol_list_text(_load_categories())}"""


OUTPUT_SCHEMA = {
    "type": "object",
    "properties": {
        "predictions": {
            "type": "array",
            "description": f"The {TOP_K} most likely protocols, most likely first.",
            "items": {
                "type": "object",
                "properties": {
                    "protocol": {"type": "string", "enum": PROTOCOLS},
                    "confidence": {
                        "type": "number",
                        "description": "Probability between 0 and 1 that this protocol applies.",
                    },
                },
                "required": ["protocol", "confidence"],
                "additionalProperties": False,
            },
        },
    },
    "required": ["predictions"],
    "additionalProperties": False,
}


def format_predictions(predictions):
    """[(p1, c1), ...] -> 'p1, 0.91\\np2, 0.40\\np3, 0.12'."""
    return "\n".join(f"{p}, {c:.2f}" for p, c in predictions)


def _clean_predictions(raw_predictions):
    """Keep known, distinct labels with confidence clipped to [0, 1]; highest first; top 3."""
    best = {}
    for item in raw_predictions:
        if not isinstance(item, dict):
            continue
        protocol = item.get("protocol")
        if protocol not in PROTOCOLS:
            continue
        try:
            confidence = float(item.get("confidence"))
        except (TypeError, ValueError):
            continue
        confidence = min(max(confidence, 0.0), 1.0)
        if confidence > best.get(protocol, -1.0):
            best[protocol] = confidence
    ranked = sorted(best.items(), key=lambda kv: kv[1], reverse=True)
    return ranked[:TOP_K]


class ClaudeProtocolPredictor:
    """
    predictor = ClaudeProtocolPredictor()
    top3 = predictor.predict(narrative)   # [(protocol, confidence), ...] highest first

    Returns [] when no prediction could be made (API error, refusal, timeout);
    the reason is printed and the caller keeps the previous prediction.
    """

    def __init__(self, model=DEFAULT_MODEL, effort=DEFAULT_EFFORT,
                 timeout_s=DEFAULT_TIMEOUT_S, max_retries=DEFAULT_MAX_RETRIES,
                 client=None):
        self.model = model
        self.effort = effort
        if client is None:
            if "ANTHROPIC_API_KEY" in load_env_file():
                print(f"[ClaudeProtocol] Using ANTHROPIC_API_KEY from {ENV_FILE}")
            elif not os.environ.get("ANTHROPIC_API_KEY"):
                print(f"[ClaudeProtocol] ANTHROPIC_API_KEY is not set: add it to {ENV_FILE} "
                      f"(see .env.example next to it)")
            client = anthropic.Anthropic(timeout=timeout_s, max_retries=max_retries)
        self.client = client
        self._system = [{
            "type": "text",
            "text": build_system_prompt(),
            "cache_control": {"type": "ephemeral"},
        }]
        self.last_latency_ms = None

    def predict(self, narrative):
        narrative = (narrative or "").strip()
        if not narrative:
            return []

        t0 = time.perf_counter()
        try:
            response = self.client.beta.messages.create(
                model=self.model,
                max_tokens=1024,
                system=self._system,
                messages=[{
                    "role": "user",
                    "content": f"Transcript so far:\n<transcript>\n{narrative}\n</transcript>",
                }],
                thinking={"type": "disabled"},
                output_config={
                    "effort": self.effort,
                    "format": {"type": "json_schema", "schema": OUTPUT_SCHEMA},
                },
                # If the model declines on policy grounds, the API re-runs the
                # request on Anthropic's recommended fallback model.
                betas=["server-side-fallback-2026-07-01"],
                fallbacks="default",
            )
        except anthropic.AuthenticationError:
            print(f"[ClaudeProtocol] Authentication failed: check ANTHROPIC_API_KEY in {ENV_FILE} "
                  f"(a key set in the shell environment overrides the file)")
            return []
        except anthropic.RateLimitError:
            print("[ClaudeProtocol] Rate limited after retries; skipping this update")
            return []
        except anthropic.APITimeoutError:
            print("[ClaudeProtocol] Request timed out; skipping this update")
            return []
        except anthropic.APIStatusError as e:
            print(f"[ClaudeProtocol] API error {e.status_code}: {e.message}")
            return []
        except anthropic.APIConnectionError as e:
            print(f"[ClaudeProtocol] Network error: {e}")
            return []
        finally:
            self.last_latency_ms = (time.perf_counter() - t0) * 1000

        if response.stop_reason == "refusal":
            category = getattr(response.stop_details, "category", None)
            print(f"[ClaudeProtocol] Request declined (category={category}); skipping this update")
            return []
        if response.stop_reason == "max_tokens":
            print("[ClaudeProtocol] Reply was cut off at max_tokens; skipping this update")
            return []
        if any(getattr(it, "type", None) == "fallback_message"
               for it in (getattr(response.usage, "iterations", None) or [])):
            print(f"[ClaudeProtocol] Answered by fallback model {response.model}")

        text = next((b.text for b in response.content if b.type == "text"), "")
        try:
            data = json.loads(text)
        except ValueError:
            print(f"[ClaudeProtocol] Reply was not valid JSON: {text[:200]!r}")
            return []

        usage = response.usage
        print(f"[ClaudeProtocol] {self.last_latency_ms:.0f} ms | input {usage.input_tokens} "
              f"(cached {usage.cache_read_input_tokens or 0}) | output {usage.output_tokens}")
        return _clean_predictions(data.get("predictions", []))


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Predict the top-3 EMS protocols for a transcript with Claude.")
    parser.add_argument("transcript", help="scene transcript text")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--effort", default=DEFAULT_EFFORT)
    parser.add_argument("--show-prompt", action="store_true", help="print the system prompt and exit")
    args = parser.parse_args()

    if args.show_prompt:
        print(build_system_prompt())
        return

    predictor = ClaudeProtocolPredictor(model=args.model, effort=args.effort)
    top3 = predictor.predict(args.transcript)
    print(format_predictions(top3) if top3 else "(no prediction)")


if __name__ == "__main__":
    main()
