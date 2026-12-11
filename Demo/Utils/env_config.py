"""
API keys and secrets for the whole Demo app live in one file: Demo/.env
(copy Demo/.env.example; Demo/.gitignore keeps .env out of git).

    ANTHROPIC_API_KEY               Claude protocol prediction
    GOOGLE_APPLICATION_CREDENTIALS  Google Speech service-account JSON (path;
                                    relative paths are relative to Demo/)
    ASSEMBLYAI_API_KEY              AssemblyAI Medical speech-to-text

A variable already set in the shell environment takes precedence over the file.
load_env_file() is idempotent and cheap, so every module that needs a key
calls it before reading os.environ; that way the keys are found whether the
module runs inside the GUI or on its own.
"""
import os
from pathlib import Path

from Utils.runtime_paths import demo_path

ENV_FILE = demo_path(".env")

# The keys Demo/.env.example documents (reported by name at GUI startup).
API_KEY_NAMES = ("ANTHROPIC_API_KEY", "GOOGLE_APPLICATION_CREDENTIALS", "ASSEMBLYAI_API_KEY")


def load_env_file(path=None):
    """
    Read KEY=VALUE lines from a .env file (default: Demo/.env) into os.environ.

    Blank lines and # comments are skipped, an `export ` prefix and quotes
    around the value are allowed. Variables already set in the environment
    (and empty values) are left alone. Returns the names that were set from
    the file.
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


def resolve_demo_relative(path_value):
    """An absolute path for *path_value*; relative paths are taken from Demo/."""
    path = Path(os.path.expanduser(path_value))
    return path if path.is_absolute() else demo_path(str(path))
