# EMS Speech Setup

`EMS_Whisper/whisper.cpp_realtime_stream` is tracked in this repo as a Git submodule.

## Important

A normal parent-repo clone does **not** automatically download submodule contents.

If someone runs:

```bash
git clone <parent-repo-url>
```

the `whisper.cpp_realtime_stream` folder will exist only as a submodule entry until they initialize it.

## Recommended Clone

Clone the parent repo with submodules:

```bash
git clone --recurse-submodules <parent-repo-url>
```

## If The Repo Was Already Cloned

Run:

```bash
git submodule update --init --recursive
```

If the submodule URL ever changes, run:

```bash
git submodule sync --recursive
git submodule update --init --recursive
```

## EMS Whisper Submodule Path

The Whisper realtime stream submodule lives at:

```text
Demo/EMS_Speech/EMS_Whisper/whisper.cpp_realtime_stream
```

## Building The Whisper Realtime Binary

The Python manager expects the realtime binary at:

```text
Demo/EMS_Speech/EMS_Whisper/whisper.cpp_realtime_stream/build/bin/egosim_stream
```

If it is missing, build it from inside the submodule:

```bash
cd Demo/EMS_Speech/EMS_Whisper/whisper.cpp_realtime_stream
cmake -B build -DWHISPER_SDL2=ON
cmake --build build --config Release
```

## Notes

- The current submodule URL is SSH-based, so GitHub SSH access is required unless the URL is changed to HTTPS.
- After pulling parent-repo changes, submodule updates may also need:

```bash
git submodule update --init --recursive
```

## Speech Backends

The GUI's "Speech Recognition" card picks one backend. All three read the same
audio pipe (`/tmp/emsaudml`, 16 kHz mono s16le) and hand the same transcript
lines to the rest of the pipeline (numbers normalised by
`transcript_utils.py`, log in `/tmp/ems_session_logs/transcript_*.tsv`).

| Backend | Code | Needs |
|---|---|---|
| OpenAI Whisper (local) | `EMS_Whisper/` | the built `egosim_stream` binary (above) |
| Google Speech (cloud) | `EMS_GSpeech/` | `GOOGLE_APPLICATION_CREDENTIALS` in `Demo/.env` (default `EMS_GSpeech/service-account.json`) |
| AssemblyAI Medical (cloud) | `EMS_AssemblyAI/` | `ASSEMBLYAI_API_KEY` in `Demo/.env` |

Keys go in `Demo/.env` (copy `Demo/.env.example`); see `Demo/Utils/env_config.py`.

Both cloud backends share `cloud_stream.py`: the audio pipe is drained
continuously (writers never stall), and a streaming session is opened only
while a scene is running (Start .. Stop) **and** audio is arriving. A session is
closed about 3 s after the audio stops (e.g. the smart glasses disconnect), at
Stop, and on app exit, so an idle app is never billed. `Demo/.env` and the Google JSON key are gitignored.

AssemblyAI runs with Medical Mode (`domain=medical-v1`), the
`assemblyai-stt-3-7-realtime` model, US data residency and the EMS keyterms in
`EMS_AssemblyAI/ems_keyterms.py` (max 100 terms). Overrides:
`EMS_AAI_MODEL`, `EMS_AAI_DOMAIN` (`off` disables Medical Mode),
`EMS_AAI_HOST`, `EMS_AAI_MIN_TURN_SILENCE`, `EMS_AAI_MAX_TURN_SILENCE`.
Each session's billed duration, and the scene total, are printed in the
terminal (`[AssemblyAI] ... billed ...`).
