# emotion-recognition

HTTP service that receives a JPEG frame, detects the dominant emotion with DeepFace and returns a command string.
Only `happy`, `sad`, `angry`, `neutral` and `surprise` trigger commands (fear and disgust are unreliable in public models).

## Install uv

The project is managed with [uv](https://docs.astral.sh/uv/). It also downloads the right Python
(3.12, pinned in `.python-version`), so you don't need to install it yourself.

Linux and macOS:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

Windows (PowerShell):

```powershell
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

Alternatively, with pip inside a virtual environment (system-wide `pip install` is blocked on recent
Linux distributions by PEP 668):

```bash
python3 -m venv ~/.local/share/uv-bootstrap
~/.local/share/uv-bootstrap/bin/pip install uv
ln -s ~/.local/share/uv-bootstrap/bin/uv ~/.local/bin/uv
```

Check it works with `uv --version`; if the command isn't found, open a new shell so `~/.local/bin` is on your `PATH`.

## Run

```bash
uv sync
uv run uvicorn emotion_recognition.main:app --host 0.0.0.0 --port 8000
```

The first start downloads the DeepFace emotion weights and, if there are known people, the Facenet weights
(about 90 MB) into `~/.deepface`.

## API

```bash
curl -X POST http://localhost:8000/v1/analyze \
  -H "Content-Type: image/jpeg" -H "X-Device-Id: esp32-1" \
  --data-binary @frame.jpg
```

```json
{"face": true, "emotion": "happy", "confidence": 0.91, "command": "LED:GREEN", "stable": true}
```

`command` is non-null only when the emotion is stable over the last frames and the cooldown has elapsed.
Smoothing state is kept per `X-Device-Id`, in memory.

When the face belongs to a known person (see below), `person` is set and `command` is `LED:<Name>` instead of the
emotion command:

```json
{"face": true, "emotion": "happy", "confidence": 0.91, "person": "Savino", "command": "LED:Savino", "stable": true}
```

`person` is `null` when nobody is recognised. The emotion is always reported.

## Known people

Add one folder of photos per person under `samples/` (the folder name is the person: `samples/savino/` ->
`Savino`) and restart the service. At startup every photo is turned into a Facenet embedding; a face in a
request is matched with the closest reference by cosine distance, and counts as that person when the distance
is at most 0.4 (the DeepFace threshold for Facenet). Photos where no face is detected are skipped, with a
warning in the log. No training is needed. `samples/emotions` is ignored.

- `GET /v1/commands`: current emotion -> command map
- `GET /healthz`

## Configuration

`EMOTION_*` environment variables or a `.env` file; see `.env.example` and `src/emotion_recognition/settings.py`.

- `EMOTION_FACES_DIR`: folder with one sub-folder of photos per known person (default `samples`)
- `EMOTION_PERSON_COMMAND`: command sent for a recognised person (default `LED:{name}`)

## Test

```bash
uv run pytest
```
