"""Found-Sound Song Maker — Flask backend.

Endpoints:
  GET  /health
  GET  /defaults-available
  GET  /default-sample/<slot>
  POST /classify              audio file       -> { scores, best_match }
  POST /morph                  audio + target   -> wav bytes
  GET  /analyze-midi/<name>                     -> { needed_slots, ... }
  POST /render-song            midi + slots     -> wav bytes
  POST /submit                prompt + clips   -> { title, tempo, midi, slots }
"""
import base64
import io
import os
import re
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
from flask import Flask, Response, jsonify, request
from flask_cors import CORS

from pipeline import (
    GM_DRUM_NOTES,
    INSTRUMENT_PITCH,
    SR,
    classify_sound,
    identify_tracks,
    process_sound,
    render_song,
    separate_sounds,
    strip_silence,
    load_audio,
    _load_y_from_input,
)

# ── vLLM MIDI generation (loaded once at startup) ─────────────────────────────
os.environ.setdefault("VLLM_USE_DEEP_GEMM", "0")

_VLLM_AVAILABLE = False
try:
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams, TokensPrompt
    from midi_llm.utils import (
        AMT_GPT2_BOS_ID,
        ALLOWED_TOKEN_IDS,
        LLAMA_VOCAB_SIZE,
        has_excessive_notes_at_any_time,
    )
    from anticipation.convert import events_to_midi

    _MODEL_PATH   = os.environ.get("MIDI_LLM_MODEL", "slseanwu/MIDI-LLM_Llama-3.2-1B")
    _SYSTEM_PROMPT = "You are a world-class composer. Please compose some music according to the following description: "
    _TEMPERATURE  = float(os.environ.get("MIDI_LLM_TEMPERATURE", "1.0"))
    _TOP_P        = float(os.environ.get("MIDI_LLM_TOP_P",       "0.98"))
    _MAX_TOKENS   = int(os.environ.get("MIDI_LLM_MAX_TOKENS",    "2046"))
    _GPU_MEM      = float(os.environ.get("MIDI_LLM_GPU_MEM",     "0.9"))

    print(f"Loading tokenizer from {_MODEL_PATH} ...")
    _tokenizer = AutoTokenizer.from_pretrained(_MODEL_PATH, pad_token="<|eot_id|>")
    _sampling_params = SamplingParams(
        temperature=_TEMPERATURE, top_p=_TOP_P, n=1,
        max_tokens=_MAX_TOKENS, allowed_token_ids=ALLOWED_TOKEN_IDS,
    )
    print("Loading vLLM model ...")
    _llm = LLM(
        model=_MODEL_PATH, tokenizer=_MODEL_PATH,
        gpu_memory_utilization=_GPU_MEM, trust_remote_code=True,
    )
    print("Model ready.")
    _VLLM_AVAILABLE = True
except Exception as _vllm_err:
    print(f"vLLM not available, falling back to Anthropic API: {_vllm_err}")


def _generate_midi_bytes(prompt: str) -> bytes:
    if _VLLM_AVAILABLE:
        full_prompt = _SYSTEM_PROMPT + prompt + " "
        input_ids = _tokenizer(full_prompt, padding=False)["input_ids"]
        input_ids.append(AMT_GPT2_BOS_ID + LLAMA_VOCAB_SIZE)
        outputs = _llm.generate([TokensPrompt(prompt_token_ids=input_ids)], _sampling_params)
        token_ids = outputs[0].outputs[0].token_ids
        midi_tokens = [t - LLAMA_VOCAB_SIZE for t in token_ids]
        if has_excessive_notes_at_any_time(midi_tokens, max_notes_per_time=64):
            raise ValueError("generation failed validation (excessive notes)")
        midi_obj = events_to_midi(midi_tokens)
        buf = io.BytesIO()
        midi_obj.save(file=buf)
        return buf.getvalue()
    else:
        from generate import build_midi, compose
        composition = compose(prompt)
        return build_midi(composition), composition.get("title", "untitled"), int(composition.get("tempo", 120))
# ──────────────────────────────────────────────────────────────────────────────

REPO_ROOT = Path(__file__).parent.resolve()
MIDI_DIR = (REPO_ROOT / "web" / "public" / "midi").resolve()
SAMPLES_DIR = (REPO_ROOT / "samples").resolve()
MAX_UPLOAD_BYTES = 20 * 1024 * 1024  # 20 MB

DEFAULT_SAMPLES: dict[str, str] = {
    "piano":     "test6_piano.wav",
    "aguitar":   "test6_aguitar.wav",
    "eguitar":   "test5_eguitar.wav",
    "bguitar":   "test2_bguitar.wav",
    "cello":     "test4_cello.wav",
    "kickdrum":  "test3_kickdrum.wav",
    "hihat":     "test1_hihat.wav",
}

app = Flask(__name__)

CORS(
    app,
    origins=re.compile(r"^http://(localhost|127\.0\.0\.1):\d+$"),
    supports_credentials=False,
)


def _slug(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", s.lower()).strip("-") or "track"


def _wav_bytes(y: np.ndarray) -> bytes:
    buf = io.BytesIO()
    sf.write(buf, y.astype(np.float32), SR, subtype="PCM_16", format="WAV")
    return buf.getvalue()


def _err(status: int, detail: str):
    return jsonify({"detail": detail}), status


@app.get("/health")
def health():
    return jsonify({"ok": True, "instruments_loaded": len(INSTRUMENT_PITCH)})


@app.get("/defaults-available")
def defaults_available():
    return jsonify({"slots": sorted(DEFAULT_SAMPLES.keys())})


@app.get("/default-sample/<instrument_key>")
def default_sample(instrument_key: str):
    if instrument_key not in INSTRUMENT_PITCH:
        return _err(400, f"unknown instrument: {instrument_key}")
    if instrument_key not in DEFAULT_SAMPLES:
        return _err(404, f"no found-sound default for {instrument_key} — please record or upload")
    sample_path = SAMPLES_DIR / DEFAULT_SAMPLES[instrument_key]
    if not sample_path.exists():
        return _err(404, f"missing sample file: {sample_path.name}")
    y, _ = load_audio(str(sample_path))
    y = strip_silence(y)
    return Response(_wav_bytes(y), mimetype="audio/wav")


@app.post("/classify")
def classify_endpoint():
    if "audio" not in request.files:
        return _err(400, "missing audio file")
    raw = request.files["audio"].read()
    if len(raw) > MAX_UPLOAD_BYTES:
        return _err(413, "audio over 20 MB")
    if len(raw) == 0:
        return _err(400, "empty audio")
    try:
        return jsonify(classify_sound(raw))
    except Exception as e:
        return _err(500, f"classify failed: {e}")


@app.post("/prep-raw")
def prep_raw_endpoint():
    """Decode any audio (webm/ogg/wav/m4a/etc) → mono float32 SR WAV bytes.
    Used by the /raw page to convert recordings into a format /render-song can read.
    No morphing — preserves the user's natural timbre.
    """
    if "audio" not in request.files:
        return _err(400, "missing audio file")
    raw = request.files["audio"].read()
    if len(raw) > MAX_UPLOAD_BYTES:
        return _err(413, "audio over 20 MB")
    if len(raw) == 0:
        return _err(400, "empty audio")
    try:
        y = strip_silence(_load_y_from_input(raw))
    except Exception as e:
        return _err(500, f"prep failed: {e}")
    if len(y) == 0:
        return _err(400, "audio is silent after trimming")
    return Response(_wav_bytes(y), mimetype="audio/wav")


@app.post("/morph")
def morph_endpoint():
    target_instrument = request.form.get("target_instrument", "")
    if not target_instrument:
        return _err(400, "missing target_instrument")
    if target_instrument not in INSTRUMENT_PITCH:
        return _err(400, f"unknown instrument: {target_instrument}")
    if "audio" not in request.files:
        return _err(400, "missing audio file")
    raw = request.files["audio"].read()
    if len(raw) > MAX_UPLOAD_BYTES:
        return _err(413, "audio over 20 MB")
    if len(raw) == 0:
        return _err(400, "empty audio")
    try:
        wav_bytes = process_sound(raw, target_instrument)
    except Exception as e:
        return _err(500, f"morph failed: {e}")
    return Response(wav_bytes, mimetype="audio/wav")


@app.get("/analyze-midi/<filename>")
def analyze_midi(filename: str):
    if "/" in filename or "\\" in filename or ".." in filename:
        return _err(400, "invalid filename")
    midi_path = (MIDI_DIR / filename).resolve()
    try:
        midi_path.relative_to(MIDI_DIR)
    except ValueError:
        return _err(400, "outside midi dir")
    if not midi_path.exists():
        return _err(404, f"midi not found: {filename}")

    import pretty_midi
    midi = pretty_midi.PrettyMIDI(str(midi_path))
    track_map = identify_tracks(midi)

    needed: dict[str, dict] = {}
    for slot_key, inst in track_map.items():
        if slot_key == "__drums__":
            continue
        needed[slot_key] = {"notes": len(inst.notes), "track_name": inst.name or slot_key}

    drum_inst = track_map.get("__drums__")
    if drum_inst is not None:
        for slot_key, drum_pitches in GM_DRUM_NOTES.items():
            count = sum(1 for n in drum_inst.notes if int(n.pitch) in drum_pitches)
            if count > 0:
                needed[slot_key] = {"notes": count, "track_name": "Drums"}

    return jsonify({
        "filename": filename,
        "duration_sec": float(midi.get_end_time()),
        "needed_slots": needed,
    })


@app.post("/submit")
def submit_endpoint():
    """One-shot endpoint: separate sounds, generate MIDI, assign sounds to slots.

    Request:
        { "prompt": "...", "clips": { "<clip_id>": "<base64_audio>", ... } }

    Response:
        {
            "title": "...",
            "tempo": 120,
            "midi": "<base64_midi>",
            "slots": { "<slot_key>": "<base64_wav>", ... }
        }

    slot_key is one of: piano aguitar eguitar bguitar violin cello trumpet flute
                        kickdrum snaredrum hihat

    Each user sound is classified and assigned to the MIDI slot it best matches.
    Sounds are reused when there are more MIDI slots than recorded sounds.
    MIDI generation uses the vLLM server when MIDI_GEN_URL is set,
    otherwise the Anthropic API via generate.py.
    """
    import pretty_midi

    body = request.get_json(silent=True) or {}
    prompt = body.get("prompt", "")
    clips: dict[str, str] = body.get("clips", {})

    # 1. Separate each clip into individual sounds and collect them all
    all_sounds: list[np.ndarray] = []
    for clip_id, b64 in clips.items():
        try:
            raw = base64.b64decode(b64)
        except Exception:
            return _err(400, f"clip {clip_id!r}: bad base64")
        if not raw:
            continue
        try:
            sounds = separate_sounds(raw)
        except Exception as e:
            return _err(500, f"clip {clip_id!r}: separation failed: {e}")
        all_sounds.extend(sounds)
        print(f"[submit] clip={clip_id!r}  {len(sounds)} sound(s)")

    # 2. Classify each sound against our 11 instruments
    classified: list[tuple[np.ndarray, dict[str, float]]] = []
    for sound in all_sounds:
        try:
            result = classify_sound(_wav_bytes(sound))
            classified.append((sound, result["scores"]))
        except Exception:
            classified.append((sound, {}))

    # 3. Generate MIDI
    title = "untitled"
    tempo = 120
    try:
        gen_result = _generate_midi_bytes(prompt)
        if isinstance(gen_result, tuple):
            midi_bytes, title, tempo = gen_result
        else:
            midi_bytes = gen_result
    except Exception as e:
        return _err(500, f"MIDI generation failed: {e}")

    # 4. Parse MIDI → find which instrument slots are actually used
    midi_obj = pretty_midi.PrettyMIDI(io.BytesIO(midi_bytes))
    track_map = identify_tracks(midi_obj)

    needed_slots: set[str] = set()
    for key, inst in track_map.items():
        if key == "__drums__":
            for slot_key, drum_pitches in GM_DRUM_NOTES.items():
                if any(int(n.pitch) in drum_pitches for n in inst.notes):
                    needed_slots.add(slot_key)
        else:
            needed_slots.add(key)

    # 5. Assign sounds to slots — for each slot pick the sound with the highest
    #    classification score for that slot; sounds are reused across slots freely.
    slots_out: dict[str, str] = {}
    if classified:
        for slot in needed_slots:
            arr, scores = max(classified, key=lambda x: x[1].get(slot, 0.0))
            slots_out[slot] = base64.b64encode(_wav_bytes(arr)).decode()

    print(
        f"[submit] title={title!r} tempo={tempo} "
        f"sounds={len(all_sounds)} needed={sorted(needed_slots)} assigned={sorted(slots_out)}"
    )
    return jsonify({
        "title": title,
        "tempo": tempo,
        "midi": base64.b64encode(midi_bytes).decode(),
        "slots": slots_out,
    })


@app.post("/process-clips")
def process_clips_endpoint():
    """Receive a dict of recorded clips, split each into individual sounds by
    power tracking, apply phone HPF + silence alignment, and return the cleaned
    segments per clip as base64-encoded WAV.

    Request body:
        { "clips": { "<clip_id>": "<base64_audio>", ... } }

    Response:
        { "<clip_id>": ["<base64_wav>", ...], ... }
    """
    body = request.get_json(silent=True) or {}
    clips: dict[str, str] = body.get("clips", {})
    result: dict[str, list[str]] = {}

    for clip_id, b64 in clips.items():
        try:
            raw = base64.b64decode(b64)
        except Exception:
            return _err(400, f"clip {clip_id!r}: bad base64")
        if not raw:
            result[clip_id] = []
            continue
        try:
            sounds = separate_sounds(raw)
        except Exception as e:
            return _err(500, f"clip {clip_id!r}: separation failed: {e}")
        result[clip_id] = [base64.b64encode(_wav_bytes(s)).decode() for s in sounds]
        print(f"[process-clips] clip={clip_id!r}  found {len(sounds)} sound(s)")

    return jsonify(result)


@app.post("/render-song")
def render_endpoint():
    body = request.get_json(silent=True) or {}
    midi_filename: str = body.get("midi_filename", "")
    slots: dict[str, str] = body.get("slots", {})
    tempo_percent = float(body.get("tempo_percent", 100.0))
    raw_mode = bool(body.get("raw_mode", False))
    temperature = float(body.get("temperature", 1.0))

    print(f"[render-song] midi={midi_filename!r} slots={list(slots.keys())} tempo={tempo_percent} raw_mode={raw_mode} temperature={temperature}")

    if not (50.0 <= tempo_percent <= 200.0):
        return _err(400, "tempo_percent must be between 50 and 200")
    if not (0.0 <= temperature <= 1.0):
        return _err(400, "temperature must be between 0 and 1")
    if "/" in midi_filename or "\\" in midi_filename or ".." in midi_filename:
        return _err(400, "invalid midi_filename")
    midi_path = (MIDI_DIR / midi_filename).resolve()
    try:
        midi_path.relative_to(MIDI_DIR)
    except ValueError:
        return _err(400, "midi_filename outside midi dir")
    if not midi_path.exists():
        return _err(404, f"midi not found: {midi_filename}")

    slot_samples: dict[str, np.ndarray] = {}
    for slot_key, b64 in slots.items():
        if slot_key not in INSTRUMENT_PITCH:
            return _err(400, f"unknown slot: {slot_key}")
        try:
            raw = base64.b64decode(b64)
        except Exception:
            return _err(400, f"slot {slot_key}: bad base64")
        if not raw:
            continue
        try:
            audio_data, sr = sf.read(io.BytesIO(raw), dtype="float32", always_2d=False)
        except Exception as e:
            return _err(400, f"slot {slot_key}: bad wav ({e})")
        if audio_data.ndim == 2:
            audio_data = audio_data.mean(axis=1)
        if sr != SR:
            audio_data = librosa.resample(audio_data, orig_sr=sr, target_sr=SR)
        slot_samples[slot_key] = audio_data.astype(np.float32)

    if not slot_samples:
        return _err(400, "no slots filled — fill at least 1")

    try:
        out = render_song(
            str(midi_path),
            slot_samples,
            tempo_percent,
            raw_mode=raw_mode,
            temperature=temperature,
        )
    except Exception as e:
        return _err(500, f"render failed: {e}")

    wav_bytes = _wav_bytes(out)
    title_slug = _slug(midi_filename.rsplit(".", 1)[0])
    resp = Response(wav_bytes, mimetype="audio/wav")
    resp.headers["Content-Disposition"] = f'attachment; filename="{title_slug}-found-sound-cover.wav"'
    return resp


@app.post("/sample-beat")
def sample_beat_endpoint():
    """Render the sample MIDI (take-care.mid) using pre-classified people's voices.

    Request: { "midi_b64": "<base64_midi>", "temperature": 0.3 }
    Response: { "audio": "<base64_wav>", "midi": "<base64_midi>", "assignments": {...} }
    """
    import json as _json
    import pretty_midi
    import tempfile

    body = request.get_json(silent=True) or {}
    midi_b64 = body.get("midi_b64", "")
    temperature = float(body.get("temperature", 0.3))

    if not midi_b64:
        return _err(400, "missing midi_b64")

    try:
        midi_bytes = base64.b64decode(midi_b64)
    except Exception:
        return _err(400, "invalid midi_b64")

    cls_path = REPO_ROOT / "people-classifications.json"
    if not cls_path.exists():
        return _err(500, "people-classifications.json not found — run pre-processing first")

    with open(cls_path) as f:
        classifications = _json.load(f)

    # Parse MIDI to determine needed instrument slots
    midi_obj = pretty_midi.PrettyMIDI(io.BytesIO(midi_bytes))
    track_map = identify_tracks(midi_obj)

    needed_slots: set[str] = set()
    for key, inst in track_map.items():
        if key == "__drums__":
            for slot_key, drum_pitches in GM_DRUM_NOTES.items():
                if any(int(n.pitch) in drum_pitches for n in inst.notes):
                    needed_slots.add(slot_key)
        else:
            needed_slots.add(key)

    # Assign people to slots: highest-scoring unused person per slot
    people = list(classifications.items())  # [(name, {best_match, scores})]
    used_names: set[str] = set()
    assignments: dict[str, str] = {}

    for slot in sorted(needed_slots):
        best_name, best_score = None, -1.0
        for name, data in people:
            if name in used_names:
                continue
            score = data["scores"].get(slot, 0.0)
            if score > best_score:
                best_score, best_name = score, name
        if best_name:
            assignments[slot] = best_name
            used_names.add(best_name)

    print(f"[sample-beat] needed={sorted(needed_slots)} assignments={assignments}")

    # Load each person's pre-processed WAV
    people_dir = REPO_ROOT / "people-samples"
    slot_samples: dict[str, np.ndarray] = {}
    for slot, name in assignments.items():
        wav_path = people_dir / f"{name}.wav"
        if not wav_path.exists():
            print(f"  WARNING: missing {wav_path}")
            continue
        try:
            y, sr = sf.read(str(wav_path), dtype="float32", always_2d=False)
            if y.ndim == 2:
                y = y.mean(axis=1)
            if sr != SR:
                y = librosa.resample(y, orig_sr=sr, target_sr=SR)
            slot_samples[slot] = y.astype(np.float32)
        except Exception as e:
            print(f"  WARNING: could not load {wav_path}: {e}")

    if not slot_samples:
        return _err(500, "no slot samples loaded")

    # Render via temp file (render_song needs a path)
    with tempfile.NamedTemporaryFile(suffix=".mid", delete=False) as tmp:
        tmp.write(midi_bytes)
        tmp_path = tmp.name

    try:
        out = render_song(tmp_path, slot_samples, tempo_percent=100.0, raw_mode=True, temperature=temperature)
    except Exception as e:
        return _err(500, f"render failed: {e}")
    finally:
        os.unlink(tmp_path)

    return jsonify({
        "audio": base64.b64encode(_wav_bytes(out)).decode(),
        "midi": midi_b64,
        "assignments": assignments,
    })


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False)

