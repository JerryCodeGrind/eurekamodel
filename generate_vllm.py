"""
MIDI-LLM generation server.

Loads the vLLM model once at startup, then serves:
  POST /generate   { "prompt": "..." }  ->  MIDI file bytes
"""

import io
import os
import time

os.environ.setdefault("VLLM_USE_DEEP_GEMM", "0")

import torch
from flask import Flask, Response, jsonify, request
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams, TokensPrompt

from midi_llm.utils import (
    AMT_GPT2_BOS_ID,
    ALLOWED_TOKEN_IDS,
    LLAMA_VOCAB_SIZE,
    has_excessive_notes_at_any_time,
)
from anticipation.convert import events_to_midi

MODEL_PATH = os.environ.get("MIDI_LLM_MODEL", "slseanwu/MIDI-LLM_Llama-3.2-1B")
SYSTEM_PROMPT = "You are a world-class composer. Please compose some music according to the following description: "

TEMPERATURE   = float(os.environ.get("MIDI_LLM_TEMPERATURE",  "1.0"))
TOP_P         = float(os.environ.get("MIDI_LLM_TOP_P",        "0.98"))
MAX_TOKENS    = int(os.environ.get("MIDI_LLM_MAX_TOKENS",    "2046"))
GPU_MEM       = float(os.environ.get("MIDI_LLM_GPU_MEM",      "0.9"))

app = Flask(__name__)

print(f"Loading tokenizer from {MODEL_PATH} ...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, pad_token="<|eot_id|>")

sampling_params = SamplingParams(
    temperature=TEMPERATURE,
    top_p=TOP_P,
    n=1,
    max_tokens=MAX_TOKENS,
    allowed_token_ids=ALLOWED_TOKEN_IDS,
)

print(f"Loading vLLM model ...")
model = LLM(
    model=MODEL_PATH,
    tokenizer=MODEL_PATH,
    gpu_memory_utilization=GPU_MEM,
    trust_remote_code=True,
)
print("Model ready.")


def _generate_midi_bytes(prompt: str) -> bytes | None:
    full_prompt = SYSTEM_PROMPT + prompt + " "
    input_ids = tokenizer(full_prompt, padding=False)["input_ids"]
    input_ids.append(AMT_GPT2_BOS_ID + LLAMA_VxOCAB_SIZE)

    outputs = model.generate([TokensPrompt(prompt_token_ids=input_ids)], sampling_params)
    token_ids = outputs[0].outputs[0].token_ids
    midi_tokens = [t - LLAMA_VOCAB_SIZE for t in token_ids]

    if has_excessive_notes_at_any_time(midi_tokens, max_notes_per_time=64):
        return None

    midi_obj = events_to_midi(midi_tokens)
    buf = io.BytesIO()
    midi_obj.save(file=buf)
    return buf.getvalue()


@app.post("/generate")
def generate():
    data = request.get_json(silent=True) or {}
    prompt = (data.get("prompt") or "").strip()
    if not prompt:
        return jsonify({"error": "prompt is required"}), 400

    t0 = time.time()
    midi_bytes = _generate_midi_bytes(prompt)
    elapsed = time.time() - t0

    if midi_bytes is None:
        return jsonify({"error": "generation failed validation (excessive notes)"}), 500

    print(f"Generated {len(midi_bytes)} bytes in {elapsed:.2f}s for: {prompt!r}")
    return Response(
        midi_bytes,
        mimetype="audio/midi",
        headers={"Content-Disposition": 'attachment; filename="output.mid"'},
    )


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port)
