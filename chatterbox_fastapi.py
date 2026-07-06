"""FastAPI wrapper for local Chatterbox TTS voice cloning.

Run:
    python chatterbox_fastapi.py

Swagger UI:
    http://127.0.0.1:8000/docs
"""

from __future__ import annotations

import os
import sys
import threading
import uuid
from pathlib import Path
from typing import Annotated, Literal


PROJECT_DIR = Path(__file__).resolve().parent
LOCAL_DEPS = PROJECT_DIR / ".deps"
HF_CACHE_DIR = PROJECT_DIR / ".hf-cache"
TMP_DIR = PROJECT_DIR / ".tmp"
UPLOAD_DIR = PROJECT_DIR / "uploads"
OUTPUT_DIR = PROJECT_DIR / "output"

for directory in (HF_CACHE_DIR, TMP_DIR, UPLOAD_DIR, OUTPUT_DIR):
    directory.mkdir(parents=True, exist_ok=True)

if LOCAL_DEPS.exists():
    sys.path.insert(0, str(LOCAL_DEPS))

os.environ.setdefault("HF_HOME", str(HF_CACHE_DIR))
os.environ.setdefault("HUGGINGFACE_HUB_CACHE", str(HF_CACHE_DIR / "hub"))
os.environ.setdefault("TEMP", str(TMP_DIR))
os.environ.setdefault("TMP", str(TMP_DIR))
os.environ.setdefault("TMPDIR", str(TMP_DIR))

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, RedirectResponse
from starlette.concurrency import run_in_threadpool

from hello_world_chatterbox_tts import SUPPORTED_VOICE_SAMPLE_EXTENSIONS, choose_device


app = FastAPI(
    title="Chatterbox TTS API",
    version="1.0.0",
    description="Generate cloned-voice WAV audio from narration text and an MP3/WAV voice sample.",
)

ModelDevice = Literal["auto", "cuda", "mps", "cpu"]

_model = None
_model_device: str | None = None
_model_lock = threading.Lock()


def patch_perth_watermarker() -> None:
    import perth

    if getattr(perth, "PerthImplicitWatermarker", None) is not None:
        return

    class NoopWatermarker:
        def apply_watermark(self, wav, sample_rate):
            return wav

    perth.PerthImplicitWatermarker = NoopWatermarker


def synthesize_to_file(
    *,
    text: str,
    voice_sample_path: Path,
    output_path: Path,
    device: ModelDevice,
    exaggeration: float,
    cfg_weight: float,
    temperature: float,
) -> tuple[Path, str]:
    global _model, _model_device

    resolved_device = choose_device(device)
    patch_perth_watermarker()

    import torchaudio
    from chatterbox.tts import ChatterboxTTS

    with _model_lock:
        if _model is None or _model_device != resolved_device:
            _model = ChatterboxTTS.from_pretrained(device=resolved_device)
            _model_device = resolved_device

        wav = _model.generate(
            text.strip(),
            audio_prompt_path=str(voice_sample_path),
            exaggeration=exaggeration,
            cfg_weight=cfg_weight,
            temperature=temperature,
        )
        torchaudio.save(str(output_path), wav, _model.sr)

    return output_path, resolved_device


@app.get("/", include_in_schema=False)
def redirect_to_docs() -> RedirectResponse:
    return RedirectResponse(url="/docs")


@app.get("/health", tags=["system"])
def health() -> dict[str, object]:
    return {
        "status": "ok",
        "model_loaded": _model is not None,
        "model_device": _model_device,
    }


@app.post(
    "/tts",
    tags=["tts"],
    summary="Generate cloned-voice speech",
    responses={
        200: {
            "content": {"audio/wav": {}},
            "description": "Generated WAV audio.",
        }
    },
)
async def create_tts(
    text: Annotated[
        str,
        Form(
            min_length=1,
            description="Narration text to synthesize.",
            examples=["Hello world. This is a cloned voice test."],
        ),
    ],
    voice_sample: Annotated[
        UploadFile,
        File(description="Reference voice sample used for cloning. Must be .mp3 or .wav."),
    ],
    device: Annotated[
        ModelDevice,
        Form(description="Inference device. Use auto unless you need to force CPU/CUDA/MPS."),
    ] = "auto",
    exaggeration: Annotated[
        float,
        Form(ge=0.0, le=2.0, description="Expressiveness control. Chatterbox default is 0.5."),
    ] = 0.5,
    cfg_weight: Annotated[
        float,
        Form(ge=0.0, le=1.0, description="CFG weight. Chatterbox default is 0.5."),
    ] = 0.5,
    temperature: Annotated[
        float,
        Form(gt=0.0, le=2.0, description="Sampling temperature. Chatterbox default is 0.8."),
    ] = 0.8,
) -> FileResponse:
    if not text.strip():
        raise HTTPException(status_code=400, detail="Narration text is empty.")

    suffix = Path(voice_sample.filename or "").suffix.lower()
    if suffix not in SUPPORTED_VOICE_SAMPLE_EXTENSIONS:
        supported = ", ".join(sorted(SUPPORTED_VOICE_SAMPLE_EXTENSIONS))
        raise HTTPException(status_code=400, detail=f"Voice sample must be one of: {supported}")

    request_id = uuid.uuid4().hex
    upload_path = UPLOAD_DIR / f"{request_id}{suffix}"
    output_path = OUTPUT_DIR / f"{request_id}.wav"

    try:
        with upload_path.open("wb") as file:
            while chunk := await voice_sample.read(1024 * 1024):
                file.write(chunk)

        if upload_path.stat().st_size == 0:
            raise HTTPException(status_code=400, detail="Voice sample file is empty.")

        await run_in_threadpool(
            synthesize_to_file,
            text=text,
            voice_sample_path=upload_path,
            output_path=output_path,
            device=device,
            exaggeration=exaggeration,
            cfg_weight=cfg_weight,
            temperature=temperature,
        )
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    finally:
        await voice_sample.close()
        upload_path.unlink(missing_ok=True)

    return FileResponse(
        output_path,
        media_type="audio/wav",
        filename=f"chatterbox-{request_id}.wav",
    )


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("chatterbox_fastapi:app", host="127.0.0.1", port=8000, reload=False)
