"""Generate cloned-voice speech with Chatterbox TTS.

Example:
    python hello_world_chatterbox_tts.py ^
        --text "Hello world. This is a cloned voice test." ^
        --voice-sample samples/my_voice.wav ^
        --output output/hello_world.wav
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


PROJECT_DIR = Path(__file__).resolve().parent
LOCAL_DEPS = PROJECT_DIR / ".deps"
if LOCAL_DEPS.exists():
    sys.path.insert(0, str(LOCAL_DEPS))

SUPPORTED_VOICE_SAMPLE_EXTENSIONS = {".mp3", ".wav"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Create speech from narration text using Chatterbox TTS and an "
            "MP3/WAV voice sample for cloning."
        )
    )
    narration = parser.add_mutually_exclusive_group(required=True)
    narration.add_argument(
        "--text",
        help='Narration text to synthesize, for example: "Hello world."',
    )
    narration.add_argument(
        "--text-file",
        type=Path,
        help="Path to a UTF-8 text file containing the narration.",
    )
    parser.add_argument(
        "--voice-sample",
        required=True,
        type=Path,
        help="Path to the reference voice sample (.mp3 or .wav).",
    )
    parser.add_argument(
        "--output",
        default=Path("hello_world_chatterbox.wav"),
        type=Path,
        help="Output WAV path. Defaults to hello_world_chatterbox.wav.",
    )
    parser.add_argument(
        "--device",
        default="auto",
        choices=("auto", "cuda", "mps", "cpu"),
        help="Inference device. Defaults to auto.",
    )
    parser.add_argument(
        "--exaggeration",
        default=0.5,
        type=float,
        help="Chatterbox expressiveness control. Defaults to 0.5.",
    )
    parser.add_argument(
        "--cfg-weight",
        default=0.5,
        type=float,
        help="Chatterbox CFG weight. Defaults to 0.5.",
    )
    parser.add_argument(
        "--temperature",
        default=0.8,
        type=float,
        help="Sampling temperature. Defaults to 0.8.",
    )
    return parser.parse_args()


def load_narration(args: argparse.Namespace) -> str:
    if args.text is not None:
        text = args.text
    else:
        if not args.text_file.exists():
            raise FileNotFoundError(f"Narration text file not found: {args.text_file}")
        text = args.text_file.read_text(encoding="utf-8")

    text = text.strip()
    if not text:
        raise ValueError("Narration is empty.")
    return text


def validate_voice_sample(path: Path) -> None:
    if not path.exists():
        raise FileNotFoundError(f"Voice sample not found: {path}")
    if not path.is_file():
        raise ValueError(f"Voice sample must be a file: {path}")
    if path.suffix.lower() not in SUPPORTED_VOICE_SAMPLE_EXTENSIONS:
        supported = ", ".join(sorted(SUPPORTED_VOICE_SAMPLE_EXTENSIONS))
        raise ValueError(f"Voice sample must be one of: {supported}")


def choose_device(requested_device: str) -> str:
    if requested_device != "auto":
        return requested_device

    import torch

    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def generate_audio(
    *,
    text: str,
    voice_sample_path: Path,
    output_path: Path,
    device: str,
    exaggeration: float,
    cfg_weight: float,
    temperature: float,
) -> None:
    try:
        import perth
        import torchaudio
    except ImportError as exc:
        raise RuntimeError(
            "Missing dependencies. Install Chatterbox TTS first, for example:\n"
            "  pip install chatterbox-tts\n"
            "If PyTorch/torchaudio need a specific CUDA build, install those from "
            "the official PyTorch instructions before running this script."
        ) from exc

    if getattr(perth, "PerthImplicitWatermarker", None) is None:
        print(
            "Warning: Perth watermarker is unavailable; saving audio without "
            "Chatterbox's built-in watermark.",
            file=sys.stderr,
        )

        class NoopWatermarker:
            def apply_watermark(self, wav, sample_rate):
                return wav

        perth.PerthImplicitWatermarker = NoopWatermarker

    from chatterbox.tts import ChatterboxTTS

    model = ChatterboxTTS.from_pretrained(device=device)
    wav = model.generate(
        text,
        audio_prompt_path=str(voice_sample_path),
        exaggeration=exaggeration,
        cfg_weight=cfg_weight,
        temperature=temperature,
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    torchaudio.save(str(output_path), wav, model.sr)


def main() -> int:
    args = parse_args()

    try:
        text = load_narration(args)
        validate_voice_sample(args.voice_sample)
        device = choose_device(args.device)
        generate_audio(
            text=text,
            voice_sample_path=args.voice_sample,
            output_path=args.output,
            device=device,
            exaggeration=args.exaggeration,
            cfg_weight=args.cfg_weight,
            temperature=args.temperature,
        )
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    print(f"Generated audio: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
