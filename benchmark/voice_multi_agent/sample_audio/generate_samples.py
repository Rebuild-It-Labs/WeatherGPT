#!/usr/bin/env python3
"""
Generate the test WAV files used by the voice benchmarks.

Creates one 16 kHz / 16-bit / mono WAV per utterance in the benchmark's utterance bank, a
``manifest.json`` (id, text, expected agent, file) and a ``noise_*.wav`` set for noise tests.

Engines
  tone      (default) synthetic tone bursts - correct length / timing for latency + VAD tests,
            NOT intelligible speech, so WER will be ~100% on a real STT.
  espeak    uses `espeak-ng` / `espeak` if installed  ->  intelligible robotic speech (WER is meaningful).
  say       macOS `say`.
  pyttsx3   uses the pyttsx3 package (Windows SAPI5 / macOS / espeak).
  piper     uses the `piper` CLI with --model <voice.onnx>  ->  natural neural speech.

For the most realistic numbers record real speech instead: save <utterance_id>.wav files into this folder
(16 kHz mono recommended; other sample rates are resampled naively by the benchmark).

Usage
    python generate_samples.py                      # tone placeholders (no dependencies)
    python generate_samples.py --engine espeak      # intelligible speech
    python generate_samples.py --engine piper --piper-model en_US-lessac-medium.onnx
    python generate_samples.py --list               # print the utterance ids / texts
"""
from __future__ import annotations

import argparse
import array
import json
import random
import shutil
import subprocess
import sys
import tempfile
import wave
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from test_voice_to_voice_latency import SAMPLE_RATE, UTTERANCES, read_wav_pcm16, synth_speech_like  # noqa: E402


def write_wav(path: Path, pcm: bytes) -> None:
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SAMPLE_RATE)
        w.writeframes(pcm)


def convert_to_16k(src: Path, dst: Path) -> None:
    """Convert any audio file to 16 kHz mono WAV (ffmpeg if present, else pure-python for PCM16 WAV)."""
    if shutil.which("ffmpeg"):
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(src), "-ar", str(SAMPLE_RATE), "-ac", "1",
                        "-sample_fmt", "s16", str(dst)], check=True)
    else:
        write_wav(dst, read_wav_pcm16(src))


def tts(engine: str, text: str, out: Path, args: argparse.Namespace) -> None:
    with tempfile.TemporaryDirectory() as td:
        raw = Path(td) / "raw.wav"
        if engine == "espeak":
            exe = shutil.which("espeak-ng") or shutil.which("espeak")
            if not exe:
                raise SystemExit("espeak-ng not found. Install it (apt install espeak-ng / brew install espeak) or use --engine tone")
            subprocess.run([exe, "-w", str(raw), "-s", "150", text], check=True)
        elif engine == "say":
            if not shutil.which("say"):
                raise SystemExit("`say` is only available on macOS")
            aiff = Path(td) / "raw.aiff"
            subprocess.run(["say", "-o", str(aiff), text], check=True)
            raw = aiff
        elif engine == "pyttsx3":
            try:
                import pyttsx3  # type: ignore
            except ImportError:
                raise SystemExit("pip install pyttsx3")
            eng = pyttsx3.init()
            eng.save_to_file(text, str(raw))
            eng.runAndWait()
        elif engine == "piper":
            if not (shutil.which("piper") and args.piper_model):
                raise SystemExit("piper CLI + --piper-model <voice.onnx> required")
            subprocess.run(["piper", "--model", args.piper_model, "--output_file", str(raw)], input=text.encode(), check=True)
        else:
            raise SystemExit(f"unknown engine {engine}")
        convert_to_16k(raw, out)


def noise_pcm(kind: str, seconds: float = 4.0, seed: int = 0) -> bytes:
    rng = random.Random(seed)
    n = int(seconds * SAMPLE_RATE)
    if kind == "white":
        return array.array("h", (int(rng.gauss(0, 2500)) for _ in range(n))).tobytes()
    # "babble"-ish: low-passed noise with slow amplitude modulation
    out, y = array.array("h"), 0.0
    for i in range(n):
        y = 0.97 * y + rng.gauss(0, 900)
        out.append(max(-32768, min(32767, int(y * (0.6 + 0.4 * ((i // 4000) % 2))))))
    return out.tobytes()


def main() -> int:
    ap = argparse.ArgumentParser(description="Generate WAV fixtures for the voice benchmarks.")
    ap.add_argument("--engine", default="tone", choices=["tone", "espeak", "say", "pyttsx3", "piper"])
    ap.add_argument("--piper-model", default=None, help="Path to a piper .onnx voice (engine=piper)")
    ap.add_argument("--out", default=str(HERE), help="Output directory (default: this folder)")
    ap.add_argument("--list", action="store_true", help="Print utterance ids and texts, then exit")
    args = ap.parse_args()

    if args.list:
        for uid, text, agent in UTTERANCES:
            print(f"{uid:24s} [{agent:12s}] {text}")
        return 0

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    manifest = []
    for i, (uid, text, agent) in enumerate(UTTERANCES):
        path = out / f"{uid}.wav"
        if args.engine == "tone":
            write_wav(path, synth_speech_like(text, seed=i))
        else:
            tts(args.engine, text, path, args)
        manifest.append({"id": uid, "text": text, "expected_agent": agent, "file": path.name, "engine": args.engine})
    for kind in ("white", "babble"):
        write_wav(out / f"noise_{kind}.wav", noise_pcm(kind))
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Wrote {len(UTTERANCES)} utterance WAVs + 2 noise WAVs + manifest.json to {out} (engine: {args.engine})")
    if args.engine == "tone":
        print("note: tone files are NOT intelligible speech. Use --engine espeak (or real recordings) for meaningful WER.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
