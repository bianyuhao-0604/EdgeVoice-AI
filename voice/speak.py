from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from voice.tts import TTSConfig, synthesize

DEFAULT_MODEL_DIR = PROJECT_ROOT / "models" / "tts" / "vits-melo-tts-zh_en"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Generate local Chinese-English speech with Melo VITS")
    parser.add_argument("--text", required=True)
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "logs" / "tts" / "generated.wav")
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--speaker-id", type=int, default=0)
    parser.add_argument("--speed", type=float, default=1.0)
    parser.add_argument("--json-output", type=Path)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    config = TTSConfig(
        model_dir=args.model_dir,
        num_threads=args.threads,
        speaker_id=args.speaker_id,
        speed=args.speed,
    )
    result = synthesize(args.text, args.output, config)
    report = {
        "text": args.text,
        "model_dir": str(args.model_dir),
        "speaker_id": args.speaker_id,
        "speed": args.speed,
        **asdict(result),
        "output_path": str(result.output_path),
    }
    rendered = json.dumps(report, ensure_ascii=False, indent=2)
    if args.json_output:
        args.json_output.parent.mkdir(parents=True, exist_ok=True)
        args.json_output.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
