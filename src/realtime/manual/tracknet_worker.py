"""Command-line worker that keeps PyTorch out of the SciPy GUI process."""

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from realtime.manual.tracknet_inference import ManualShuttleTracker


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--start-frame", type=int, required=True)
    parser.add_argument("--end-frame", type=int, required=True)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    tracker = ManualShuttleTracker(
        args.video,
        fps=1.0,
        model_path=args.model,
        batch_size=args.batch_size,
    )
    observations = tracker.scan(
        args.start_frame,
        args.end_frame,
        status=lambda message: print(message, flush=True),
    )
    Path(args.output).write_text(
        json.dumps({"observations": observations}),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
