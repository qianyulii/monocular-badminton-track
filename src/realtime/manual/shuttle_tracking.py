"""Subprocess-isolated TrackNetV3 tracking for the manual editor."""

import json
from pathlib import Path
import subprocess
import sys
import tempfile

from paths import TRACKNET_MODEL


class ManualShuttleTracker:
    """Run PyTorch outside the SciPy GUI process to isolate OpenMP runtimes."""

    def __init__(
            self, video, fps, model_path=TRACKNET_MODEL, batch_size=2):
        self.video = str(video)
        self.fps = float(fps)
        self.model_path = Path(model_path)
        self.batch_size = max(1, int(batch_size))
        self.worker_path = Path(__file__).with_name("tracknet_worker.py")

    def scan(self, start_frame, end_frame, _start_uv_px=None, status=None):
        start_frame = int(start_frame)
        end_frame = int(end_frame)
        if end_frame <= start_frame:
            raise RuntimeError("END must be after START before tracking")
        if not self.model_path.exists():
            raise RuntimeError(
                f"TrackNet checkpoint not found: {self.model_path}")

        temporary = tempfile.NamedTemporaryFile(
            suffix=".json", delete=False, dir=self.model_path.parent)
        result_path = Path(temporary.name)
        temporary.close()
        command = [
            sys.executable,
            str(self.worker_path),
            "--video", self.video,
            "--model", str(self.model_path),
            "--start-frame", str(start_frame),
            "--end-frame", str(end_frame),
            "--batch-size", str(self.batch_size),
            "--output", str(result_path),
        ]
        try:
            process = subprocess.Popen(
                command,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
            )
            output_lines = []
            for line in process.stdout:
                message = line.strip()
                if not message:
                    continue
                output_lines.append(message)
                print(message, flush=True)
                if status is not None:
                    status(message)
            return_code = process.wait()
            if return_code != 0:
                detail = output_lines[-1] if output_lines else \
                    f"worker exited with code {return_code}"
                raise RuntimeError(f"TrackNetV3 failed: {detail}")
            payload = json.loads(result_path.read_text(encoding="utf-8"))
            return payload["observations"]
        finally:
            result_path.unlink(missing_ok=True)
