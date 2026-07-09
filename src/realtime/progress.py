"""Small terminal progress bar for long video processing runs."""
import sys
import time


def _format_duration(seconds):
    seconds = max(0, int(round(seconds)))
    hours, remainder = divmod(seconds, 3600)
    minutes, seconds = divmod(remainder, 60)
    if hours:
        return f"{hours:d}:{minutes:02d}:{seconds:02d}"
    return f"{minutes:02d}:{seconds:02d}"


class FrameProgress:
    def __init__(self, total_frames, enabled=True, width=28,
                 min_interval_s=0.25, stream=None):
        self.total_frames = max(1, int(total_frames))
        self.enabled = bool(enabled)
        self.width = width
        self.min_interval_s = min_interval_s
        self.stream = stream or sys.stderr
        self.started_at = time.perf_counter()
        self.last_render_at = 0.0
        self.last_render_current = -1
        self.last_line_length = 0
        self.current = 0

    def update(self, current, force=False):
        self.current = max(0, min(int(current), self.total_frames))
        if not self.enabled:
            return
        now = time.perf_counter()
        if not force and self.current < self.total_frames and \
                now - self.last_render_at < self.min_interval_s:
            return

        elapsed_s = max(now - self.started_at, 1e-6)
        processing_fps = self.current / elapsed_s
        fraction = self.current / self.total_frames
        filled = min(self.width, int(round(fraction * self.width)))
        bar = "#" * filled + "-" * (self.width - filled)
        remaining_frames = self.total_frames - self.current
        eta_s = (remaining_frames / processing_fps
                 if processing_fps > 1e-6 else 0.0)
        line = (
            f"[{bar}] {fraction * 100:6.2f}% "
            f"{self.current}/{self.total_frames} "
            f"{processing_fps:5.1f} fps "
            f"elapsed {_format_duration(elapsed_s)} "
            f"ETA {_format_duration(eta_s)}"
        )
        padding = " " * max(0, self.last_line_length - len(line))
        self.stream.write("\r" + line + padding)
        self.stream.flush()
        self.last_line_length = len(line)
        self.last_render_at = now
        self.last_render_current = self.current

    def close(self):
        if not self.enabled:
            return
        if self.last_render_current != self.current:
            self.update(self.current, force=True)
        self.stream.write("\n")
        self.stream.flush()
