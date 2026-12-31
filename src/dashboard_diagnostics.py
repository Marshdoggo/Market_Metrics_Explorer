"""Small, best-effort checkpoints for Community Cloud's process logs."""
import sys
import time


def checkpoint(stage, started, frame=None):
    fields = [f"[dashboard] stage={stage}", f"elapsed={time.monotonic() - started:.2f}s"]
    if frame is not None:
        fields.append(f"shape={frame.shape[0]}x{frame.shape[1]}")
    try:
        import resource

        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        divisor = 1024 ** 2 if sys.platform == "darwin" else 1024
        fields.append(f"peak_rss_mib={peak / divisor:.0f}")
    except (ImportError, AttributeError, OSError, ValueError):
        pass
    try:
        print(" ".join(fields), flush=True)
    except OSError:
        pass
