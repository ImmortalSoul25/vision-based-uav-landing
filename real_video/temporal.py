"""13.1G. Frame availability, interruption intervals and processing latency."""

import numpy as np

from real_video.evaluation_metrics import available, fitted, support


def intervals(rows: list[dict], method: str, fps: float) -> tuple[dict, list[dict]]:
    """Use half-open intervals with one nominal frame for the final exposure."""
    times = np.array([float(r["timestamp_s"]) for r in rows])
    if (not len(times) or not np.isfinite(times).all() or np.any(np.diff(times) <= 0)
            or not np.isfinite(fps) or fps <= 0):
        raise ValueError("Need increasing timestamps and positive FPS")
    present = np.array([available(r, method) for r in rows])
    edges = np.flatnonzero(np.diff(np.r_[True, present, True])).reshape(-1, 2)
    end = times[-1] + 1/fps
    gaps = []
    for start, stop in edges:
        recovered = stop < len(times)
        reason = ("never_seen" if not recovered else "initial") if start == 0 else (
            "reacquired" if recovered else "terminal")
        until = times[stop] if recovered else end
        gaps.append(dict(method=method, first=int(start), last=int(stop-1), start_s=times[start],
                         end_s=until, duration_s=until-times[start], kind=reason))
    recovered = [g["duration_s"] for g in gaps if g["kind"] == "reacquired"]
    return dict(method=method, frames=len(rows), available=int(sum(present)),
                fraction=present.mean(), first_s=times[present][0] if present.any() else None,
                gaps=len(gaps), longest_gap_s=max((g["duration_s"] for g in gaps), default=0.),
                terminal_loss=not bool(present[-1]), reacquired=len(recovered),
                median_reacquisition_s=np.median(recovered) if recovered else None), gaps


def jumps(rows: list[dict], width: int) -> list[dict]:
    """Apparent motion only. Camera motion and edge switching are both possible."""
    values = []
    for prev, curr in zip(rows, rows[1:]):
        if not (available(prev, "edges") and available(curr, "edges")):
            continue
        a, b = support(prev), support(curr)
        lo, hi = max(a[0], b[0]), min(a[1], b[1])
        if hi <= lo:
            continue
        y = (lo+hi)/2
        delta = float(fitted(curr, y).mean()-fitted(prev, y).mean())
        values.append(dict(frame=int(curr["frame"]), timestamp_s=float(curr["timestamp_s"]),
                           y=y, delta_px=delta, fraction=abs(delta)/width))
    return values


def latency(rows: list[dict], fps: float) -> dict:
    ms = np.array([float(r["paired_ms"]) for r in rows])
    if not len(ms) or not np.isfinite(ms).all() or np.any(ms <= 0) or not np.isfinite(fps) or fps <= 0:
        raise ValueError("Invalid processing times or FPS")
    return dict(mean_ms=ms.mean(), median_ms=np.median(ms), p95_ms=np.percentile(ms, 95),
                max_ms=ms.max(), paired_fps=1000/ms.mean(), budget_ms=1000/fps,
                over_budget=int(sum(ms > 1000/fps)))
