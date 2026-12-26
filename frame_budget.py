"""If a model takes 10 ms to run, am I getting 100 frames a second on screen?

Run python frame_budget.py for a small example. Each row is one frame,
with timings in milliseconds. The demo uses made-up numbers and assumes
that the stages run one after another. For an asynchronous pipeline,
measure elapsed time at the output instead of adding stage timings.
"""

from math import ceil, isfinite
from statistics import fmean

STAGES = ("capture", "resize", "inference", "render")
EXAMPLE = (
    (6, 3, 10, 5),
    (7, 3, 10, 4),
    (8, 2, 10, 5),
    (9, 3, 10, 5),
)


def frame_budget(rows):
    frames = list(rows)
    if not frames:
        raise ValueError("Provide at least one frame")
    for row in frames:
        if len(row) != len(STAGES) or any(t < 0 or not isfinite(t) for t in row):
            raise ValueError("Expected four finite, nonnegative timings per frame")
    elapsed = sorted(map(sum, frames))
    if elapsed[0] == 0:
        raise ValueError("Each frame must take some time")
    means = dict(zip(STAGES, map(fmean, zip(*frames))))
    return {
        "stage_ms": means,
        "mean_ms": fmean(elapsed),
        "p95_ms": elapsed[ceil(len(frames) * 0.95) - 1],
        "fps": 1000 / fmean(elapsed),
    }


if __name__ == "__main__":
    result = frame_budget(EXAMPLE)
    for stage, ms in result["stage_ms"].items():
        print(f"{stage:12} {ms:6.2f} ms")
    print(f"Mean frame   {result['mean_ms']:6.2f} ms")
    print(f"P95 frame    {result['p95_ms']:6.2f} ms")
    print(f"Serial loop  {result['fps']:6.2f} fps")
