"""Custom timer and batch progress tracker for optimization benchmarking."""

import time
from collections import defaultdict

import numpy as np


class Timer:
    """High-resolution timer for measuring optimization solve times."""

    def __init__(self, name: str = "Timer"):
        self.name = name
        self._start = None
        self._marks = []  # list of (label, elapsed_seconds)

    def start(self) -> "Timer":
        self._start = time.perf_counter()
        self._marks = []
        return self

    def mark(self, label: str = "") -> float:
        """Record a split / lap time; returns elapsed since start."""
        if self._start is None:
            return 0.0
        elapsed = time.perf_counter() - self._start
        self._marks.append((label, elapsed))
        return elapsed

    def stop(self) -> float:
        """Stop and return total elapsed seconds."""
        total = time.perf_counter() - self._start if self._start else 0.0
        self._start = None
        return total

    @property
    def total(self) -> float:
        if not self._marks:
            return 0.0
        return self._marks[-1][1]

    @property
    def splits(self) -> list:
        """Differences between consecutive marks."""
        if len(self._marks) < 2:
            return []
        return [self._marks[i][1] - self._marks[i - 1][1] for i in range(1, len(self._marks))]

    def summary(self) -> dict:
        if not self._marks:
            return {"total": 0.0, "n_marks": 0, "avg_split": 0.0}
        s = self.splits
        return {
            "total": self.total,
            "n_marks": len(self._marks),
            "avg_split": float(np.mean(s)) if s else 0.0,
            "min_split": float(np.min(s)) if s else 0.0,
            "max_split": float(np.max(s)) if s else 0.0,
        }


class BatchProgress:
    """Track per-method progress during batched problem solving."""

    def __init__(self, total_problems: int):
        self.total = total_problems
        self.solved: dict[str, int] = defaultdict(int)
        self.times: dict[str, list] = defaultdict(list)
        self.objs: dict[str, list] = defaultdict(list)
        self.violations: dict[str, list] = defaultdict(list)

    def record(self, method: str, elapsed: float, obj_val: float, violation: float):
        self.solved[method] += 1
        self.times[method].append(elapsed)
        self.objs[method].append(obj_val)
        self.violations[method].append(violation)

    def summary(self) -> dict:
        out = {}
        for m in self.solved:
            t = self.times[m]
            out[m] = {
                "solved": self.solved[m],
                "total_time": sum(t),
                "avg_time": float(np.mean(t)),
                "min_time": float(np.min(t)),
                "max_time": float(np.max(t)),
                "avg_obj": float(np.mean(self.objs[m])),
                "avg_violation": float(np.mean(self.violations[m])),
            }
        return out

    @property
    def counts(self) -> dict:
        return dict(self.solved)
