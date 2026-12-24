"""Rolling timings per stage, so the speed budget is measured and not believed."""

import threading
from collections import defaultdict, deque

import numpy as np


class Timings:
    def __init__(self, keep: int = 3000):
        self._lock = threading.Lock()
        self._ms = defaultdict(lambda: deque(maxlen=keep))

    def add(self, stage: str, ms: float):
        with self._lock:
            self._ms[stage].append(ms)

    def summary(self) -> str:
        with self._lock:
            stages = {k: np.array(v) for k, v in self._ms.items()}
        return "\n".join(
            f"{name:<8} p50 {np.percentile(ms, 50):6.1f} ms   p95 {np.percentile(ms, 95):6.1f} ms"
            f"   n {len(ms)}"
            for name, ms in stages.items()
        )
