# SPDX-License-Identifier: Apache-2.0
"""Stat logger publisher for vLLM Ascend Disaggregated Serving.

Aligns with Dynamo's DynamoStatLoggerPublisher design.
"""

import logging
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Deque, Optional

from vllm_ascend_disagg.protocol.models import ForwardPassMetrics, NodeLoadInfo, NodeRole

logger = logging.getLogger(__name__)

# Defensive import of vLLM StatLoggerBase
try:
    from vllm.v1.metrics.loggers import StatLoggerBase
    from vllm.v1.metrics.stats import IterationStats, SchedulerStats
except Exception:
    logger.warning("vllm StatLoggerBase not available; using fallback base class")

    class StatLoggerBase:  # type: ignore[no-redef]
        """Fallback base when vllm is not installed."""

        def record(
            self,
            scheduler_stats: Any,
            iteration_stats: Optional[Any] = None,
            engine_idx: int = 0,
            *args: object,
            **kwargs: object,
        ) -> None:
            pass

        def init_publish(self) -> None:
            pass

        def log_engine_initialized(self) -> None:
            pass

    SchedulerStats = Any  # type: ignore[misc, no-redef]
    IterationStats = Any  # type: ignore[misc, no-redef]


_DEFAULT_WINDOW_SIZE = 100


@dataclass
class _WindowedStats:
    """Internal sliding window for per-iteration stats."""

    window_size: int = _DEFAULT_WINDOW_SIZE
    timestamps: Deque[float] = field(default_factory=lambda: deque(maxlen=_DEFAULT_WINDOW_SIZE))
    kv_cache_usages: Deque[float] = field(default_factory=lambda: deque(maxlen=_DEFAULT_WINDOW_SIZE))
    running_requests: Deque[int] = field(default_factory=lambda: deque(maxlen=_DEFAULT_WINDOW_SIZE))
    waiting_requests: Deque[int] = field(default_factory=lambda: deque(maxlen=_DEFAULT_WINDOW_SIZE))
    num_prompt_tokens: Deque[int] = field(default_factory=lambda: deque(maxlen=_DEFAULT_WINDOW_SIZE))
    num_generation_tokens: Deque[int] = field(default_factory=lambda: deque(maxlen=_DEFAULT_WINDOW_SIZE))

    def append(
        self,
        timestamp: float,
        kv_cache_usage: float,
        running: int,
        waiting: int,
        prompt_tokens: int,
        generation_tokens: int,
    ) -> None:
        self.timestamps.append(timestamp)
        self.kv_cache_usages.append(kv_cache_usage)
        self.running_requests.append(running)
        self.waiting_requests.append(waiting)
        self.num_prompt_tokens.append(prompt_tokens)
        self.num_generation_tokens.append(generation_tokens)

    @property
    def is_empty(self) -> bool:
        return len(self.timestamps) == 0

    def avg(self, deque_obj: Deque[float]) -> float:
        if not deque_obj:
            return 0.0
        return sum(deque_obj) / len(deque_obj)

    def avg_int(self, deque_obj: Deque[int]) -> float:
        if not deque_obj:
            return 0.0
        return sum(deque_obj) / len(deque_obj)


class AscendStatLoggerPublisher(StatLoggerBase):
    """Stats publisher that extracts metrics from vLLM scheduler/iteration stats.

    Mirrors Dynamo's DynamoStatLoggerPublisher but without NATS/runtime deps.
    """

    def __init__(
        self,
        node_id: str,
        role: NodeRole,
        max_concurrent_reqs: int = 256,
    ) -> None:
        self.node_id = node_id
        self.role = role
        self.max_concurrent_reqs = max_concurrent_reqs
        self._num_gpu_blocks: int = 1
        self._window = _WindowedStats()
        self._last_record_time: Optional[float] = None
        self._latest_fpm: Optional[ForwardPassMetrics] = None

    def set_num_gpu_blocks(self, num_blocks: int) -> None:
        """Set total GPU KV cache blocks (mirrors Dynamo pattern)."""
        self._num_gpu_blocks = max(num_blocks, 1)

    def record(
        self,
        scheduler_stats: SchedulerStats,
        iteration_stats: Optional[IterationStats] = None,
        engine_idx: int = 0,
        *args: object,
        **kwargs: object,
    ) -> None:
        """Called by vLLM after each scheduler step."""
        now = time.time()

        # Extract scheduler stats with defensive getattr
        kv_cache_usage = float(
            getattr(scheduler_stats, "gpu_cache_usage_perc", 0.0)
            or getattr(scheduler_stats, "kv_cache_usage", 0.0)
        )
        # Normalize to 0.0~1.0 if returned as percentage
        if kv_cache_usage > 1.0:
            kv_cache_usage = kv_cache_usage / 100.0

        running = int(getattr(scheduler_stats, "num_running_sys", 0) or 0)
        waiting = int(getattr(scheduler_stats, "num_waiting_sys", 0) or 0)

        # Extract iteration stats
        prompt_tokens = 0
        generation_tokens = 0
        if iteration_stats is not None:
            prompt_tokens = int(
                getattr(iteration_stats, "num_prompt_tokens", 0) or 0
            )
            generation_tokens = int(
                getattr(iteration_stats, "num_generation_tokens", 0) or 0
            )

        self._window.append(
            timestamp=now,
            kv_cache_usage=kv_cache_usage,
            running=running,
            waiting=waiting,
            prompt_tokens=prompt_tokens,
            generation_tokens=generation_tokens,
        )

        # Derive wall_time approximation from time delta between records
        wall_time_ms = 0.0
        if self._last_record_time is not None:
            wall_time_ms = (now - self._last_record_time) * 1000.0
        self._last_record_time = now

        # Build latest FPM snapshot
        active_decode_blocks = int(self._num_gpu_blocks * kv_cache_usage)
        self._latest_fpm = ForwardPassMetrics(
            scheduled_prefill_tokens=prompt_tokens,
            queued_prefill_tokens=waiting,  # approximation: waiting requests = queued prefill
            scheduled_decode_kv_tokens=generation_tokens,
            queued_decode_kv_tokens=active_decode_blocks,  # approximation for decode queue pressure
            wall_time_ms=wall_time_ms,
            timestamp=now,
        )

        logger.debug(
            "Stats recorded: kv_usage=%.4f, running=%d, waiting=%d, "
            "prompt_tokens=%d, generation_tokens=%d",
            kv_cache_usage,
            running,
            waiting,
            prompt_tokens,
            generation_tokens,
        )

    def init_publish(self) -> None:
        """Initial publish (called by vLLM on startup)."""
        logger.debug("AscendStatLoggerPublisher init_publish called")

    def log_engine_initialized(self) -> None:
        """Called when engine finishes initialization."""
        logger.debug("AscendStatLoggerPublisher log_engine_initialized called")

    def get_latest_load_info(self) -> NodeLoadInfo:
        """Return aggregated NodeLoadInfo from the sliding window."""
        if self._window.is_empty:
            return NodeLoadInfo(
                node_id=self.node_id,
                role=self.role,
                is_healthy=True,
                max_concurrent_reqs=self.max_concurrent_reqs,
            )

        kv_usage = self._window.avg(self._window.kv_cache_usages)
        used_blocks = int(self._num_gpu_blocks * kv_usage)

        return NodeLoadInfo(
            node_id=self.node_id,
            role=self.role,
            is_healthy=True,
            kv_cache_usage=kv_usage,
            gpu_cache_total_blocks=self._num_gpu_blocks,
            gpu_cache_used_blocks=used_blocks,
            waiting_requests=int(self._window.avg_int(self._window.waiting_requests)),
            running_requests=int(self._window.avg_int(self._window.running_requests)),
            max_concurrent_reqs=self.max_concurrent_reqs,
            avg_prefill_tokens=int(self._window.avg_int(self._window.num_prompt_tokens)),
            avg_decode_tokens=int(
                self._window.avg_int(self._window.num_generation_tokens)
            ),
            recent_fpm=self._latest_fpm,
            last_heartbeat=time.time(),
        )

    def get_latest_fpm(self) -> Optional[ForwardPassMetrics]:
        """Return the latest ForwardPassMetrics snapshot."""
        return self._latest_fpm
