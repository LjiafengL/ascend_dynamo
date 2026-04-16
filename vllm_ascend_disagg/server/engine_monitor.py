# SPDX-License-Identifier: Apache-2.0
"""Engine monitor for vLLM Ascend Disaggregated Serving.

Aligns with Dynamo's VllmEngineMonitor design.
"""

import asyncio
import logging
import os
from typing import Any, Callable, Optional

logger = logging.getLogger(__name__)

HEALTH_CHECK_INTERVAL = 2.0
ENGINE_SHUTDOWN_TIMEOUT = 30.0

# Defensive imports
try:
    from vllm.v1.engine.async_llm import AsyncLLM
    from vllm.v1.engine.exceptions import EngineDeadError
except Exception:
    logger.warning("vllm AsyncLLM/EngineDeadError not available; using fallbacks")

    class AsyncLLM:  # type: ignore[no-redef]
        async def check_health(self) -> None:
            pass

        def shutdown(self) -> None:
            pass

        async def do_log_stats(self) -> None:
            pass

    class EngineDeadError(Exception):  # type: ignore[no-redef]
        pass


class EngineMonitor:
    """Monitors vLLM engine health and periodically flushes stats."""

    def __init__(
        self,
        engine_client: Any,
        node_id: str,
        on_engine_dead: Optional[Callable[[str], None]] = None,
        shutdown_event: Optional[asyncio.Event] = None,
    ):
        self.engine_client = engine_client
        self.node_id = node_id
        self.on_engine_dead = on_engine_dead
        self.shutdown_event = shutdown_event
        self._monitor_task: Optional[asyncio.Task] = None
        self._stats_task: Optional[asyncio.Task] = None

        self._monitor_task = asyncio.create_task(self._check_engine_health())
        self._stats_task = asyncio.create_task(self._periodic_log_stats())
        logger.info(
            "EngineMonitor initialized for %s and health check task started.",
            node_id,
        )

    def stop(self) -> None:
        """Cancel monitoring tasks."""
        if self._monitor_task is not None:
            self._monitor_task.cancel()
        if self._stats_task is not None:
            self._stats_task.cancel()

    async def _check_engine_health(self) -> None:
        """Continuously check engine health until shutdown or cancellation."""
        while True:
            try:
                if self.shutdown_event is not None and self.shutdown_event.is_set():
                    logger.info(
                        "EngineMonitor (%s): Shutdown event detected, stopping health monitoring.",
                        self.node_id,
                    )
                    break

                await self.engine_client.check_health()

                if self.shutdown_event is not None:
                    try:
                        await asyncio.wait_for(
                            self.shutdown_event.wait(),
                            timeout=HEALTH_CHECK_INTERVAL,
                        )
                        logger.info(
                            "EngineMonitor (%s): Shutdown event detected, stopping health monitoring.",
                            self.node_id,
                        )
                        break
                    except asyncio.TimeoutError:
                        pass
                else:
                    await asyncio.sleep(HEALTH_CHECK_INTERVAL)

            except EngineDeadError as e:
                logger.error(
                    "EngineMonitor (%s): vLLM AsyncLLM health check failed: %s",
                    self.node_id,
                    e,
                )
                if self.on_engine_dead is not None:
                    try:
                        self.on_engine_dead(self.node_id)
                    except Exception:
                        logger.exception(
                            "EngineMonitor (%s): on_engine_dead callback failed",
                            self.node_id,
                        )
                try:
                    self.engine_client.shutdown()
                except Exception as exc:
                    logger.warning(
                        "EngineMonitor (%s): Engine shutdown failed: %s",
                        self.node_id,
                        exc,
                    )
                break
            except asyncio.CancelledError:
                logger.debug(
                    "EngineMonitor (%s): Health check task cancelled.",
                    self.node_id,
                )
                break
            except Exception as e:
                logger.warning(
                    "EngineMonitor (%s): Health check exception: %s",
                    self.node_id,
                    e,
                )
                await asyncio.sleep(HEALTH_CHECK_INTERVAL)

    async def _periodic_log_stats(self) -> None:
        """Periodically flush vLLM engine stats."""
        try:
            interval = float(os.environ.get("VLLM_LOG_STATS_INTERVAL", "10.0"))
        except ValueError:
            logger.warning(
                "Invalid VLLM_LOG_STATS_INTERVAL value: %r, using default 10.0",
                os.environ.get("VLLM_LOG_STATS_INTERVAL"),
            )
            interval = 10.0

        if interval <= 0:
            return

        if not getattr(self.engine_client, "log_stats", True):
            return

        while True:
            try:
                if self.shutdown_event is not None and self.shutdown_event.is_set():
                    break

                if self.shutdown_event is not None:
                    try:
                        await asyncio.wait_for(
                            self.shutdown_event.wait(),
                            timeout=interval,
                        )
                        break
                    except asyncio.TimeoutError:
                        pass
                else:
                    await asyncio.sleep(interval)

                try:
                    await self.engine_client.do_log_stats()
                except Exception:
                    logger.debug(
                        "EngineMonitor (%s): do_log_stats not available or failed",
                        self.node_id,
                    )
            except asyncio.CancelledError:
                break
            except Exception:
                logger.debug(
                    "EngineMonitor (%s): Error in periodic stats logging",
                    self.node_id,
                    exc_info=True,
                )
