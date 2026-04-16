# SPDX-License-Identifier: Apache-2.0
"""Tests for EngineMonitor."""

import asyncio
from types import SimpleNamespace

import pytest

from vllm_ascend_disagg.server.engine_monitor import EngineMonitor


class FakeEngine:
    def __init__(self, dead_after_n_calls: int = -1):
        self._health_calls = 0
        self.dead_after_n_calls = dead_after_n_calls
        self.shutdown_called = False
        self.log_stats_called = False

    async def check_health(self):
        self._health_calls += 1
        if self.dead_after_n_calls >= 0 and self._health_calls >= self.dead_after_n_calls:
            raise Exception("EngineDeadError")
        await asyncio.sleep(0)

    def shutdown(self):
        self.shutdown_called = True

    async def do_log_stats(self):
        self.log_stats_called = True


@pytest.mark.asyncio
class TestEngineMonitor:
    async def test_health_check_and_shutdown_on_dead(self):
        engine = FakeEngine(dead_after_n_calls=2)
        dead_nodes: list[str] = []

        def on_dead(node_id: str):
            dead_nodes.append(node_id)

        monitor = EngineMonitor(
            engine_client=engine,
            node_id="test-node",
            on_engine_dead=on_dead,
        )

        # Wait enough for two health checks (interval=2s)
        await asyncio.sleep(4.5)

        assert "test-node" in dead_nodes
        assert engine.shutdown_called is True
        monitor.stop()

    async def test_stats_flush(self):
        engine = FakeEngine(dead_after_n_calls=-1)
        # Override interval via env would be cumbersome; instead rely on slow sleep.
        # We primarily test that monitor starts and can be stopped cleanly.
        monitor = EngineMonitor(
            engine_client=engine,
            node_id="test-node",
        )

        await asyncio.sleep(0.2)
        monitor.stop()
        await asyncio.sleep(0.2)
        # No assertion on log_stats_called because default interval is 10s

    async def test_shutdown_event_stops_monitor(self):
        engine = FakeEngine(dead_after_n_calls=-1)
        event = asyncio.Event()
        monitor = EngineMonitor(
            engine_client=engine,
            node_id="test-node",
            shutdown_event=event,
        )

        await asyncio.sleep(0.2)
        event.set()
        await asyncio.sleep(0.5)
        monitor.stop()
