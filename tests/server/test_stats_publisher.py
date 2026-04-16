# SPDX-License-Identifier: Apache-2.0
"""Tests for AscendStatLoggerPublisher."""

import time
from types import SimpleNamespace

import pytest

from vllm_ascend_disagg.protocol.models import NodeRole
from vllm_ascend_disagg.server.stats_publisher import AscendStatLoggerPublisher


class TestAscendStatLoggerPublisher:
    def test_record_and_latest_load_info(self):
        pub = AscendStatLoggerPublisher(
            node_id="prefill-0", role=NodeRole.PREFILL, max_concurrent_reqs=32
        )
        pub.set_num_gpu_blocks(100)

        # Simulate scheduler/iteration stats
        scheduler_stats = SimpleNamespace(
            gpu_cache_usage_perc=0.15,
            num_running_sys=4,
            num_waiting_sys=2,
        )
        iteration_stats = SimpleNamespace(
            num_prompt_tokens=128,
            num_generation_tokens=8,
        )

        pub.record(scheduler_stats, iteration_stats, engine_idx=0)

        info = pub.get_latest_load_info()
        assert info.node_id == "prefill-0"
        assert info.role == NodeRole.PREFILL
        assert info.is_healthy is True
        assert info.kv_cache_usage == pytest.approx(0.15)
        assert info.gpu_cache_total_blocks == 100
        assert info.gpu_cache_used_blocks == 15
        assert info.running_requests == 4
        assert info.waiting_requests == 2
        assert info.avg_prefill_tokens == 128
        assert info.avg_decode_tokens == 8
        assert info.max_concurrent_reqs == 32

    def test_sliding_window_averaging(self):
        pub = AscendStatLoggerPublisher(
            node_id="decode-0", role=NodeRole.DECODE
        )
        pub.set_num_gpu_blocks(200)

        for i in range(10):
            scheduler_stats = SimpleNamespace(
                kv_cache_usage=(i + 1) * 0.05,
                num_running_sys=i,
                num_waiting_sys=i * 2,
            )
            iteration_stats = SimpleNamespace(
                num_prompt_tokens=i * 10,
                num_generation_tokens=i * 2,
            )
            pub.record(scheduler_stats, iteration_stats)

        info = pub.get_latest_load_info()
        # Average of 0.05, 0.10, ..., 0.50 = 0.275
        assert info.kv_cache_usage == pytest.approx(0.275, abs=1e-6)
        assert info.running_requests == pytest.approx(4.5, abs=1e-6)
        assert info.waiting_requests == pytest.approx(9.0, abs=1e-6)
        assert info.avg_prefill_tokens == pytest.approx(45.0, abs=1e-6)
        assert info.avg_decode_tokens == pytest.approx(9.0, abs=1e-6)
        assert info.gpu_cache_used_blocks == 55  # 200 * 0.275

    def test_empty_window_returns_defaults(self):
        pub = AscendStatLoggerPublisher(
            node_id="prefill-0", role=NodeRole.PREFILL
        )
        info = pub.get_latest_load_info()
        assert info.node_id == "prefill-0"
        assert info.kv_cache_usage == 0.0
        assert info.running_requests == 0
        assert info.waiting_requests == 0

    def test_latest_fpm(self):
        pub = AscendStatLoggerPublisher(
            node_id="prefill-0", role=NodeRole.PREFILL
        )
        pub.set_num_gpu_blocks(50)

        scheduler_stats = SimpleNamespace(
            gpu_cache_usage_perc=0.20,
            num_running_sys=2,
            num_waiting_sys=1,
        )
        iteration_stats = SimpleNamespace(
            num_prompt_tokens=64,
            num_generation_tokens=4,
        )

        before = time.time()
        pub.record(scheduler_stats, iteration_stats)
        after = time.time()

        fpm = pub.get_latest_fpm()
        assert fpm is not None
        assert fpm.scheduled_prefill_tokens == 64
        assert fpm.scheduled_decode_kv_tokens == 4
        assert fpm.queued_prefill_tokens == 1
        assert fpm.queued_decode_kv_tokens == 10  # 50 * 0.20
        assert before <= fpm.timestamp <= after
