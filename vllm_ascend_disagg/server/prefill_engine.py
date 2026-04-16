# SPDX-License-Identifier: Apache-2.0
"""Prefill engine wrapper for Ascend disaggregated serving"""

import asyncio
import logging
from typing import AsyncGenerator, Optional, Dict, Any
import uuid

from vllm import AsyncLLM
from vllm.config import VllmConfig
from vllm.engine.arg_utils import AsyncEngineArgs
from vllm.sampling_params import SamplingParams

from vllm_ascend_disagg.config import PrefillNodeConfig, KVTransferBackend
from vllm_ascend_disagg.protocol.models import NodeLoadInfo, NodeRole, ForwardPassMetrics
from vllm_ascend_disagg.server.stats_publisher import AscendStatLoggerPublisher
from vllm_ascend_disagg.server.engine_monitor import EngineMonitor

logger = logging.getLogger(__name__)


class PrefillEngineWrapper:
    """
    Wrapper for vLLM AsyncLLM configured for prefill-only mode.
    
    Key differences from standard vLLM:
    - Optimized for compute-bound prefill operations
    - Outputs KV cache metadata for transfer to decode nodes
    - May use larger batch sizes for better throughput
    """
    
    def __init__(
        self,
        node_config: PrefillNodeConfig,
        model: str,
        tensor_parallel_size: int = 1,
        pipeline_parallel_size: int = 1,
        dtype: str = "auto",
        trust_remote_code: bool = False,
    ):
        self.node_config = node_config
        self.model = model
        self.tensor_parallel_size = tensor_parallel_size
        
        # Create engine args optimized for prefill
        self.engine_args = AsyncEngineArgs(
            model=model,
            tensor_parallel_size=tensor_parallel_size,
            pipeline_parallel_size=pipeline_parallel_size,
            dtype=dtype,
            trust_remote_code=trust_remote_code,
            # Prefill-optimized settings
            max_num_batched_tokens=node_config.max_num_batched_tokens,
            max_num_seqs=node_config.max_batch_size,
            # Enable chunked prefill for long contexts
            enable_chunked_prefill=True,
            # Use V1 architecture
            use_v2=True,
        )
        
        self.engine: Optional[AsyncLLM] = None
        self._running = False
        self._publisher = AscendStatLoggerPublisher(
            node_id=self.node_config.node_id,
            role=NodeRole.PREFILL,
            max_concurrent_reqs=node_config.max_batch_size,
        )
        self._monitor: Optional[EngineMonitor] = None
        
    async def start(self):
        """Start prefill engine"""
        logger.info(f"Starting PrefillEngine on {self.node_config.node_id}")
        
        # Create vLLM engine
        vllm_config = self.engine_args.create_engine_config()
        
        # Configure for prefill mode if supported
        # Note: This requires vLLM modifications for true prefill-only mode
        
        self.engine = AsyncLLM.from_vllm_config(
            vllm_config=vllm_config,
            start_engine_loop=True,
        )
        
        # Inject stat logger (try multiple attachment points)
        await self._attach_stat_logger()
        
        # Discover total GPU blocks and inform publisher
        num_gpu_blocks = self._discover_num_gpu_blocks()
        self._publisher.set_num_gpu_blocks(num_gpu_blocks)
        logger.info(f"PrefillEngine {self.node_config.node_id}: num_gpu_blocks={num_gpu_blocks}")
        
        # Start engine monitor
        self._monitor = EngineMonitor(
            engine_client=self.engine,
            node_id=self.node_config.node_id,
            on_engine_dead=self._on_engine_dead,
        )
        
        self._running = True
        logger.info(f"PrefillEngine {self.node_config.node_id} started")
    
    async def stop(self):
        """Stop prefill engine"""
        self._running = False
        if self._monitor is not None:
            self._monitor.stop()
            self._monitor = None
        if self.engine:
            self.engine.shutdown()
            self.engine = None
        logger.info(f"PrefillEngine {self.node_config.node_id} stopped")
    
    def _attach_stat_logger(self) -> None:
        """Attach the stat logger to the vLLM engine."""
        try:
            # Method 1: direct attribute on AsyncLLM
            if hasattr(self.engine, "stat_loggers"):
                self.engine.stat_loggers = [self._publisher]  # type: ignore[index]
                logger.debug("Attached stat logger via engine.stat_loggers")
                return
            # Method 2: inner engine attribute
            inner_engine = getattr(self.engine, "engine", None)
            if inner_engine is not None and hasattr(inner_engine, "stat_loggers"):
                inner_engine.stat_loggers = [self._publisher]  # type: ignore[index]
                logger.debug("Attached stat logger via engine.engine.stat_loggers")
                return
            # Method 3: scheduler attribute
            scheduler = getattr(inner_engine, "scheduler", None)
            if scheduler is not None and hasattr(scheduler, "stat_loggers"):
                scheduler.stat_loggers = [self._publisher]  # type: ignore[index]
                logger.debug("Attached stat logger via scheduler.stat_loggers")
                return
            logger.warning("Could not find stat_loggers attachment point on vLLM engine")
        except Exception:
            logger.exception("Failed to attach stat logger")
    
    def _discover_num_gpu_blocks(self) -> int:
        """Discover total GPU KV cache blocks from the engine."""
        try:
            # Try various paths where cache config may live in vLLM 0.13.0
            inner_engine = getattr(self.engine, "engine", None)
            if inner_engine is not None:
                cache_config = getattr(inner_engine, "cache_config", None)
                if cache_config is not None:
                    num_blocks = getattr(cache_config, "num_gpu_blocks", None)
                    if num_blocks is not None:
                        return int(num_blocks)
            # Fallback: try model_executor path
            executor = getattr(inner_engine, "model_executor", None)
            if executor is not None:
                worker = getattr(executor, "parallel_worker_union_env", None) or getattr(executor, "driver_worker", None)
                if worker is not None:
                    cache_config = getattr(worker, "cache_config", None)
                    if cache_config is not None:
                        num_blocks = getattr(cache_config, "num_gpu_blocks", None)
                        if num_blocks is not None:
                            return int(num_blocks)
        except Exception:
            logger.exception("Failed to discover num_gpu_blocks")
        return 1
    
    def _on_engine_dead(self, node_id: str) -> None:
        """Callback when engine monitor detects engine death."""
        logger.error(f"PrefillEngine {node_id} marked dead by monitor")
        self._running = False
    
    async def prefill(
        self,
        request_id: str,
        prompt: str,
        sampling_params: SamplingParams,
    ) -> AsyncGenerator[Any, None]:
        """
        Execute prefill phase for a request.
        
        Yields:
            RequestOutput with prefill results and KV cache info
        """
        if not self.engine:
            raise RuntimeError("Engine not started")
        
        logger.debug(f"Starting prefill for {request_id}")
        
        # Generate with vLLM
        # The first output will be after prefill completes
        async for output in self.engine.generate(
            prompt=prompt,
            sampling_params=sampling_params,
            request_id=request_id,
        ):
            # Add prefill-specific metadata
            # In real implementation, this would include KV cache location info
            yield output
            
            # For disaggregated serving, we typically stop after prefill
            # The decode phase happens on a separate node
            if hasattr(output, 'prefill_completed') and output.prefill_completed:
                break
    
    async def get_load_info(self) -> NodeLoadInfo:
        """Get current load information for this node"""
        if not self.engine or not self._running:
            return NodeLoadInfo(
                node_id=self.node_config.node_id,
                role=NodeRole.PREFILL,
                is_healthy=False,
            )
        return self._publisher.get_latest_load_info()
    
    def get_fpm(self) -> Optional[ForwardPassMetrics]:
        """Get latest forward pass metrics for Planner."""
        return self._publisher.get_latest_fpm()
    
    async def prepare_kv_transfer(
        self,
        request_id: str,
        target_decode_node: str,
    ) -> Dict[str, Any]:
        """
        Prepare KV cache for transfer to decode node.
        
        Returns:
            KV transfer metadata including block IDs and location info
        """
        # This would:
        # 1. Pin KV cache blocks for transfer
        # 2. Create transfer descriptors
        # 3. Return metadata for transfer engine
        
        return {
            "request_id": request_id,
            "src_node": self.node_config.node_id,
            "dst_node": target_decode_node,
            "block_ids": [],  # To be filled
            "layer_names": [],  # To be filled
        }
    
    async def health_check(self) -> bool:
        """Check if engine is healthy"""
        if not self.engine:
            return False
        try:
            # Simple health check
            await self.engine.check_health()
            return True
        except Exception as e:
            logger.error(f"Health check failed: {e}")
            return False
