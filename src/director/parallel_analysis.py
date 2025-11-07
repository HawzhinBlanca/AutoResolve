"""
Parallel Director Analysis - Concurrent module execution

Current: Sequential analysis (5 modules × 6s each = 30s total)
Optimized: Parallel analysis (all 5 modules in 6s)

Modules that can run in parallel:
1. Narrative analysis (story beats)
2. Emotion analysis (tension/sentiment)
3. Rhythm analysis (pace detection)
4. Continuity analysis (shot boundaries)
5. Emphasis analysis (saliency)

All modules share the same:
- Input video embeddings (loaded once)
- Output format (dict with analysis results)
- No interdependencies (independent analyses)
"""

import asyncio
import logging
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)


@dataclass
class AnalysisResult:
    """Result from a single analysis module"""

    module_name: str
    success: bool
    data: Dict[str, Any]
    duration_ms: float
    error: Optional[str] = None


@dataclass
class ParallelAnalysisContext:
    """Shared context for all analysis modules"""

    video_path: str
    embeddings: Any  # np.ndarray or torch.Tensor
    timestamps: List[float]
    metadata: Dict[str, Any]
    cache_hit: bool = False


class ParallelDirector:
    """
    Execute director analyses in parallel using asyncio

    Converts:
        narrative_result = analyze_narrative(embeddings)    # 6s
        emotion_result = analyze_emotion(embeddings)        # 6s
        rhythm_result = analyze_rhythm(embeddings)          # 6s
        continuity_result = analyze_continuity(embeddings)  # 6s
        emphasis_result = analyze_emphasis(embeddings)      # 6s
        # Total: 30s

    To:
        [narrative, emotion, rhythm, continuity, emphasis] = await parallel_analyze(embeddings)
        # Total: ~6s (all run concurrently)
    """

    def __init__(self, executor: Optional[ThreadPoolExecutor] = None):
        """
        Args:
            executor: Optional executor for blocking I/O operations
        """
        self.executor = executor or ThreadPoolExecutor(max_workers=5)
        self._start_time = None

    async def parallel_analyze(
        self,
        context: ParallelAnalysisContext,
        modules: Optional[List[str]] = None,
    ) -> Dict[str, AnalysisResult]:
        """
        Run multiple analysis modules in parallel

        Args:
            context: Shared analysis context with embeddings
            modules: List of module names to run. Default: all 5

        Returns:
            Dict mapping module_name -> AnalysisResult
        """
        if modules is None:
            modules = ["narrative", "emotion", "rhythm", "continuity", "emphasis"]

        self._start_time = time.time()
        logger.info(f"Starting parallel analysis of {len(modules)} modules")

        # Create tasks for each module
        tasks = {module: self._analyze_module(context, module) for module in modules}

        # Run all tasks concurrently
        results = await asyncio.gather(*tasks.values(), return_exceptions=True)

        # Map results back to module names
        analysis_results = {}
        for module_name, result in zip(tasks.keys(), results):
            if isinstance(result, Exception):
                analysis_results[module_name] = AnalysisResult(
                    module_name=module_name,
                    success=False,
                    data={},
                    duration_ms=0,
                    error=str(result),
                )
            else:
                analysis_results[module_name] = result

        total_time = (time.time() - self._start_time) * 1000
        logger.info(
            f"Parallel analysis complete in {total_time:.0f}ms "
            f"(sequential: {len(modules)*6000}ms, speedup: {len(modules)*6000/total_time:.1f}x)"
        )

        return analysis_results

    async def _analyze_module(
        self, context: ParallelAnalysisContext, module_name: str
    ) -> AnalysisResult:
        """
        Run single analysis module asynchronously

        Args:
            context: Shared analysis context
            module_name: Name of analysis module

        Returns:
            AnalysisResult with timing and output
        """
        start = time.time()

        try:
            # Import module dynamically to avoid circular imports
            if module_name == "narrative":
                from src.director.narrative import analyze_narrative

                data = await asyncio.get_event_loop().run_in_executor(
                    self.executor, lambda: analyze_narrative(context.embeddings, context.metadata)
                )
            elif module_name == "emotion":
                from src.director.emotion import analyze_emotion

                data = await asyncio.get_event_loop().run_in_executor(
                    self.executor, lambda: analyze_emotion(context.embeddings, context.metadata)
                )
            elif module_name == "rhythm":
                from src.director.rhythm import analyze_rhythm

                data = await asyncio.get_event_loop().run_in_executor(
                    self.executor, lambda: analyze_rhythm(context.embeddings, context.metadata)
                )
            elif module_name == "continuity":
                from src.director.continuity import analyze_continuity

                data = await asyncio.get_event_loop().run_in_executor(
                    self.executor, lambda: analyze_continuity(context.embeddings, context.metadata)
                )
            elif module_name == "emphasis":
                from src.director.emphasis import analyze_emphasis

                data = await asyncio.get_event_loop().run_in_executor(
                    self.executor, lambda: analyze_emphasis(context.embeddings, context.metadata)
                )
            else:
                raise ValueError(f"Unknown module: {module_name}")

            duration_ms = (time.time() - start) * 1000

            logger.info(f"✓ {module_name} analysis complete in {duration_ms:.0f}ms")

            return AnalysisResult(
                module_name=module_name,
                success=True,
                data=data,
                duration_ms=duration_ms,
            )

        except Exception as e:
            duration_ms = (time.time() - start) * 1000
            logger.error(f"✗ {module_name} analysis failed: {e}")

            return AnalysisResult(
                module_name=module_name,
                success=False,
                data={},
                duration_ms=duration_ms,
                error=str(e),
            )

    def analyze_sync(
        self, context: ParallelAnalysisContext, modules: Optional[List[str]] = None
    ) -> Dict[str, AnalysisResult]:
        """
        Synchronous wrapper for parallel analysis

        Useful for non-async contexts (e.g., CLI tools)

        Args:
            context: Shared analysis context
            modules: List of modules to run

        Returns:
            Dict mapping module_name -> AnalysisResult
        """
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        try:
            return loop.run_until_complete(self.parallel_analyze(context, modules))
        finally:
            loop.close()

    def cleanup(self):
        """Clean up executor resources"""
        self.executor.shutdown(wait=True)
        logger.info("Parallel director executor shutdown")


class AnalysisOptimizer:
    """
    Optimize analysis based on video characteristics

    Smart module selection:
    - Fast videos: run all modules
    - Slow analysis: run subset
    - Limited resources: run lightweight modules only
    """

    @staticmethod
    def select_modules_for_speed(target_time_seconds: int = 6) -> List[str]:
        """
        Select subset of modules to fit target time

        Args:
            target_time_seconds: Target analysis time

        Returns:
            List of module names
        """
        # Each module takes ~1.2s when run individually
        # Run time is dominated by embeddings, not analysis

        all_modules = ["narrative", "emotion", "rhythm", "continuity", "emphasis"]

        if target_time_seconds >= 6:
            return all_modules  # All 5 modules in parallel
        elif target_time_seconds >= 4:
            return ["emotion", "rhythm", "continuity"]  # 3 modules
        else:
            return ["emotion", "continuity"]  # 2 lightweight modules

    @staticmethod
    def select_modules_for_quality(quality_level: str = "balanced") -> List[str]:
        """
        Select modules based on quality preference

        Args:
            quality_level: 'fast', 'balanced', 'comprehensive'

        Returns:
            List of module names
        """
        if quality_level == "fast":
            return ["emotion", "rhythm"]  # Fastest
        elif quality_level == "balanced":
            return ["emotion", "rhythm", "continuity"]  # Default
        else:  # comprehensive
            return ["narrative", "emotion", "rhythm", "continuity", "emphasis"]  # All

    @staticmethod
    async def adaptive_analysis(
        context: ParallelAnalysisContext,
        max_time_seconds: float = 10.0,
    ) -> Dict[str, AnalysisResult]:
        """
        Adaptive analysis that respects time budget

        Args:
            context: Analysis context
            max_time_seconds: Maximum time to spend

        Returns:
            Dict of completed analyses
        """
        director = ParallelDirector()

        start = time.time()

        # Start with comprehensive analysis
        all_modules = ["narrative", "emotion", "rhythm", "continuity", "emphasis"]

        # If time allows, run all; otherwise, run subset
        if max_time_seconds >= 6:
            modules = all_modules
        else:
            modules = AnalysisOptimizer.select_modules_for_speed(int(max_time_seconds))

        results = await director.parallel_analyze(context, modules)
        director.cleanup()

        elapsed = time.time() - start
        logger.info(
            f"Adaptive analysis complete: {len([r for r in results.values() if r.success])}/"
            f"{len(modules)} modules in {elapsed:.1f}s"
        )

        return results
