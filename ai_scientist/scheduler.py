import asyncio
import threading
import traceback
from concurrent.futures import ThreadPoolExecutor, Future
from dataclasses import dataclass, field, replace
from datetime import datetime
from enum import Enum
from queue import Queue, Empty
from threading import Event, Lock
from typing import Any, Callable, Dict, List, Optional, Tuple
from uuid import uuid4
from loguru import logger
import signal
import sys

from ai_scientist.config import settings
from ai_scientist.core.models import (
    CodeCandidate,
    CandidateStatus,
    EvaluationResult,
    IterationResult,
    SearchResult,
    SearchStatus,
    TaskConfig,
    TaskType
)
from ai_scientist.core.llm_engine import LLMEngine, get_llm_engine
from ai_scientist.core.tree_search import MCTS, BeamSearch, UCBSelection, GreedySelection
from ai_scientist.core.code_generator import CodeGenerator
from ai_scientist.core.evaluator import CandidateEvaluator, create_evaluator
from ai_scientist.core.sandbox import create_sandbox, CodeSandbox
from ai_scientist.tasks.time_series import get_benchmark_code as get_ts_benchmark
from ai_scientist.tasks.optimization import get_benchmark_code as get_opt_benchmark


class SearchAlgorithm(Enum):
    MCTS = "mcts"
    BEAM_SEARCH = "beam_search"
    GENETIC = "genetic"


class ExperimentPriority(Enum):
    LOW = 1
    NORMAL = 2
    HIGH = 3
    CRITICAL = 4


@dataclass(order=True)
class QueueItem:
    priority: ExperimentPriority
    exp_id: str = field(compare=False)
    submitted_at: datetime = field(default_factory=datetime.now, compare=False)


@dataclass
class ProgressState:
    current_iteration: int = 0
    total_iterations: int = 0
    candidates_generated: int = 0
    candidates_evaluated: int = 0
    candidates_failed: int = 0
    best_score: float = float('-inf')
    last_update: datetime = field(default_factory=datetime.now)
    current_phase: str = "initializing"
    current_candidate_id: Optional[str] = None


@dataclass
class Experiment:
    id: str
    task_config: TaskConfig
    search_algorithm: SearchAlgorithm
    status: SearchStatus
    created_at: datetime
    priority: ExperimentPriority = ExperimentPriority.NORMAL
    started_at: Optional[datetime] = None
    completed_at: Optional[datetime] = None
    search_result: Optional[SearchResult] = None
    error: Optional[str] = None
    error_traceback: Optional[str] = None
    iterations: List[IterationResult] = field(default_factory=list)
    progress: ProgressState = field(default_factory=ProgressState)
    metadata: Dict[str, Any] = field(default_factory=dict)
    retry_count: int = 0
    max_retries: int = 3


class ExperimentManager:
    def __init__(self, max_concurrent: int = 2, queue_size: int = 100):
        self.experiments: Dict[str, Experiment] = {}
        self._lock: Lock = Lock()
        
        self.max_concurrent: int = max_concurrent
        self._queue: Queue = Queue(maxsize=queue_size)
        
        self._stop_event: Event = Event()
        self._executor: Optional[ThreadPoolExecutor] = None
        self._running_futures: Dict[str, Future] = {}
        self._worker_thread: Optional[threading.Thread] = None
        
        self._iteration_callbacks: List[Callable] = []
        self._status_callbacks: List[Callable] = []
        
        self._experiment_events: Dict[str, Event] = {}
        
        logger.info(f"ExperimentManager initialized with max_concurrent={max_concurrent}")
    
    def start(self):
        if self._worker_thread and self._worker_thread.is_alive():
            logger.warning("ExperimentManager already running")
            return
        
        self._stop_event.clear()
        self._executor = ThreadPoolExecutor(
            max_workers=self.max_concurrent,
            thread_name_prefix="experiment-worker"
        )
        self._worker_thread = threading.Thread(
            target=self._queue_worker,
            daemon=True,
            name="experiment-queue-manager"
        )
        self._worker_thread.start()
        logger.info("ExperimentManager started")
    
    def stop(self, wait: bool = True):
        logger.info("ExperimentManager stopping...")
        self._stop_event.set()
        
        for exp_id, event in self._experiment_events.items():
            event.set()
        
        if self._executor:
            self._executor.shutdown(wait=wait, cancel_futures=not wait)
        
        if self._worker_thread and self._worker_thread.is_alive():
            self._worker_thread.join(timeout=5)
        
        logger.info("ExperimentManager stopped")
    
    def _queue_worker(self):
        while not self._stop_event.is_set():
            try:
                with self._lock:
                    active_count = len([
                        fid for fid, fut in self._running_futures.items()
                        if not fut.done()
                    ])
                
                if active_count < self.max_concurrent:
                    try:
                        item: QueueItem = self._queue.get(timeout=1.0)
                        self._submit_experiment(item.exp_id)
                    except Empty:
                        pass
                else:
                    self._stop_event.wait(timeout=0.5)
                    
            except Exception as e:
                logger.error(f"Queue worker error: {e}")
                self._stop_event.wait(timeout=1.0)
    
    def _submit_experiment(self, exp_id: str):
        with self._lock:
            experiment = self.experiments.get(exp_id)
            if not experiment:
                logger.warning(f"Experiment {exp_id} not found in queue")
                return
            
            if experiment.status != SearchStatus.PENDING:
                logger.warning(f"Experiment {exp_id} not in PENDING state: {experiment.status}")
                return
            
            stop_event = Event()
            self._experiment_events[exp_id] = stop_event
            
            future = self._executor.submit(
                self._run_experiment_wrapper,
                exp_id,
                stop_event
            )
            self._running_futures[exp_id] = future
            future.add_done_callback(lambda f: self._on_experiment_done(exp_id, f))
            
            logger.info(f"Experiment {exp_id} submitted to executor")
    
    def _run_experiment_wrapper(self, exp_id: str, stop_event: Event) -> Tuple[bool, Optional[str]]:
        from contextlib import contextmanager
        
        @contextmanager
        def experiment_context():
            try:
                yield
            except Exception as e:
                logger.error(f"Experiment {exp_id} context error: {e}")
        
        with experiment_context():
            experiment = self.experiments.get(exp_id)
            if not experiment:
                return False, "Experiment not found"
            
            with self._lock:
                experiment.status = SearchStatus.RUNNING
                experiment.started_at = datetime.now()
                experiment.progress.current_phase = "initializing"
            
            self._notify_status_change(exp_id, SearchStatus.RUNNING)
            logger.info(f"Starting experiment {exp_id}: {experiment.task_config.task_name}")
            
            try:
                return self._execute_experiment(experiment, stop_event)
            except Exception as e:
                tb = traceback.format_exc()
                logger.error(f"Experiment {exp_id} failed: {e}\n{tb}")
                
                with self._lock:
                    experiment.status = SearchStatus.FAILED
                    experiment.error = str(e)
                    experiment.error_traceback = tb
                    experiment.completed_at = datetime.now()
                
                self._notify_status_change(exp_id, SearchStatus.FAILED)
                return False, str(e)
    
    def _execute_experiment(self, experiment: Experiment, stop_event: Event) -> Tuple[bool, Optional[str]]:
        task_config = experiment.task_config
        task_type_str = task_config.task_type.value
        exp_id = experiment.id
        
        llm_engine: Optional[LLMEngine] = None
        sandbox: Optional[CodeSandbox] = None
        evaluator: Optional[CandidateEvaluator] = None
        code_generator: Optional[CodeGenerator] = None
        
        try:
            if stop_event.is_set():
                return self._handle_stop(experiment)
            
            experiment.progress.current_phase = "initializing_components"
            self._update_progress(exp_id)
            
            try:
                llm_engine = get_llm_engine()
            except Exception as e:
                return self._handle_initialization_error(experiment, "LLM engine", e)
            
            sandbox = create_sandbox(
                secure=True,
                timeout=settings.SANDBOX_TIMEOUT,
                max_memory_mb=settings.SANDBOX_MAX_MEMORY_MB
            )
            
            evaluator = create_evaluator(
                task_type=task_type_str,
                sandbox=sandbox,
                maximize=task_config.maximize,
                target_metric=task_config.target_metric
            )
            
            code_generator = CodeGenerator(
                llm_engine=llm_engine,
                task_type=task_type_str
            )
            
            root_candidate = CodeCandidate(
                code=task_config.benchmark_code,
                generation=0,
                mutation_type="original"
            )
            
            max_iterations = task_config.additional_params.get(
                "max_iterations", 
                settings.MAX_ITERATIONS
            )
            max_candidates = task_config.additional_params.get(
                "max_candidates_per_iteration", 
                settings.MAX_CANDIDATES_PER_ITERATION
            )
            
            experiment.progress.total_iterations = max_iterations
            self._update_progress(exp_id)
            
            def check_stop() -> bool:
                return stop_event.is_set() or self._stop_event.is_set()
            
            def generator_wrapper(candidate: CodeCandidate) -> List[CodeCandidate]:
                if check_stop():
                    return []
                
                experiment.progress.current_phase = "generating_variants"
                experiment.progress.current_candidate_id = candidate.id
                self._update_progress(exp_id)
                
                try:
                    variants = code_generator.generate_variants(
                        candidate,
                        num_variants=max_candidates
                    )
                    experiment.progress.candidates_generated += len(variants)
                    return variants
                except Exception as e:
                    logger.warning(f"Variant generation failed: {e}")
                    return []
            
            def evaluator_wrapper(candidate: CodeCandidate) -> EvaluationResult:
                if check_stop():
                    return EvaluationResult(
                        score=float('-inf'),
                        error="Execution stopped by user",
                        execution_time=0.0
                    )
                
                experiment.progress.current_phase = "evaluating_candidate"
                experiment.progress.current_candidate_id = candidate.id
                self._update_progress(exp_id)
                
                try:
                    result = evaluator.evaluate(candidate)
                    if result.score == float('-inf'):
                        experiment.progress.candidates_failed += 1
                    else:
                        experiment.progress.candidates_evaluated += 1
                    return result
                except Exception as e:
                    logger.warning(f"Candidate evaluation failed: {e}")
                    experiment.progress.candidates_failed += 1
                    return EvaluationResult(
                        score=float('-inf'),
                        error=str(e),
                        execution_time=0.0
                    )
            
            def on_iteration(iter_result: IterationResult):
                if check_stop():
                    return
                
                experiment.progress.current_iteration = iter_result.iteration
                if iter_result.best_score > experiment.progress.best_score:
                    experiment.progress.best_score = iter_result.best_score
                experiment.progress.current_phase = "iteration_complete"
                
                with self._lock:
                    experiment.iterations.append(iter_result)
                
                self._update_progress(exp_id)
                self._notify_iteration(exp_id, iter_result)
            
            if check_stop():
                return self._handle_stop(experiment)
            
            experiment.progress.current_phase = "running_search"
            self._update_progress(exp_id)
            
            if experiment.search_algorithm == SearchAlgorithm.MCTS:
                search = MCTS(
                    max_iterations=max_iterations,
                    max_candidates_per_iteration=max_candidates
                )
            elif experiment.search_algorithm == SearchAlgorithm.BEAM_SEARCH:
                search = BeamSearch(
                    beam_width=max_candidates,
                    max_iterations=max_iterations
                )
            else:
                search = MCTS(
                    max_iterations=max_iterations,
                    max_candidates_per_iteration=max_candidates
                )
            
            search.setup(
                task_config=task_config,
                generator=generator_wrapper,
                evaluator=evaluator_wrapper
            )
            
            result = search.run(root_candidate, on_iteration=on_iteration)
            
            if check_stop():
                return self._handle_stop(experiment)
            
            with self._lock:
                experiment.search_result = result
                experiment.status = SearchStatus.COMPLETED
                experiment.completed_at = datetime.now()
                experiment.progress.current_phase = "completed"
            
            self._notify_status_change(exp_id, SearchStatus.COMPLETED)
            
            logger.info(f"Experiment {exp_id} completed successfully")
            logger.info(f"  - Total iterations: {len(experiment.iterations)}")
            logger.info(f"  - Candidates generated: {experiment.progress.candidates_generated}")
            logger.info(f"  - Candidates evaluated: {experiment.progress.candidates_evaluated}")
            logger.info(f"  - Candidates failed: {experiment.progress.candidates_failed}")
            
            if result.best_candidate and result.best_candidate.evaluation:
                logger.info(f"  - Best score: {result.best_candidate.evaluation.score}")
            
            return True, None
            
        except Exception as e:
            tb = traceback.format_exc()
            logger.error(f"Experiment execution error: {e}\n{tb}")
            
            with self._lock:
                experiment.status = SearchStatus.FAILED
                experiment.error = str(e)
                experiment.error_traceback = tb
                experiment.completed_at = datetime.now()
                experiment.progress.current_phase = "failed"
            
            self._notify_status_change(exp_id, SearchStatus.FAILED)
            return False, str(e)
            
        finally:
            if evaluator:
                try:
                    evaluator.cleanup()
                except Exception as e:
                    logger.warning(f"Evaluator cleanup error: {e}")
            
            if exp_id in self._experiment_events:
                del self._experiment_events[exp_id]
    
    def _handle_stop(self, experiment: Experiment) -> Tuple[bool, str]:
        with self._lock:
            experiment.status = SearchStatus.FAILED
            experiment.error = "Stopped by user"
            experiment.completed_at = datetime.now()
            experiment.progress.current_phase = "stopped"
        
        self._notify_status_change(experiment.id, SearchStatus.FAILED)
        logger.info(f"Experiment {experiment.id} stopped by user")
        return False, "Stopped by user"
    
    def _handle_initialization_error(self, experiment: Experiment, component: str, error: Exception) -> Tuple[bool, str]:
        msg = f"Failed to initialize {component}: {error}"
        tb = traceback.format_exc()
        
        with self._lock:
            experiment.status = SearchStatus.FAILED
            experiment.error = msg
            experiment.error_traceback = tb
            experiment.completed_at = datetime.now()
        
        self._notify_status_change(experiment.id, SearchStatus.FAILED)
        logger.error(f"Experiment {experiment.id} initialization error: {msg}")
        return False, msg
    
    def _on_experiment_done(self, exp_id: str, future: Future):
        try:
            with self._lock:
                if exp_id in self._running_futures:
                    del self._running_futures[exp_id]
            
            if future.exception():
                logger.error(f"Experiment {exp_id} future exception: {future.exception()}")
                
        except Exception as e:
            logger.error(f"Error in done callback: {e}")
    
    def submit_experiment(self, experiment: Experiment) -> bool:
        try:
            item = QueueItem(
                priority=experiment.priority,
                exp_id=experiment.id
            )
            self._queue.put(item, block=False)
            logger.info(f"Experiment {experiment.id} queued with priority {experiment.priority.name}")
            return True
        except Exception as e:
            logger.error(f"Failed to queue experiment {experiment.id}: {e}")
            return False
    
    def stop_experiment(self, exp_id: str) -> bool:
        with self._lock:
            experiment = self.experiments.get(exp_id)
            if not experiment:
                logger.warning(f"Experiment {exp_id} not found")
                return False
            
            if experiment.status not in [SearchStatus.RUNNING, SearchStatus.PENDING]:
                logger.warning(f"Experiment {exp_id} is not running or pending: {experiment.status}")
                return False
            
            if exp_id in self._experiment_events:
                self._experiment_events[exp_id].set()
            
            experiment.status = SearchStatus.FAILED
            experiment.error = "Stopped by user"
            experiment.completed_at = datetime.now()
            
            logger.info(f"Experiment {exp_id} stop requested")
            return True
    
    def add_iteration_callback(self, callback: Callable[[str, IterationResult], None]):
        self._iteration_callbacks.append(callback)
        logger.debug(f"Added iteration callback (total: {len(self._iteration_callbacks)})")
    
    def add_status_callback(self, callback: Callable[[str, SearchStatus], None]):
        self._status_callbacks.append(callback)
        logger.debug(f"Added status callback (total: {len(self._status_callbacks)})")
    
    def _notify_iteration(self, exp_id: str, iter_result: IterationResult):
        for callback in self._iteration_callbacks:
            try:
                callback(exp_id, iter_result)
            except Exception as e:
                logger.warning(f"Iteration callback error: {e}")
    
    def _notify_status_change(self, exp_id: str, status: SearchStatus):
        for callback in self._status_callbacks:
            try:
                callback(exp_id, status)
            except Exception as e:
                logger.warning(f"Status callback error: {e}")
    
    def _update_progress(self, exp_id: str):
        experiment = self.experiments.get(exp_id)
        if experiment:
            experiment.progress.last_update = datetime.now()
    
    def create_experiment(self,
                          task_type: str,
                          task_name: str,
                          benchmark_code: Optional[str] = None,
                          benchmark_type: Optional[str] = None,
                          search_algorithm: str = "mcts",
                          max_iterations: int = 100,
                          max_candidates_per_iteration: int = 5,
                          maximize: bool = True,
                          target_metric: str = "score",
                          priority: str = "normal") -> str:
        
        if benchmark_code is None:
            if task_type == TaskType.TIME_SERIES.value:
                benchmark_code = get_ts_benchmark(benchmark_type or "moving_average")
            else:
                benchmark_code = get_opt_benchmark(benchmark_type or "tsp")
        
        try:
            priority_enum = ExperimentPriority[priority.upper()]
        except KeyError:
            priority_enum = ExperimentPriority.NORMAL
        
        task_config = TaskConfig(
            task_type=TaskType(task_type),
            task_name=task_name,
            benchmark_code=benchmark_code,
            target_metric=target_metric,
            maximize=maximize,
            additional_params={
                "benchmark_type": benchmark_type,
                "max_iterations": max_iterations,
                "max_candidates_per_iteration": max_candidates_per_iteration
            }
        )
        
        exp_id = str(uuid4())[:8]
        experiment = Experiment(
            id=exp_id,
            task_config=task_config,
            search_algorithm=SearchAlgorithm(search_algorithm),
            status=SearchStatus.PENDING,
            created_at=datetime.now(),
            priority=priority_enum,
            progress=ProgressState(total_iterations=max_iterations)
        )
        
        with self._lock:
            self.experiments[exp_id] = experiment
        
        logger.info(f"Created experiment {exp_id}: {task_name} ({task_type})")
        logger.info(f"  - Search algorithm: {search_algorithm}")
        logger.info(f"  - Max iterations: {max_iterations}")
        logger.info(f"  - Candidates per iteration: {max_candidates_per_iteration}")
        logger.info(f"  - Priority: {priority_enum.name}")
        
        return exp_id
    
    def get_experiment(self, exp_id: str) -> Optional[Experiment]:
        return self.experiments.get(exp_id)
    
    def list_experiments(self) -> List[Dict[str, Any]]:
        result = []
        with self._lock:
            for exp in self.experiments.values():
                best_score = None
                if exp.search_result and exp.search_result.best_candidate:
                    if exp.search_result.best_candidate.evaluation:
                        best_score = exp.search_result.best_candidate.evaluation.score
                
                result.append({
                    "id": exp.id,
                    "task_name": exp.task_config.task_name,
                    "task_type": exp.task_config.task_type.value,
                    "status": exp.status.value,
                    "priority": exp.priority.name,
                    "created_at": exp.created_at.isoformat(),
                    "started_at": exp.started_at.isoformat() if exp.started_at else None,
                    "completed_at": exp.completed_at.isoformat() if exp.completed_at else None,
                    "iteration_count": len(exp.iterations),
                    "current_iteration": exp.progress.current_iteration,
                    "total_iterations": exp.progress.total_iterations,
                    "current_phase": exp.progress.current_phase,
                    "best_score": best_score,
                    "error": exp.error
                })
        
        return sorted(result, key=lambda x: x["created_at"], reverse=True)
    
    def get_progress(self, exp_id: str) -> Optional[Dict[str, Any]]:
        experiment = self.experiments.get(exp_id)
        if not experiment:
            return None
        
        progress = experiment.progress
        return {
            "experiment_id": exp_id,
            "status": experiment.status.value,
            "current_iteration": progress.current_iteration,
            "total_iterations": progress.total_iterations,
            "progress_percent": (
                (progress.current_iteration / progress.total_iterations * 100)
                if progress.total_iterations > 0 else 0
            ),
            "candidates_generated": progress.candidates_generated,
            "candidates_evaluated": progress.candidates_evaluated,
            "candidates_failed": progress.candidates_failed,
            "best_score": progress.best_score if progress.best_score != float('-inf') else None,
            "current_phase": progress.current_phase,
            "current_candidate_id": progress.current_candidate_id,
            "last_update": progress.last_update.isoformat()
        }
    
    def get_iteration_history(self, exp_id: str) -> List[Dict[str, Any]]:
        experiment = self.experiments.get(exp_id)
        if not experiment:
            return []
        
        return [
            {
                "iteration": ir.iteration,
                "candidates_generated": ir.candidates_generated,
                "candidates_evaluated": ir.candidates_evaluated,
                "best_score": ir.best_score,
                "average_score": ir.average_score,
                "improvements": ir.improvements,
                "timestamp": ir.timestamp.isoformat()
            }
            for ir in experiment.iterations
        ]
    
    def get_best_candidate(self, exp_id: str) -> Optional[CodeCandidate]:
        experiment = self.experiments.get(exp_id)
        if experiment and experiment.search_result:
            return experiment.search_result.best_candidate
        return None


_manager_instance: Optional[ExperimentManager] = None
_manager_lock: Lock = Lock()


def get_manager(max_concurrent: int = 2) -> ExperimentManager:
    global _manager_instance
    with _manager_lock:
        if _manager_instance is None:
            _manager_instance = ExperimentManager(max_concurrent=max_concurrent)
            _manager_instance.start()
        return _manager_instance


def shutdown_manager():
    global _manager_instance
    with _manager_lock:
        if _manager_instance:
            _manager_instance.stop()
            _manager_instance = None


def signal_handler(signum, frame):
    logger.info(f"Received signal {signum}, shutting down...")
    shutdown_manager()
    sys.exit(0)


signal.signal(signal.SIGINT, signal_handler)
signal.signal(signal.SIGTERM, signal_handler)
