import asyncio
from datetime import datetime
from typing import Any, Callable, Dict, List, Optional, Tuple
from loguru import logger
from dataclasses import dataclass, field
from enum import Enum
from uuid import uuid4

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
from ai_scientist.core.tree_search import MCTS, BeamSearch, UCBSelection
from ai_scientist.core.code_generator import CodeGenerator
from ai_scientist.core.evaluator import CandidateEvaluator, create_evaluator
from ai_scientist.core.sandbox import create_sandbox
from ai_scientist.tasks.time_series import get_benchmark_code as get_ts_benchmark
from ai_scientist.tasks.optimization import get_benchmark_code as get_opt_benchmark


class SearchAlgorithm(Enum):
    MCTS = "mcts"
    BEAM_SEARCH = "beam_search"


@dataclass
class Experiment:
    id: str
    task_config: TaskConfig
    search_algorithm: SearchAlgorithm
    status: SearchStatus
    created_at: datetime
    started_at: Optional[datetime] = None
    completed_at: Optional[datetime] = None
    search_result: Optional[SearchResult] = None
    error: Optional[str] = None
    iterations: List[IterationResult] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)


class AIScientistScheduler:
    def __init__(self):
        self.experiments: Dict[str, Experiment] = {}
        self.active_experiment_id: Optional[str] = None
        self._is_running = False
        self._iteration_callbacks: List[Callable] = []
    
    def create_experiment(self,
                          task_type: str,
                          task_name: str,
                          benchmark_code: Optional[str] = None,
                          benchmark_type: Optional[str] = None,
                          search_algorithm: str = "mcts",
                          max_iterations: int = 100,
                          max_candidates_per_iteration: int = 5,
                          maximize: bool = True,
                          target_metric: str = "score") -> str:
        if benchmark_code is None:
            if task_type == TaskType.TIME_SERIES.value:
                benchmark_code = get_ts_benchmark(benchmark_type or "moving_average")
            else:
                benchmark_code = get_opt_benchmark(benchmark_type or "tsp")
        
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
            created_at=datetime.now()
        )
        
        self.experiments[exp_id] = experiment
        logger.info(f"Created experiment {exp_id}: {task_name} ({task_type})")
        
        return exp_id
    
    def get_experiment(self, exp_id: str) -> Optional[Experiment]:
        return self.experiments.get(exp_id)
    
    def list_experiments(self) -> List[Dict[str, Any]]:
        return [
            {
                "id": exp.id,
                "task_name": exp.task_config.task_name,
                "task_type": exp.task_config.task_type.value,
                "status": exp.status.value,
                "created_at": exp.created_at.isoformat(),
                "started_at": exp.started_at.isoformat() if exp.started_at else None,
                "completed_at": exp.completed_at.isoformat() if exp.completed_at else None,
                "iteration_count": len(exp.iterations),
                "best_score": (
                    exp.search_result.best_candidate.evaluation.score
                    if exp.search_result and exp.search_result.best_candidate and exp.search_result.best_candidate.evaluation
                    else None
                )
            }
            for exp in self.experiments.values()
        ]
    
    def add_iteration_callback(self, callback: Callable[[str, IterationResult], None]):
        self._iteration_callbacks.append(callback)
    
    def run_experiment(self, exp_id: str) -> Experiment:
        experiment = self.experiments.get(exp_id)
        if not experiment:
            raise ValueError(f"Experiment {exp_id} not found")
        
        if experiment.status == SearchStatus.RUNNING:
            raise ValueError(f"Experiment {exp_id} is already running")
        
        self.active_experiment_id = exp_id
        experiment.status = SearchStatus.RUNNING
        experiment.started_at = datetime.now()
        
        logger.info(f"Starting experiment {exp_id}")
        
        try:
            result = self._execute_search(experiment)
            experiment.search_result = result
            experiment.status = SearchStatus.COMPLETED
            experiment.completed_at = datetime.now()
            
            logger.info(f"Experiment {exp_id} completed successfully")
            
        except Exception as e:
            logger.error(f"Experiment {exp_id} failed: {e}")
            experiment.status = SearchStatus.FAILED
            experiment.error = str(e)
            experiment.completed_at = datetime.now()
        
        self.active_experiment_id = None
        return experiment
    
    def _execute_search(self, experiment: Experiment) -> SearchResult:
        task_config = experiment.task_config
        task_type_str = task_config.task_type.value
        
        llm_engine = get_llm_engine()
        sandbox = create_sandbox(secure=True)
        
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
        
        max_iterations = task_config.additional_params.get("max_iterations", settings.MAX_ITERATIONS)
        max_candidates = task_config.additional_params.get(
            "max_candidates_per_iteration", 
            settings.MAX_CANDIDATES_PER_ITERATION
        )
        
        def generator_wrapper(candidate: CodeCandidate) -> List[CodeCandidate]:
            return code_generator.generate_variants(
                candidate,
                num_variants=max_candidates
            )
        
        def evaluator_wrapper(candidate: CodeCandidate) -> EvaluationResult:
            result = evaluator.evaluate(candidate)
            
            if result.score != float('-inf') and candidate.parent_id:
                parent = None
                for node in experiment.iterations:
                    pass
            
            return result
        
        def on_iteration(iter_result: IterationResult):
            experiment.iterations.append(iter_result)
            
            for callback in self._iteration_callbacks:
                callback(experiment.id, iter_result)
        
        if experiment.search_algorithm == SearchAlgorithm.MCTS:
            search = MCTS(
                max_iterations=max_iterations,
                max_candidates_per_iteration=max_candidates
            )
        else:
            search = BeamSearch(
                beam_width=max_candidates,
                max_iterations=max_iterations
            )
        
        search.setup(
            task_config=task_config,
            generator=generator_wrapper,
            evaluator=evaluator_wrapper
        )
        
        result = search.run(root_candidate, on_iteration=on_iteration)
        
        evaluator.cleanup()
        
        return result
    
    def stop_experiment(self, exp_id: str):
        experiment = self.experiments.get(exp_id)
        if experiment and experiment.status == SearchStatus.RUNNING:
            self._is_running = False
            experiment.status = SearchStatus.FAILED
            experiment.error = "Stopped by user"
            logger.info(f"Experiment {exp_id} stopped by user")
    
    def get_best_candidate(self, exp_id: str) -> Optional[CodeCandidate]:
        experiment = self.experiments.get(exp_id)
        if experiment and experiment.search_result:
            return experiment.search_result.best_candidate
        return None
    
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


_scheduler_instance: Optional[AIScientistScheduler] = None


def get_scheduler() -> AIScientistScheduler:
    global _scheduler_instance
    if _scheduler_instance is None:
        _scheduler_instance = AIScientistScheduler()
    return _scheduler_instance
