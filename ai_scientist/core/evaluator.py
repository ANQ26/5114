from abc import ABC, abstractmethod
from typing import Any, Callable, Dict, List, Optional, Tuple
from loguru import logger

from ai_scientist.core.models import (
    CodeCandidate,
    CandidateStatus,
    EvaluationResult,
    TaskType
)
from ai_scientist.core.sandbox import CodeSandbox, SandboxResult, create_sandbox


class ScoringFunction(ABC):
    @abstractmethod
    def score(self, metrics: Dict[str, Any], maximize: bool = True) -> float:
        pass
    
    @abstractmethod
    def get_name(self) -> str:
        pass


class TimeSeriesScoring(ScoringFunction):
    def score(self, metrics: Dict[str, Any], maximize: bool = True) -> float:
        mse = metrics.get('mse', metrics.get('mean_squared_error', float('inf')))
        rmse = metrics.get('rmse', (mse ** 0.5) if mse != float('inf') else float('inf'))
        mae = metrics.get('mae', metrics.get('mean_absolute_error', float('inf')))
        r2 = metrics.get('r2', metrics.get('r_squared', float('-inf')))
        mape = metrics.get('mape', metrics.get('mean_absolute_percentage_error', float('inf')))
        
        if r2 != float('-inf'):
            score = r2
            if not maximize:
                score = -score
            return score
        
        if rmse != float('inf') and rmse > 0:
            score = -rmse
            if not maximize:
                score = -score
            return score
        
        if mse != float('inf') and mse > 0:
            score = -mse
            if not maximize:
                score = -score
            return score
        
        if mae != float('inf') and mae > 0:
            score = -mae
            if not maximize:
                score = -score
            return score
        
        return float('-inf')
    
    def get_name(self) -> str:
        return "time_series_scoring"


class OptimizationScoring(ScoringFunction):
    def score(self, metrics: Dict[str, Any], maximize: bool = True) -> float:
        fitness = metrics.get('fitness', float('-inf'))
        cost = metrics.get('cost', float('inf'))
        value = metrics.get('value', float('-inf'))
        objective = metrics.get('objective', float('-inf'))
        
        if fitness != float('-inf'):
            if maximize:
                return fitness
            else:
                return -fitness
        
        if cost != float('inf'):
            if maximize:
                return -cost
            else:
                return cost
        
        if value != float('-inf'):
            if maximize:
                return value
            else:
                return -value
        
        if objective != float('-inf'):
            if maximize:
                return objective
            else:
                return -objective
        
        return float('-inf')
    
    def get_name(self) -> str:
        return "optimization_scoring"


class GenericScoring(ScoringFunction):
    def __init__(self, target_metric: str = "score", maximize: bool = True):
        self.target_metric = target_metric
        self.maximize = maximize
    
    def score(self, metrics: Dict[str, Any], maximize: Optional[bool] = None) -> float:
        use_maximize = maximize if maximize is not None else self.maximize
        
        if self.target_metric in metrics:
            value = metrics[self.target_metric]
            if isinstance(value, (int, float)):
                if use_maximize:
                    return float(value)
                else:
                    return -float(value)
        
        if 'score' in metrics:
            value = metrics['score']
            if isinstance(value, (int, float)):
                if use_maximize:
                    return float(value)
                else:
                    return -float(value)
        
        for key in ['accuracy', 'precision', 'recall', 'f1', 'fitness', 'value']:
            if key in metrics:
                value = metrics[key]
                if isinstance(value, (int, float)):
                    if use_maximize:
                        return float(value)
                    else:
                        return -float(value)
        
        for key in ['loss', 'error', 'mse', 'rmse', 'mae', 'cost']:
            if key in metrics:
                value = metrics[key]
                if isinstance(value, (int, float)):
                    if use_maximize:
                        return -float(value)
                    else:
                        return float(value)
        
        return float('-inf')
    
    def get_name(self) -> str:
        return f"generic_scoring({self.target_metric})"


class CandidateEvaluator:
    def __init__(self,
                 task_type: str = "time_series",
                 sandbox: Optional[CodeSandbox] = None,
                 scoring_function: Optional[ScoringFunction] = None,
                 maximize: bool = True,
                 target_metric: str = "score"):
        self.task_type = task_type
        self.sandbox = sandbox or create_sandbox(secure=True)
        self.maximize = maximize
        self.target_metric = target_metric
        
        if scoring_function:
            self.scoring_function = scoring_function
        else:
            if task_type == TaskType.TIME_SERIES.value:
                self.scoring_function = TimeSeriesScoring()
            elif task_type == TaskType.COMBINATORIAL_OPTIMIZATION.value:
                self.scoring_function = OptimizationScoring()
            else:
                self.scoring_function = GenericScoring(target_metric, maximize)
        
        self.evaluation_history: List[Dict[str, Any]] = []
    
    def evaluate(self, candidate: CodeCandidate) -> EvaluationResult:
        logger.info(f"Evaluating candidate {candidate.id} (generation: {candidate.generation}, type: {candidate.mutation_type})")
        
        try:
            sandbox_result = self.sandbox.execute(candidate.code)
            
            if sandbox_result.success:
                score = self._calculate_score(sandbox_result)
                
                evaluation = EvaluationResult(
                    score=score,
                    metrics=sandbox_result.metrics,
                    metadata={
                        "sandbox_output": sandbox_result.output[:500] if sandbox_result.output else "",
                        "task_type": self.task_type,
                        "scoring_function": self.scoring_function.get_name()
                    },
                    execution_time=sandbox_result.execution_time
                )
                
                logger.info(f"Candidate {candidate.id} evaluated successfully. Score: {score}")
                
            else:
                evaluation = EvaluationResult(
                    score=float('-inf'),
                    metrics={},
                    metadata={
                        "error_type": sandbox_result.exception_type or "ExecutionError",
                        "sandbox_stderr": sandbox_result.error[:1000] if sandbox_result.error else ""
                    },
                    error=sandbox_result.error,
                    execution_time=sandbox_result.execution_time
                )
                
                logger.warning(f"Candidate {candidate.id} failed: {sandbox_result.error[:200] if sandbox_result.error else 'Unknown'}")
            
            self._record_evaluation(candidate, evaluation)
            return evaluation
            
        except Exception as e:
            logger.error(f"Evaluation error for candidate {candidate.id}: {e}")
            evaluation = EvaluationResult(
                score=float('-inf'),
                error=str(e),
                execution_time=0.0
            )
            self._record_evaluation(candidate, evaluation)
            return evaluation
    
    def _calculate_score(self, sandbox_result: SandboxResult) -> float:
        if sandbox_result.score is not None:
            if not self.maximize:
                return -sandbox_result.score
            return sandbox_result.score
        
        if sandbox_result.metrics:
            return self.scoring_function.score(sandbox_result.metrics, self.maximize)
        
        return float('-inf')
    
    def _record_evaluation(self, candidate: CodeCandidate, evaluation: EvaluationResult):
        record = {
            "candidate_id": candidate.id,
            "parent_id": candidate.parent_id,
            "generation": candidate.generation,
            "mutation_type": candidate.mutation_type,
            "score": evaluation.score,
            "success": evaluation.error is None,
            "execution_time": evaluation.execution_time,
            "timestamp": __import__('datetime').datetime.now().isoformat()
        }
        self.evaluation_history.append(record)
    
    def batch_evaluate(self, candidates: List[CodeCandidate]) -> List[EvaluationResult]:
        results = []
        for candidate in candidates:
            result = self.evaluate(candidate)
            results.append(result)
        
        return results
    
    def get_statistics(self) -> Dict[str, Any]:
        if not self.evaluation_history:
            return {"total": 0}
        
        scores = [r["score"] for r in self.evaluation_history if r["score"] != float('-inf')]
        successes = [r for r in self.evaluation_history if r["success"]]
        
        return {
            "total": len(self.evaluation_history),
            "successful": len(successes),
            "success_rate": len(successes) / len(self.evaluation_history) if self.evaluation_history else 0,
            "avg_score": sum(scores) / len(scores) if scores else float('-inf'),
            "max_score": max(scores) if scores else float('-inf'),
            "min_score": min(scores) if scores else float('-inf'),
            "avg_execution_time": sum(r["execution_time"] for r in self.evaluation_history) / len(self.evaluation_history)
        }
    
    def cleanup(self):
        self.sandbox.cleanup()


def create_evaluator(task_type: str, **kwargs) -> CandidateEvaluator:
    return CandidateEvaluator(task_type=task_type, **kwargs)
