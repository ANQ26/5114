from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, Dict, List, Optional
from uuid import uuid4


class TaskType(Enum):
    TIME_SERIES = "time_series"
    COMBINATORIAL_OPTIMIZATION = "combinatorial_optimization"


class SearchStatus(Enum):
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"


class CandidateStatus(Enum):
    PENDING = "pending"
    GENERATED = "generated"
    EXECUTING = "executing"
    EVALUATED = "evaluated"
    FAILED = "failed"


@dataclass
class EvaluationResult:
    score: float
    metrics: Dict[str, float] = field(default_factory=dict)
    metadata: Dict[str, Any] = field(default_factory=dict)
    error: Optional[str] = None
    execution_time: float = 0.0
    timestamp: datetime = field(default_factory=datetime.now)


@dataclass
class CodeCandidate:
    id: str = field(default_factory=lambda: str(uuid4()))
    code: str = ""
    parent_id: Optional[str] = None
    generation: int = 0
    mutation_type: str = "original"
    status: CandidateStatus = CandidateStatus.PENDING
    evaluation: Optional[EvaluationResult] = None
    created_at: datetime = field(default_factory=datetime.now)
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    def get_score(self) -> float:
        if self.evaluation and self.evaluation.score is not None:
            return self.evaluation.score
        return float('-inf')


@dataclass
class SearchNode:
    id: str = field(default_factory=lambda: str(uuid4()))
    candidate: CodeCandidate = field(default_factory=CodeCandidate)
    parent_id: Optional[str] = None
    children_ids: List[str] = field(default_factory=list)
    depth: int = 0
    visits: int = 0
    total_score: float = 0.0
    is_terminal: bool = False
    expansion_priority: float = 0.0
    
    def average_score(self) -> float:
        if self.visits == 0:
            return 0.0
        return self.total_score / self.visits
    
    def ucb_score(self, exploration_weight: float = 1.414) -> float:
        if self.parent_id is None:
            return float('inf')
        parent_visits = 1
        exploit = self.average_score()
        explore = exploration_weight * (parent_visits ** 0.5) / (1 + self.visits)
        return exploit + explore


@dataclass
class SearchTree:
    nodes: Dict[str, SearchNode] = field(default_factory=dict)
    root_id: Optional[str] = None
    best_node_id: Optional[str] = None
    total_nodes: int = 0
    total_evaluations: int = 0
    
    def get_node(self, node_id: str) -> Optional[SearchNode]:
        return self.nodes.get(node_id)
    
    def get_best_node(self) -> Optional[SearchNode]:
        if self.best_node_id:
            return self.nodes.get(self.best_node_id)
        return None
    
    def update_best_node(self, node_id: str, score: float):
        if self.best_node_id is None:
            self.best_node_id = node_id
        else:
            current_best = self.nodes.get(self.best_node_id)
            if current_best:
                current_score = current_best.average_score()
                if score > current_score:
                    self.best_node_id = node_id


@dataclass
class TaskConfig:
    task_type: TaskType
    task_name: str
    benchmark_code: str
    data_path: Optional[str] = None
    target_metric: str = "score"
    maximize: bool = True
    additional_params: Dict[str, Any] = field(default_factory=dict)


@dataclass
class IterationResult:
    iteration: int
    candidates_generated: int
    candidates_evaluated: int
    best_score: float
    average_score: float
    improvements: int
    timestamp: datetime = field(default_factory=datetime.now)


@dataclass
class SearchResult:
    task_config: TaskConfig
    search_tree: SearchTree
    iterations: List[IterationResult] = field(default_factory=list)
    best_candidate: Optional[CodeCandidate] = None
    status: SearchStatus = SearchStatus.PENDING
    start_time: Optional[datetime] = None
    end_time: Optional[datetime] = None
    total_time_seconds: float = 0.0
    error_message: Optional[str] = None
