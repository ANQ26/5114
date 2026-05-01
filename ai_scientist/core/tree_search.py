import math
from abc import ABC, abstractmethod
from datetime import datetime
from typing import Any, Callable, Dict, List, Optional, Tuple
from loguru import logger

from ai_scientist.core.models import (
    CodeCandidate,
    CandidateStatus,
    EvaluationResult,
    SearchNode,
    SearchTree,
    SearchStatus,
    TaskConfig,
    IterationResult,
    SearchResult
)


class SelectionStrategy(ABC):
    @abstractmethod
    def select(self, node: SearchNode, tree: SearchTree) -> SearchNode:
        pass


class UCBSelection(SelectionStrategy):
    def __init__(self, exploration_weight: float = 1.414):
        self.exploration_weight = exploration_weight
    
    def select(self, node: SearchNode, tree: SearchTree) -> SearchNode:
        if not node.children_ids:
            return node
        
        best_score = float('-inf')
        best_child = None
        
        for child_id in node.children_ids:
            child = tree.get_node(child_id)
            if child:
                score = child.ucb_score(self.exploration_weight)
                if score > best_score:
                    best_score = score
                    best_child = child
        
        return best_child if best_child else node


class GreedySelection(SelectionStrategy):
    def select(self, node: SearchNode, tree: SearchTree) -> SearchNode:
        if not node.children_ids:
            return node
        
        best_score = float('-inf')
        best_child = None
        
        for child_id in node.children_ids:
            child = tree.get_node(child_id)
            if child:
                score = child.average_score()
                if score > best_score:
                    best_score = score
                    best_child = child
        
        return best_child if best_child else node


class ExpansionStrategy(ABC):
    @abstractmethod
    def expand(self, 
               node: SearchNode, 
               tree: SearchTree,
               generator: Callable[[CodeCandidate], List[CodeCandidate]],
               max_children: int = 5) -> List[SearchNode]:
        pass


class StandardExpansion(ExpansionStrategy):
    def expand(self,
               node: SearchNode,
               tree: SearchTree,
               generator: Callable[[CodeCandidate], List[CodeCandidate]],
               max_children: int = 5) -> List[SearchNode]:
        if node.is_terminal:
            return []
        
        new_children: List[SearchNode] = []
        
        try:
            generated_candidates = generator(node.candidate)
            
            for i, candidate in enumerate(generated_candidates[:max_children]):
                if candidate.id in [n.id for n in new_children]:
                    continue
                
                child_node = SearchNode(
                    candidate=candidate,
                    parent_id=node.id,
                    depth=node.depth + 1
                )
                
                tree.nodes[child_node.id] = child_node
                tree.total_nodes += 1
                node.children_ids.append(child_node.id)
                new_children.append(child_node)
                
                logger.debug(f"Expanded node {node.id} -> {child_node.id} (generation {candidate.mutation_type})")
        
        except Exception as e:
            logger.error(f"Expansion error for node {node.id}: {e}")
        
        return new_children


class EvaluationStrategy(ABC):
    @abstractmethod
    def evaluate(self, node: SearchNode, evaluator: Callable[[CodeCandidate], EvaluationResult]) -> EvaluationResult:
        pass


class SingleEvaluation(EvaluationStrategy):
    def evaluate(self, node: SearchNode, evaluator: Callable[[CodeCandidate], EvaluationResult]) -> EvaluationResult:
        try:
            node.candidate.status = CandidateStatus.EXECUTING
            result = evaluator(node.candidate)
            node.candidate.status = CandidateStatus.EVALUATED
            node.candidate.evaluation = result
            node.visits += 1
            node.total_score += result.score
            return result
        except Exception as e:
            logger.error(f"Evaluation error for node {node.id}: {e}")
            result = EvaluationResult(
                score=float('-inf'),
                error=str(e)
            )
            node.candidate.status = CandidateStatus.FAILED
            node.candidate.evaluation = result
            return result


class BackpropagationStrategy(ABC):
    @abstractmethod
    def backpropagate(self, node: SearchNode, tree: SearchTree, score: float):
        pass


class StandardBackpropagation(BackpropagationStrategy):
    def backpropagate(self, node: SearchNode, tree: SearchTree, score: float):
        current = node
        while current is not None:
            current.visits += 1
            current.total_score += score
            tree.update_best_node(current.id, current.average_score())
            
            if current.parent_id:
                current = tree.get_node(current.parent_id)
            else:
                current = None


class MCTS:
    def __init__(self,
                 selection_strategy: Optional[SelectionStrategy] = None,
                 expansion_strategy: Optional[ExpansionStrategy] = None,
                 evaluation_strategy: Optional[EvaluationStrategy] = None,
                 backpropagation_strategy: Optional[BackpropagationStrategy] = None,
                 max_iterations: int = 100,
                 max_candidates_per_iteration: int = 5):
        self.selection = selection_strategy or UCBSelection()
        self.expansion = expansion_strategy or StandardExpansion()
        self.evaluation = evaluation_strategy or SingleEvaluation()
        self.backpropagation = backpropagation_strategy or StandardBackpropagation()
        
        self.max_iterations = max_iterations
        self.max_candidates_per_iteration = max_candidates_per_iteration
        
        self.generator: Optional[Callable[[CodeCandidate], List[CodeCandidate]]] = None
        self.evaluator: Optional[Callable[[CodeCandidate], EvaluationResult]] = None
        self.task_config: Optional[TaskConfig] = None
    
    def setup(self,
              task_config: TaskConfig,
              generator: Callable[[CodeCandidate], List[CodeCandidate]],
              evaluator: Callable[[CodeCandidate], EvaluationResult]):
        self.task_config = task_config
        self.generator = generator
        self.evaluator = evaluator
    
    def initialize_tree(self, root_candidate: CodeCandidate) -> SearchTree:
        tree = SearchTree()
        root_node = SearchNode(
            candidate=root_candidate,
            parent_id=None,
            depth=0
        )
        tree.nodes[root_node.id] = root_node
        tree.root_id = root_node.id
        tree.total_nodes = 1
        tree.best_node_id = root_node.id
        
        logger.info(f"Initialized search tree with root node {root_node.id}")
        return tree
    
    def run(self,
            root_candidate: CodeCandidate,
            on_iteration: Optional[Callable[[IterationResult], None]] = None) -> SearchResult:
        if not self.generator or not self.evaluator or not self.task_config:
            raise ValueError("MCTS not setup. Call setup() first.")
        
        start_time = datetime.now()
        tree = self.initialize_tree(root_candidate)
        iterations: List[IterationResult] = []
        best_score_overall = float('-inf')
        
        result = SearchResult(
            task_config=self.task_config,
            search_tree=tree,
            status=SearchStatus.RUNNING,
            start_time=start_time
        )
        
        logger.info(f"Starting MCTS search for task: {self.task_config.task_name}")
        logger.info(f"Max iterations: {self.max_iterations}")
        
        try:
            if tree.root_id:
                root_node = tree.get_node(tree.root_id)
                if root_node:
                    eval_result = self.evaluation.evaluate(root_node, self.evaluator)
                    tree.total_evaluations += 1
                    best_score_overall = eval_result.score
                    logger.info(f"Root candidate evaluated. Score: {eval_result.score}")
            
            for iteration in range(1, self.max_iterations + 1):
                logger.info(f"Iteration {iteration}/{self.max_iterations}")
                
                leaf_node = self.select_leaf(tree)
                logger.debug(f"Selected leaf node: {leaf_node.id}")
                
                new_nodes = self.expansion.expand(
                    leaf_node,
                    tree,
                    self.generator,
                    self.max_candidates_per_iteration
                )
                
                iteration_score_sum = 0.0
                iteration_count = 0
                improvements = 0
                
                for new_node in new_nodes:
                    eval_result = self.evaluation.evaluate(new_node, self.evaluator)
                    tree.total_evaluations += 1
                    
                    iteration_score_sum += eval_result.score
                    iteration_count += 1
                    
                    if eval_result.score > best_score_overall:
                        best_score_overall = eval_result.score
                        improvements += 1
                        logger.info(f"New best score: {eval_result.score} (improvement: {eval_result.score - best_score_overall})")
                    
                    self.backpropagation.backpropagate(new_node, tree, eval_result.score)
                
                avg_score = iteration_score_sum / iteration_count if iteration_count > 0 else 0.0
                
                iter_result = IterationResult(
                    iteration=iteration,
                    candidates_generated=len(new_nodes),
                    candidates_evaluated=iteration_count,
                    best_score=best_score_overall,
                    average_score=avg_score,
                    improvements=improvements
                )
                iterations.append(iter_result)
                
                if on_iteration:
                    on_iteration(iter_result)
                
                logger.info(f"Iteration {iteration} complete. Generated: {len(new_nodes)}, "
                           f"Evaluated: {iteration_count}, Best score: {best_score_overall}")
        
        except Exception as e:
            logger.error(f"Search error: {e}")
            result.status = SearchStatus.FAILED
            result.error_message = str(e)
        
        end_time = datetime.now()
        total_time = (end_time - start_time).total_seconds()
        
        result.iterations = iterations
        result.status = SearchStatus.COMPLETED if result.status != SearchStatus.FAILED else SearchStatus.FAILED
        result.end_time = end_time
        result.total_time_seconds = total_time
        
        best_node = tree.get_best_node()
        if best_node:
            result.best_candidate = best_node.candidate
        
        logger.info(f"Search complete. Status: {result.status.value}")
        logger.info(f"Total time: {total_time:.2f}s")
        logger.info(f"Total nodes: {tree.total_nodes}")
        logger.info(f"Total evaluations: {tree.total_evaluations}")
        
        if result.best_candidate and result.best_candidate.evaluation:
            logger.info(f"Best score: {result.best_candidate.evaluation.score}")
        
        return result
    
    def select_leaf(self, tree: SearchTree) -> SearchNode:
        if not tree.root_id:
            raise ValueError("Tree has no root")
        
        current = tree.get_node(tree.root_id)
        if not current:
            raise ValueError("Root node not found")
        
        while current.children_ids:
            current = self.selection.select(current, tree)
            if current is None:
                break
        
        return current


class BeamSearch:
    def __init__(self,
                 beam_width: int = 5,
                 max_iterations: int = 100):
        self.beam_width = beam_width
        self.max_iterations = max_iterations
        
        self.generator: Optional[Callable[[CodeCandidate], List[CodeCandidate]]] = None
        self.evaluator: Optional[Callable[[CodeCandidate], EvaluationResult]] = None
        self.task_config: Optional[TaskConfig] = None
    
    def setup(self,
              task_config: TaskConfig,
              generator: Callable[[CodeCandidate], List[CodeCandidate]],
              evaluator: Callable[[CodeCandidate], EvaluationResult]):
        self.task_config = task_config
        self.generator = generator
        self.evaluator = evaluator
    
    def run(self,
            root_candidate: CodeCandidate,
            on_iteration: Optional[Callable[[IterationResult], None]] = None) -> SearchResult:
        if not self.generator or not self.evaluator or not self.task_config:
            raise ValueError("BeamSearch not setup. Call setup() first.")
        
        start_time = datetime.now()
        
        tree = SearchTree()
        root_node = SearchNode(candidate=root_candidate)
        tree.nodes[root_node.id] = root_node
        tree.root_id = root_node.id
        tree.total_nodes = 1
        
        result = SearchResult(
            task_config=self.task_config,
            search_tree=tree,
            status=SearchStatus.RUNNING,
            start_time=start_time
        )
        
        logger.info(f"Starting Beam Search for task: {self.task_config.task_name}")
        logger.info(f"Beam width: {self.beam_width}, Max iterations: {self.max_iterations}")
        
        iterations: List[IterationResult] = []
        beam: List[CodeCandidate] = [root_candidate]
        best_score_overall = float('-inf')
        
        try:
            for candidate in beam:
                eval_result = self.evaluator(candidate)
                candidate.evaluation = eval_result
                candidate.status = CandidateStatus.EVALUATED
                tree.total_evaluations += 1
                
                if eval_result.score > best_score_overall:
                    best_score_overall = eval_result.score
            
            for iteration in range(1, self.max_iterations + 1):
                logger.info(f"Iteration {iteration}/{self.max_iterations}")
                
                all_candidates: List[CodeCandidate] = []
                
                for parent in beam:
                    try:
                        children = self.generator(parent)
                        for child in children:
                            child.parent_id = parent.id
                            child.generation = iteration
                            
                            child_node = SearchNode(
                                candidate=child,
                                parent_id=[n.id for n in tree.nodes.values() if n.candidate.id == parent.id][0] if [n.id for n in tree.nodes.values() if n.candidate.id == parent.id] else None,
                                depth=iteration
                            )
                            tree.nodes[child_node.id] = child_node
                            tree.total_nodes += 1
                            
                            all_candidates.append(child)
                    except Exception as e:
                        logger.warning(f"Error generating children for candidate {parent.id}: {e}")
                
                logger.info(f"Generated {len(all_candidates)} candidates")
                
                evaluated_candidates: List[Tuple[CodeCandidate, float]] = []
                for candidate in all_candidates:
                    try:
                        eval_result = self.evaluator(candidate)
                        candidate.evaluation = eval_result
                        candidate.status = CandidateStatus.EVALUATED
                        tree.total_evaluations += 1
                        
                        if eval_result.score != float('-inf'):
                            evaluated_candidates.append((candidate, eval_result.score))
                    except Exception as e:
                        logger.warning(f"Evaluation error: {e}")
                        candidate.status = CandidateStatus.FAILED
                
                logger.info(f"Evaluated {len(evaluated_candidates)} candidates successfully")
                
                evaluated_candidates.sort(key=lambda x: x[1], reverse=True)
                
                improvements = 0
                if evaluated_candidates and evaluated_candidates[0][1] > best_score_overall:
                    best_score_overall = evaluated_candidates[0][1]
                    improvements = 1
                
                beam = [c for c, _ in evaluated_candidates[:self.beam_width]]
                
                if not beam:
                    logger.warning("Beam is empty. Stopping search.")
                    break
                
                avg_score = sum(s for _, s in evaluated_candidates) / len(evaluated_candidates) if evaluated_candidates else 0.0
                
                iter_result = IterationResult(
                    iteration=iteration,
                    candidates_generated=len(all_candidates),
                    candidates_evaluated=len(evaluated_candidates),
                    best_score=best_score_overall,
                    average_score=avg_score,
                    improvements=improvements
                )
                iterations.append(iter_result)
                
                if on_iteration:
                    on_iteration(iter_result)
                
                logger.info(f"Iteration {iteration} complete. Beam size: {len(beam)}, Best score: {best_score_overall}")
        
        except Exception as e:
            logger.error(f"Beam search error: {e}")
            result.status = SearchStatus.FAILED
            result.error_message = str(e)
        
        end_time = datetime.now()
        total_time = (end_time - start_time).total_seconds()
        
        result.iterations = iterations
        result.status = SearchStatus.COMPLETED if result.status != SearchStatus.FAILED else SearchStatus.FAILED
        result.end_time = end_time
        result.total_time_seconds = total_time
        
        if beam:
            best_candidate = max(beam, key=lambda c: c.get_score() if c.evaluation else float('-inf'))
            result.best_candidate = best_candidate
            
            best_node_id = None
            for node_id, node in tree.nodes.items():
                if node.candidate.id == best_candidate.id:
                    best_node_id = node_id
                    break
            if best_node_id:
                tree.best_node_id = best_node_id
        
        logger.info(f"Beam search complete. Status: {result.status.value}")
        logger.info(f"Total time: {total_time:.2f}s")
        
        return result
