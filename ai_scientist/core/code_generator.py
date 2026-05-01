import re
from abc import ABC, abstractmethod
from typing import Any, Callable, Dict, List, Optional, Tuple
from loguru import logger

from ai_scientist.config import settings
from ai_scientist.core.models import CodeCandidate, CandidateStatus, TaskType
from ai_scientist.core.llm_engine import LLMEngine, get_llm_engine


class MutationStrategy(ABC):
    @abstractmethod
    def mutate(self, candidate: CodeCandidate, task_type: str, context: Optional[str] = None) -> CodeCandidate:
        pass
    
    @abstractmethod
    def get_strategy_name(self) -> str:
        pass


class LLMMutation(MutationStrategy):
    def __init__(self, llm_engine: Optional[LLMEngine] = None):
        self.llm = llm_engine or get_llm_engine()
    
    def mutate(self, candidate: CodeCandidate, task_type: str, context: Optional[str] = None) -> CodeCandidate:
        mutation_types = ["optimize", "restructure", "hybrid", "parameter_tune"]
        import random
        mutation_type = random.choice(mutation_types)
        
        try:
            new_code, explanation = self.llm.generate_code_variant(
                candidate.code,
                task_type,
                mutation_type,
                context
            )
            
            new_candidate = CodeCandidate(
                code=new_code,
                parent_id=candidate.id,
                generation=candidate.generation + 1,
                mutation_type=mutation_type,
                status=CandidateStatus.GENERATED,
                metadata={
                    "explanation": explanation,
                    "mutation_strategy": "llm_mutation",
                    "original_score": candidate.get_score()
                }
            )
            
            logger.debug(f"Generated LLM mutation: {mutation_type} for candidate {candidate.id} -> {new_candidate.id}")
            return new_candidate
            
        except Exception as e:
            logger.error(f"LLM mutation error: {e}")
            raise
    
    def get_strategy_name(self) -> str:
        return "llm_mutation"


class HybridMutation(MutationStrategy):
    def __init__(self, llm_engine: Optional[LLMEngine] = None):
        self.llm = llm_engine or get_llm_engine()
        self.simple_mutator = SimpleMutation()
    
    def mutate(self, candidate: CodeCandidate, task_type: str, context: Optional[str] = None) -> CodeCandidate:
        import random
        if random.random() < 0.7:
            return LLMMutation(self.llm).mutate(candidate, task_type, context)
        else:
            return self.simple_mutator.mutate(candidate, task_type, context)
    
    def get_strategy_name(self) -> str:
        return "hybrid_mutation"


class SimpleMutation(MutationStrategy):
    def mutate(self, candidate: CodeCandidate, task_type: str, context: Optional[str] = None) -> CodeCandidate:
        mutations = [
            self._mutate_numbers,
            self._mutate_comments,
            self._mutate_variable_names,
        ]
        
        import random
        mutation_func = random.choice(mutations)
        
        try:
            new_code = mutation_func(candidate.code)
            
            new_candidate = CodeCandidate(
                code=new_code,
                parent_id=candidate.id,
                generation=candidate.generation + 1,
                mutation_type=mutation_func.__name__,
                status=CandidateStatus.GENERATED,
                metadata={
                    "mutation_strategy": "simple_mutation",
                    "original_score": candidate.get_score()
                }
            )
            
            logger.debug(f"Generated simple mutation: {mutation_func.__name__} for candidate {candidate.id}")
            return new_candidate
            
        except Exception as e:
            logger.error(f"Simple mutation error: {e}")
            return candidate
    
    def get_strategy_name(self) -> str:
        return "simple_mutation"
    
    def _mutate_numbers(self, code: str) -> str:
        import random
        
        def replace_number(match):
            num = match.group(0)
            if '.' in num:
                val = float(num)
                delta = val * 0.1 * (random.random() - 0.5)
                new_val = val + delta
                return f"{new_val:.6f}"
            else:
                val = int(num)
                if val == 0:
                    return num
                delta = int(val * 0.1 * (random.random() - 0.5))
                if delta == 0:
                    delta = 1 if random.random() > 0.5 else -1
                return str(max(1, val + delta))
        
        pattern = r'\b\d+\.?\d*\b'
        return re.sub(pattern, replace_number, code)
    
    def _mutate_comments(self, code: str) -> str:
        lines = code.split('\n')
        import random
        
        for i, line in enumerate(lines):
            if '#' in line and random.random() < 0.3:
                lines[i] = line + "  # modified"
            elif random.random() < 0.05 and not line.strip().startswith('#'):
                indent = len(line) - len(line.lstrip())
                lines.insert(i, ' ' * indent + f"# Auto-generated mutation at line {i}")
        
        return '\n'.join(lines)
    
    def _mutate_variable_names(self, code: str) -> str:
        patterns = [
            (r'learning_rate\s*=\s*[\d.]+', 'learning_rate'),
            (r'n_estimators\s*=\s*\d+', 'n_estimators'),
            (r'max_depth\s*=\s*\d+', 'max_depth'),
            (r'epochs\s*=\s*\d+', 'epochs'),
            (r'batch_size\s*=\s*\d+', 'batch_size'),
        ]
        
        import random
        for pattern, var_name in patterns:
            if re.search(pattern, code):
                def replace_func(match):
                    original = match.group(0)
                    if 'learning_rate' in original:
                        new_val = round(random.uniform(0.0001, 0.1), 6)
                        return f"learning_rate = {new_val}"
                    elif 'n_estimators' in original:
                        new_val = random.randint(50, 500)
                        return f"n_estimators = {new_val}"
                    elif 'max_depth' in original:
                        new_val = random.randint(3, 20)
                        return f"max_depth = {new_val}"
                    elif 'epochs' in original:
                        new_val = random.randint(10, 200)
                        return f"epochs = {new_val}"
                    elif 'batch_size' in original:
                        vals = [16, 32, 64, 128, 256]
                        new_val = random.choice(vals)
                        return f"batch_size = {new_val}"
                    return original
                
                code = re.sub(pattern, replace_func, code)
        
        return code


class CrossoverStrategy(ABC):
    @abstractmethod
    def crossover(self, parent1: CodeCandidate, parent2: CodeCandidate, task_type: str) -> List[CodeCandidate]:
        pass


class CodeSegmentCrossover(CrossoverStrategy):
    def __init__(self, llm_engine: Optional[LLMEngine] = None):
        self.llm = llm_engine or get_llm_engine()
    
    def crossover(self, parent1: CodeCandidate, parent2: CodeCandidate, task_type: str) -> List[CodeCandidate]:
        system_prompt = """You are an expert in algorithm recombination. 
Create a hybrid algorithm that combines the best aspects of two given algorithms.
Maintain the same function interface but intelligently merge logic from both parents.
Return only the code enclosed in ```python and ``` blocks."""
        
        prompt = f"""Create a hybrid algorithm combining these two solutions:

Parent 1 (score: {parent1.get_score()}):
```python
{parent1.code[:2000]}
```

Parent 2 (score: {parent2.get_score()}):
```python
{parent2.code[:2000]}
```

Task Type: {task_type}

Create a hybrid that takes the best aspects of both. Return only the code."""
        
        try:
            response = self.llm.generate(prompt, system_prompt=system_prompt, temperature=0.7)
            code = self._extract_code(response)
            
            child = CodeCandidate(
                code=code,
                parent_id=f"{parent1.id}|{parent2.id}",
                generation=max(parent1.generation, parent2.generation) + 1,
                mutation_type="crossover",
                status=CandidateStatus.GENERATED,
                metadata={
                    "parent1_score": parent1.get_score(),
                    "parent2_score": parent2.get_score(),
                    "crossover_strategy": "llm_segment"
                }
            )
            
            logger.debug(f"Created crossover child from {parent1.id} and {parent2.id}")
            return [child]
            
        except Exception as e:
            logger.error(f"Crossover error: {e}")
            return []
    
    def _extract_code(self, response: str) -> str:
        code_match = re.search(r'```python\n(.*?)```', response, re.DOTALL)
        if code_match:
            return code_match.group(1).strip()
        code_match = re.search(r'```\n(.*?)```', response, re.DOTALL)
        if code_match:
            return code_match.group(1).strip()
        return response


class CodeGenerator:
    def __init__(self,
                 llm_engine: Optional[LLMEngine] = None,
                 mutation_strategies: Optional[List[MutationStrategy]] = None,
                 task_type: str = "time_series"):
        self.llm = llm_engine or get_llm_engine()
        self.task_type = task_type
        
        self.mutation_strategies = mutation_strategies or [
            LLMMutation(self.llm),
            HybridMutation(self.llm),
        ]
        
        self.crossover_strategy = CodeSegmentCrossover(self.llm)
        
        self.history: List[Dict[str, Any]] = []
        self.context_buffer: List[str] = []
    
    def generate_variants(self,
                           parent: CodeCandidate,
                           num_variants: int = 5,
                           use_crossover: bool = False,
                           other_parents: Optional[List[CodeCandidate]] = None) -> List[CodeCandidate]:
        variants: List[CodeCandidate] = []
        
        context = self._build_context(parent)
        
        for i in range(num_variants):
            import random
            strategy = random.choice(self.mutation_strategies)
            
            try:
                variant = strategy.mutate(parent, self.task_type, context)
                
                if variant.code and len(variant.code.strip()) > 50:
                    variants.append(variant)
                    self.history.append({
                        "type": "mutation",
                        "strategy": strategy.get_strategy_name(),
                        "parent_id": parent.id,
                        "child_id": variant.id,
                        "timestamp": __import__('datetime').datetime.now().isoformat()
                    })
                    
            except Exception as e:
                logger.warning(f"Failed to generate variant {i+1}: {e}")
        
        if use_crossover and other_parents and len(other_parents) > 0:
            for other_parent in other_parents[:2]:
                try:
                    crossover_children = self.crossover_strategy.crossover(
                        parent, other_parent, self.task_type
                    )
                    
                    for child in crossover_children:
                        if child.code and len(child.code.strip()) > 50:
                            variants.append(child)
                            self.history.append({
                                "type": "crossover",
                                "parent1_id": parent.id,
                                "parent2_id": other_parent.id,
                                "child_id": child.id,
                                "timestamp": __import__('datetime').datetime.now().isoformat()
                            })
                            
                except Exception as e:
                    logger.warning(f"Crossover failed: {e}")
        
        logger.info(f"Generated {len(variants)} variants from parent {parent.id}")
        return variants
    
    def add_to_context(self, information: str):
        self.context_buffer.append(information)
        if len(self.context_buffer) > 20:
            self.context_buffer = self.context_buffer[-10:]
    
    def _build_context(self, current_candidate: CodeCandidate) -> str:
        context_parts = []
        
        if current_candidate.evaluation:
            context_parts.append(f"Current candidate score: {current_candidate.evaluation.score}")
            context_parts.append(f"Current metrics: {current_candidate.evaluation.metrics}")
        
        if self.context_buffer:
            context_parts.append("\nRecent improvements observed:")
            for i, info in enumerate(self.context_buffer[-5:]):
                context_parts.append(f"{i+1}. {info}")
        
        context_parts.append("""
Key optimization strategies that often work:
1. For time series: Feature engineering (lags, rolling stats), model ensembling, hyperparameter tuning
2. For optimization: Better heuristics, pruning strategies, local search improvement
3. Try hybrid approaches combining different algorithms
""")
        
        return "\n".join(context_parts)
    
    def analyze_improvement(self, 
                            old_candidate: CodeCandidate, 
                            new_candidate: CodeCandidate) -> str:
        if not old_candidate.evaluation or not new_candidate.evaluation:
            return ""
        
        old_score = old_candidate.evaluation.score
        new_score = new_candidate.evaluation.score
        improvement = new_score - old_score
        
        if improvement > 0:
            try:
                analysis = self.llm.evaluate_improvement(
                    old_candidate.code[:1500],
                    new_candidate.code[:1500],
                    old_score,
                    new_score,
                    self.task_type
                )
                return str(analysis)
            except:
                pass
        
        return ""
