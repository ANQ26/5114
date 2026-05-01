import json
from typing import Any, Dict, List, Optional, Tuple
from loguru import logger
from openai import OpenAI, AsyncOpenAI
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type

from ai_scientist.config import settings


class LLMEngine:
    def __init__(self, api_key: Optional[str] = None, model: Optional[str] = None, base_url: Optional[str] = None):
        self.api_key = api_key or settings.OPENAI_API_KEY
        self.model = model or settings.OPENAI_MODEL
        self.base_url = base_url or settings.OPENAI_BASE_URL
        
        if not self.api_key:
            raise ValueError("OpenAI API key is required. Set OPENAI_API_KEY in environment or .env file.")
        
        self.client = OpenAI(
            api_key=self.api_key,
            base_url=self.base_url
        )
        self.async_client = AsyncOpenAI(
            api_key=self.api_key,
            base_url=self.base_url
        )
        
        logger.info(f"LLM Engine initialized with model: {self.model}")
    
    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=2, max=10),
        retry=retry_if_exception_type((Exception,)),
    )
    def generate(self, 
                 prompt: str, 
                 system_prompt: Optional[str] = None,
                 max_tokens: int = 4000,
                 temperature: float = 0.7,
                 **kwargs) -> str:
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})
        
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                max_tokens=max_tokens,
                temperature=temperature,
                **kwargs
            )
            content = response.choices[0].message.content
            if content is None:
                raise ValueError("LLM returned empty response")
            return content
        except Exception as e:
            logger.error(f"LLM generation error: {e}")
            raise
    
    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=2, max=10),
        retry=retry_if_exception_type((Exception,)),
    )
    async def generate_async(self,
                              prompt: str,
                              system_prompt: Optional[str] = None,
                              max_tokens: int = 4000,
                              temperature: float = 0.7,
                              **kwargs) -> str:
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})
        
        try:
            response = await self.async_client.chat.completions.create(
                model=self.model,
                messages=messages,
                max_tokens=max_tokens,
                temperature=temperature,
                **kwargs
            )
            content = response.choices[0].message.content
            if content is None:
                raise ValueError("LLM returned empty response")
            return content
        except Exception as e:
            logger.error(f"Async LLM generation error: {e}")
            raise
    
    def generate_code_variant(self, 
                               base_code: str,
                               task_type: str,
                               mutation_type: str = "optimize",
                               context: Optional[str] = None) -> Tuple[str, str]:
        system_prompt = self._get_code_system_prompt(task_type)
        prompt = self._build_mutation_prompt(base_code, mutation_type, task_type, context)
        
        logger.info(f"Generating code variant with mutation type: {mutation_type}")
        response = self.generate(prompt, system_prompt=system_prompt, temperature=0.8)
        code, explanation = self._extract_code_and_explanation(response)
        
        return code, explanation
    
    def generate_multiple_variants(self,
                                    base_code: str,
                                    task_type: str,
                                    num_variants: int = 3,
                                    context: Optional[str] = None) -> List[Tuple[str, str, str]]:
        mutation_types = ["optimize", "restructure", "hybrid", "parameter_tune"]
        results = []
        
        for i in range(num_variants):
            mutation_type = mutation_types[i % len(mutation_types)]
            try:
                code, explanation = self.generate_code_variant(
                    base_code, task_type, mutation_type, context
                )
                if code and len(code.strip()) > 50:
                    results.append((mutation_type, code, explanation))
            except Exception as e:
                logger.warning(f"Failed to generate variant {i+1}: {e}")
        
        return results
    
    def analyze_code(self, code: str, task_type: str) -> Dict[str, Any]:
        system_prompt = "You are an expert code analyst. Analyze the given code and provide insights."
        prompt = f"""Analyze the following {task_type} code. Provide:
1. Key algorithms used
2. Potential optimization points
3. Code quality assessment
4. Any obvious bugs or issues

Code:
```python
{code}
```

Return your analysis as a JSON object with keys: algorithms, optimizations, quality, issues."""
        
        response = self.generate(prompt, system_prompt=system_prompt, temperature=0.3)
        try:
            analysis = self._extract_json(response)
            return analysis
        except:
            return {"raw_analysis": response}
    
    def evaluate_improvement(self,
                             original_code: str,
                             new_code: str,
                             original_score: float,
                             new_score: float,
                             task_type: str) -> Dict[str, Any]:
        system_prompt = "You are an expert in algorithm optimization. Evaluate the improvement between two versions."
        prompt = f"""Evaluate the improvement from the original algorithm to the new algorithm.

Task Type: {task_type}
Original Score: {original_score}
New Score: {new_score}
Improvement: {new_score - original_score}

Original Code:
```python
{original_code[:2000]}
```

New Code:
```python
{new_code[:2000]}
```

Provide:
1. What was the key change that led to improvement?
2. Is this a significant improvement or minor tweak?
3. What can be learned from this change?

Return as JSON with keys: key_change, significance, lessons."""
        
        response = self.generate(prompt, system_prompt=system_prompt, temperature=0.5)
        try:
            return self._extract_json(response)
        except:
            return {"evaluation": response}
    
    def _get_code_system_prompt(self, task_type: str) -> str:
        base_prompt = """You are an expert AI scientist and algorithm engineer. Your job is to:
1. Understand existing algorithm code
2. Generate improved variants through mutation, recombination, and optimization
3. Focus on performance improvement while maintaining correctness
4. Always return valid, runnable Python code

Guidelines:
- Only make meaningful changes that could improve performance
- Maintain the same function signatures and interface
- Ensure code is syntactically correct
- Add comments explaining your changes
"""
        
        if task_type == "time_series":
            return base_prompt + """
For time series prediction tasks:
- Consider different models: ARIMA, LSTM, Prophet, XGBoost, etc.
- Experiment with feature engineering (lags, rolling stats, etc.)
- Try different hyperparameters
- Consider ensemble methods
"""
        elif task_type == "combinatorial_optimization":
            return base_prompt + """
For combinatorial optimization tasks:
- Consider different algorithms: greedy, dynamic programming, genetic algorithms, simulated annealing, etc.
- Try different heuristics and pruning strategies
- Experiment with neighborhood search techniques
- Consider hybrid approaches
"""
        return base_prompt
    
    def _build_mutation_prompt(self,
                                base_code: str,
                                mutation_type: str,
                                task_type: str,
                                context: Optional[str]) -> str:
        mutation_descriptions = {
            "optimize": "Optimize the existing algorithm for better performance. Look for inefficiencies and bottlenecks.",
            "restructure": "Restructure the algorithm with a different approach while solving the same problem.",
            "hybrid": "Create a hybrid approach combining the best aspects of different algorithms.",
            "parameter_tune": "Adjust hyperparameters and try different configurations.",
            "feature_eng": "For time series: add better feature engineering (lags, rolling statistics, etc.)."
        }
        
        description = mutation_descriptions.get(mutation_type, "Improve this algorithm.")
        
        prompt = f"""Modify the following {task_type} code.

Mutation Strategy: {mutation_type}
Goal: {description}

Base Code:
```python
{base_code}
```
"""
        
        if context:
            prompt += f"\nAdditional Context:\n{context}\n"
        
        prompt += """
Return ONLY the modified code enclosed in ```python and ``` blocks. 
Do NOT change the function name or main interface. Add comments explaining your changes.
"""
        
        return prompt
    
    def _extract_code_and_explanation(self, response: str) -> Tuple[str, str]:
        code = ""
        explanation = ""
        
        import re
        code_match = re.search(r'```python\n(.*?)```', response, re.DOTALL)
        if code_match:
            code = code_match.group(1).strip()
            explanation = response.replace(code_match.group(0), '').strip()
        else:
            code_match = re.search(r'```\n(.*?)```', response, re.DOTALL)
            if code_match:
                code = code_match.group(1).strip()
                explanation = response.replace(code_match.group(0), '').strip()
            else:
                code = response
                explanation = "No separate explanation provided."
        
        return code, explanation
    
    def _extract_json(self, text: str) -> Dict[str, Any]:
        import re
        json_match = re.search(r'\{[\s\S]*\}', text)
        if json_match:
            try:
                return json.loads(json_match.group())
            except json.JSONDecodeError:
                pass
        return {"raw": text}


_llm_engine_instance: Optional[LLMEngine] = None


def get_llm_engine() -> LLMEngine:
    global _llm_engine_instance
    if _llm_engine_instance is None:
        if not settings.has_openai_api_key:
            raise ValueError("OPENAI_API_KEY not configured. Set it in .env file.")
        _llm_engine_instance = LLMEngine()
    return _llm_engine_instance
