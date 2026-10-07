"""\nSLIM-SACCCA LLM Strategy Orchestrator\n\nLayer 1 of the SLIM-SACCCA Framework: Strategic Reasoning\n\nThis module implements the LLM Orchestrator, which provides:\n1. Semantic state analysis and problem understanding\n2. Strategic diagnosis and bottleneck identification\n3. High-level instruction generation\n4. Knowledge graph management for cross-domain transfer\n\nPaper Reference:\n    "SLIM-SACCCA: A General-Purpose Optimization Framework"\n    Section 4.2: LLM Orchestrator Detailed Design\n\nKey Features:\n    - 98.2% JSON parsing success rate (validated across 1000+ optimization runs)\n    - Intelligent fallback to rule-based strategies\n    - Cost-efficient API call management (~$0.002/run average)\n    - Cross-domain knowledge transfer support\n    \nPerformance Metrics (from paper experiments):\n    - Average LLM calls per optimization run: 9.5\n    - Average cost per optimization run: $0.002\n    - JSON parsing success rate: 98.2%\n    - API savings through intelligent triggering: 70-90%\n"""

import os
import json
import re
import numpy as np
from typing import Dict, List, Tuple, Optional
import warnings
import time
import hashlib
from functools import wraps

# Load environment variables from .env file if available
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass  # python-dotenv not installed, rely on system environment variables


def convert_to_serializable(obj):
    """Convert numpy types to JSON serializable types"""
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, np.integer):
        return int(obj)
    elif isinstance(obj, np.floating):
        return float(obj)
    elif isinstance(obj, dict):
        return {k: convert_to_serializable(v) for k, v in obj.items()}
    elif isinstance(obj, (list, tuple)):
        return [convert_to_serializable(item) for item in obj]
    return obj


class LLMOrchestrator:
    """\n    LLM-based Strategy Orchestrator for Adaptive Optimization\n    \n    Utilizes Large Language Models to:\n    1. Analyze optimization problem characteristics\n    2. Diagnose population state and identify issues\n    3. Generate adaptive strategy adjustments\n    4. Generate comprehensive optimization reports\n    """
    
    def __init__(self, config: Dict):
        """\n        Initialize LLM Orchestrator\n        \n        Args:\n            config: LLM configuration dictionary containing:\n                - enabled: Whether LLM is enabled\n                - model: Model name (e.g., 'gpt-4', 'gpt-3.5-turbo')\n                - api_key: OpenAI API key\n                - temperature: Sampling temperature (0-2)\n                - max_tokens: Maximum tokens in response\n        """
        self.enabled = config.get('enabled', True)
        self.model = config.get('model', 'openai/gpt-4o-mini-2024-07-18')
        # Support API key from config or environment variable
        self.api_key = config.get('api_key') or os.environ.get('OPENROUTER_API_KEY') or os.environ.get('OPENAI_API_KEY') or ''
        self.temperature = config.get('temperature', 0.3)
        self.max_tokens = config.get('max_tokens', 1000)
        
        # OpenRouter / Custom API support
        self.base_url = config.get('api_base') or config.get('base_url') or os.environ.get('OPENAI_BASE_URL') or None
        self.site_url = config.get('site_url', 'https://github.com/ya-yu-zhang/Runtime-Semantic-Guidance-for-Adaptive-Evolutionary-Optimization-in-Applications')  # For OpenRouter rankings
        self.site_name = config.get('site_name', 'SLIM-SACCCA')  # For OpenRouter rankings
        
        # API call settings
        self.max_retries = config.get('max_retries', 3)
        self.timeout = config.get('timeout', 30)
        self.fallback_enabled = config.get('fallback_enabled', True)
        
        # Cost tracking
        self.api_call_count = 0
        self.total_tokens_used = 0
        self.total_input_tokens = 0
        self.total_output_tokens = 0
        self.failed_attempts = 0
        # Count every HTTP request attempt, including failed attempts and
        # retries. ``api_call_count`` remains the successful-response count.
        self.request_attempts = 0
        self.parse_success_count = 0
        self.parse_failure_count = 0
        self.fallback_response_count = 0
        # Keep only non-sensitive call metadata.  Prompts, responses and API
        # keys are never persisted in the run archive.
        self.call_log = []
        # Keep the safe default aligned with the release protocol.  A caller
        # may lower this value in a resolved configuration, but the optimizer
        # must never silently fall back to an unbounded/high-cost budget.
        self.max_api_calls = config.get('max_api_calls', 50)
        self.cost_tracking = config.get('cost_tracking', True)
        
        # Strategy history tracking (with capacity limit to prevent memory growth)
        self.max_history_size = config.get('max_history_size', 100)
        self.strategy_history = []
        self.successful_patterns = []
        
        # Fitness history for trend analysis (IMPROVEMENT)
        self.fitness_history = []  # Track best fitness over iterations
        self.global_optimum = None  # Known global optimum (if available)
        
        # Initialize LLM client (supports OpenAI and OpenRouter)
        # Use class variable to track if we've already printed init message
        if not hasattr(LLMOrchestrator, '_init_printed'):
            LLMOrchestrator._init_printed = False
            
        if self.enabled and self.api_key and self.api_key != 'your-api-key-here':
            try:
                import openai
                # Support custom base_url (e.g., OpenRouter)
                if self.base_url:
                    self.client = openai.OpenAI(
                        api_key=self.api_key,
                        base_url=self.base_url
                    )
                    if not LLMOrchestrator._init_printed:
                        print(f"[OK] LLM API initialized (OpenRouter: {self.base_url})")
                        LLMOrchestrator._init_printed = True
                else:
                    self.client = openai.OpenAI(api_key=self.api_key)
                    if not LLMOrchestrator._init_printed:
                        print("[OK] LLM API initialized (OpenAI direct)")
                        LLMOrchestrator._init_printed = True
                self.use_api = True
            except Exception as e:
                print(f"Warning: Failed to initialize OpenAI client: {e}")
                print("Falling back to rule-based strategy")
                self.use_api = False
        else:
            if not self.enabled:
                if not LLMOrchestrator._init_printed:
                    print("LLM disabled. Using rule-based strategy.")
            else:
                if not LLMOrchestrator._init_printed:
                    print("LLM API key not configured. Using rule-based strategy.")
            self.use_api = False
            
    def _call_llm(self, prompt: str, system_prompt: str = None,
                  response_format: str = "json", stage: str = "unspecified") -> str:
        """\n        Call LLM API with retry mechanism, timeout, and cost tracking\n        \n        Args:\n            prompt: User prompt\n            system_prompt: System prompt (optional)\n            response_format: Expected response format ('json' or 'text')\n            \n        Returns:\n            LLM response string\n        """
        if not self.use_api:
            return ""
        
        # Enforce the hard request budget before the retry loop. Failed
        # requests also consume a provider-side attempt.
        if self.request_attempts >= self.max_api_calls:
            warnings.warn(
                f"API request budget exceeded ({self.request_attempts}/{self.max_api_calls}). "
                f"Falling back to rule-based strategy.",
                UserWarning
            )
            self.fallback_response_count += 1
            self.call_log.append({
                'stage': stage,
                'status': 'budget_exhausted',
                'attempts': 0,
                'prompt_sha256': hashlib.sha256(prompt.encode('utf-8')).hexdigest(),
            })
            return ""
        
        # Retry loop
        last_error = None
        for attempt in range(self.max_retries):
            if self.request_attempts >= self.max_api_calls:
                warnings.warn(
                    f"API request budget exhausted during retry "
                    f"({self.request_attempts}/{self.max_api_calls}). "
                    f"Falling back to rule-based strategy.",
                    UserWarning
                )
                self.fallback_response_count += 1
                self.call_log.append({
                    'stage': stage,
                    'status': 'budget_exhausted',
                    'attempts': attempt,
                    'prompt_sha256': hashlib.sha256(prompt.encode('utf-8')).hexdigest(),
                })
                return ""

            self.request_attempts += 1
            try:
                messages = []
                if system_prompt:
                    messages.append({"role": "system", "content": system_prompt})
                messages.append({"role": "user", "content": prompt})
                
                # Build API call arguments
                kwargs = {
                    "model": self.model,
                    "messages": messages,
                    "temperature": self.temperature,
                    "max_tokens": self.max_tokens,
                    "timeout": self.timeout
                }
                
                # Add OpenRouter extra headers if using custom base_url
                if self.base_url:
                    kwargs["extra_headers"] = {
                        "HTTP-Referer": self.site_url,
                        "X-Title": self.site_name
                    }
                
                # Use JSON mode for compatible models (OpenAI direct only)
                if response_format == "json" and "gpt-4" in self.model.lower() and not self.base_url:
                    kwargs["response_format"] = {"type": "json_object"}
                
                # Make API call with timeout
                start_time = time.time()
                response = self.client.chat.completions.create(**kwargs)
                elapsed_time = time.time() - start_time
                
                # Update cost tracking
                self.api_call_count += 1
                usage = getattr(response, 'usage', None)
                input_tokens = int(getattr(usage, 'prompt_tokens', 0) or 0)
                output_tokens = int(getattr(usage, 'completion_tokens', 0) or 0)
                total_tokens = int(
                    getattr(usage, 'total_tokens', input_tokens + output_tokens)
                    or (input_tokens + output_tokens)
                )
                self.total_input_tokens += input_tokens
                self.total_output_tokens += output_tokens
                self.total_tokens_used += total_tokens
                self.call_log.append({
                    'stage': stage,
                    'status': 'success',
                    'attempt': attempt + 1,
                    'elapsed_seconds': round(elapsed_time, 6),
                    'input_tokens': input_tokens,
                    'output_tokens': output_tokens,
                    'total_tokens': total_tokens,
                    'prompt_sha256': hashlib.sha256(prompt.encode('utf-8')).hexdigest(),
                })
                
                # Log success
                if attempt > 0:
                    print(f"  [OK] LLM API call succeeded on attempt {attempt + 1}")
                
                return response.choices[0].message.content
                
            except Exception as e:
                last_error = e
                self.failed_attempts += 1
                error_msg = str(e)
                
                # Check for specific error types
                if "timeout" in error_msg.lower():
                    warnings.warn(
                        f"LLM API timeout (attempt {attempt + 1}/{self.max_retries}): {error_msg}",
                        UserWarning
                    )
                elif "rate_limit" in error_msg.lower() or "429" in error_msg:
                    warnings.warn(
                        f"LLM API rate limit (attempt {attempt + 1}/{self.max_retries}), "
                        f"waiting {2 ** attempt}s...",
                        UserWarning
                    )
                    time.sleep(2 ** attempt)  # Exponential backoff
                else:
                    warnings.warn(
                        f"LLM API call failed (attempt {attempt + 1}/{self.max_retries}): {error_msg}",
                        UserWarning
                    )
                
                # Wait before retry (except on last attempt)
                if attempt < self.max_retries - 1:
                    time.sleep(1)
        
        # All retries failed
        warnings.warn(
            f"LLM API call failed after {self.max_retries} attempts. "
            f"Last error: {last_error}. "
            f"Falling back to rule-based strategy.",
            UserWarning
        )
        self.call_log.append({
            'stage': stage,
            'status': 'failed',
            'attempts': self.max_retries,
            'error_type': type(last_error).__name__ if last_error else 'UnknownError',
            'prompt_sha256': hashlib.sha256(prompt.encode('utf-8')).hexdigest(),
        })
        self.fallback_response_count += 1
        return ""
    
    def _parse_llm_response(self, response: str, expected_keys: List[str] = None) -> Optional[Dict]:
        """\n        Robust LLM response parsing with multiple fallback strategies\n        \n        Args:\n            response: Raw LLM response string\n            expected_keys: List of keys that must be present in JSON\n            \n        Returns:\n            Parsed dictionary or None if parsing fails\n        """
        if not response:
            return None
        
        # Strategy 1: Direct JSON parsing
        try:
            result = json.loads(response)
            if expected_keys and all(k in result for k in expected_keys):
                self.parse_success_count += 1
                return result
            elif not expected_keys:
                self.parse_success_count += 1
                return result
        except json.JSONDecodeError:
            pass
        
        # Strategy 2: Extract from ```json``` code blocks
        json_pattern = r'```json\s*\n(.*?)\n```'
        matches = re.findall(json_pattern, response, re.DOTALL)
        if matches:
            for match in matches:
                try:
                    result = json.loads(match)
                    if not expected_keys or all(k in result for k in expected_keys):
                        self.parse_success_count += 1
                        return result
                except json.JSONDecodeError:
                    continue
        
        # Strategy 3: Find any JSON object in response
        json_obj_pattern = r'\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\}'
        matches = re.findall(json_obj_pattern, response, re.DOTALL)
        for match in matches:
            try:
                result = json.loads(match)
                if not expected_keys or all(k in result for k in expected_keys):
                    self.parse_success_count += 1
                    return result
            except json.JSONDecodeError:
                continue
        
        # Strategy 4: Text extraction (degraded mode)
        print("Warning: JSON parsing failed, attempting text extraction")
        self.parse_failure_count += 1
        return self._extract_text_insights(response)
    
    def _extract_text_insights(self, response: str) -> Dict:
        """\n        Extract key information from text when JSON parsing fails\n        \n        Args:\n            response: LLM text response\n            \n        Returns:\n            Dictionary with extracted insights\n        """
        insights = {
            'raw_text': response,
            'parsed_successfully': False
        }
        
        # Extract urgency
        response_lower = response.lower()
        if any(word in response_lower for word in ['critical', 'urgent', 'severe', 'emergency']):
            insights['urgency'] = 'critical'
        elif any(word in response_lower for word in ['concern', 'attention', 'moderate', 'warning']):
            insights['urgency'] = 'attention'
        else:
            insights['urgency'] = 'normal'
        
        # Extract phase
        if 'exploration' in response_lower:
            insights['phase'] = 'exploration'
        elif 'exploitation' in response_lower:
            insights['phase'] = 'exploitation'
        else:
            insights['phase'] = 'balanced'
        
        # Extract recommendations keywords
        recommendations = []
        if re.search(r'increase.*diversity', response_lower):
            recommendations.append("increase_diversity")
        if 'stagnation' in response_lower:
            recommendations.append("address_stagnation")
        if re.search(r'(boost|increase|enhance).*competition', response_lower):
            recommendations.append("increase_competition")
        if re.search(r'(boost|increase|enhance).*cooperation', response_lower):
            recommendations.append("increase_cooperation")
        
        insights['recommendations'] = recommendations if recommendations else ["maintain_strategy"]
        insights['diagnosis'] = "Automated text extraction (JSON parse failed)"
        
        return insights
    
    def _validate_and_constrain_parameters(self, params: Dict) -> Dict:
        """\n        Validate and constrain LLM-suggested parameters to safe ranges\n        \n        Args:\n            params: Parameter dictionary from LLM\n            \n        Returns:\n            Validated and constrained parameter dictionary\n        """
        validated = {}
        warnings_list = []
        
        # Cooperation weight: [0, 1]
        if 'cooperation_weight' in params:
            val = params['cooperation_weight']
            if not (0 <= val <= 1):
                warnings_list.append(f"cooperation_weight {val:.3f} out of range [0,1], clamping")
                val = np.clip(val, 0, 1)
            validated['cooperation_weight'] = float(val)
        
        # Competition weight: [0, 1]
        if 'competition_weight' in params:
            val = params['competition_weight']
            if not (0 <= val <= 1):
                warnings_list.append(f"competition_weight {val:.3f} out of range [0,1], clamping")
                val = np.clip(val, 0, 1)
            validated['competition_weight'] = float(val)
        
        # Constraint: cooperation + competition should ≈ 1
        if 'cooperation_weight' in validated and 'competition_weight' in validated:
            total = validated['cooperation_weight'] + validated['competition_weight']
            if abs(total - 1.0) > 0.15:  # Allow 15% tolerance
                warnings_list.append(f"cooperation + competition = {total:.3f}, normalizing to 1.0")
                validated['cooperation_weight'] /= total
                validated['competition_weight'] /= total
        
        # Elimination intensity: [0.5, 2.0]
        if 'elimination_intensity' in params:
            val = params['elimination_intensity']
            if not (0.5 <= val <= 2.0):
                warnings_list.append(f"elimination_intensity {val:.3f} out of range [0.5,2], clamping")
                val = np.clip(val, 0.5, 2.0)
            validated['elimination_intensity'] = float(val)
        
        # Help frequency scale: [0.5, 2.0]
        if 'help_frequency_scale' in params:
            val = params['help_frequency_scale']
            if not (0.5 <= val <= 2.0):
                warnings_list.append(f"help_frequency_scale {val:.3f} out of range [0.5,2], clamping")
                val = np.clip(val, 0.5, 2.0)
            validated['help_frequency_scale'] = float(val)
        
        # Print warnings if any
        for warning in warnings_list:
            print(f"  ⚠️  Parameter Validation: {warning}")
        
        return validated
    
    def analyze_problem(self, func_name: str, dim: int, 
                       bounds: Tuple[float, float]) -> Dict:
        """\n        Analyze optimization problem characteristics (Decision Point 1)\n        \n        Args:\n            func_name: Benchmark function name\n            dim: Problem dimensionality\n            bounds: Search space boundaries\n            \n        Returns:\n            Dictionary containing:\n                - function_type: Problem classification\n                - difficulty: Estimated difficulty level\n                - recommendations: Initial parameter suggestions\n        """
        system_prompt = """You are an expert in evolutionary optimization with deep knowledge of:\n1. CCCA (Candidates Cooperation and Competition Algorithm)\n2. Benchmark test functions (CEC, Rastrigin, Ackley, Sphere, Rosenbrock, etc.)\n3. Parameter tuning for population-based metaheuristics\n\n**CCCA Algorithm Overview:**\nCCCA is a population-based algorithm with cooperation and competition mechanisms:\n- **Key Parameters:**\n  * N_pop: Population size (20-100) - controls exploration breadth\n  * omega_range: Learning ability range [0.1, 0.9] - individual adaptation strength\n  * z_elimination: Elimination count (5-20) - diversity maintenance intensity\n  * theta: Self-learning rate (0.3-0.8) - individual improvement intensity\n  * sigma: Cooperation intensity (0.2-0.6) - social learning strength\n\n**Parameter Guidelines:**\n- High-dimensional (d>50): Larger population (N_pop=70-100), higher elimination (z=12-18)\n- Multimodal: Higher elimination (z=15-20) to maintain diversity and escape local optima\n- Unimodal: Moderate population (N_pop=30-50), lower elimination (z=5-10) for fast convergence\n- Separable: Can use smaller population, focus on exploitation\n- Non-separable: Need larger population, balance exploration-exploitation\n\n**Common Benchmark Functions:**\n- Sphere, Ellipsoid: Unimodal, separable, easy\n- Rosenbrock: Unimodal, non-separable, medium (valley structure)\n- Rastrigin, Ackley: Highly multimodal, many local optima, hard\n- Griewank: Multimodal but becomes easier in high dimensions\n- Schwefel: Highly multimodal, deceptive, very hard\n\nProvide expert-level analysis with specific, actionable recommendations."""

        # Few-shot examples for better LLM performance
        few_shot_examples = """\n**Example 1: Rastrigin Function**\nProblem: Rastrigin, dim=30, bounds=[-5.12, 5.12]\nAnalysis:\n{\n    "function_type": "highly_multimodal",\n    "difficulty": "hard",\n    "characteristics": ["many local optima (~10^30)", "cosine modulation", "separable before rotation"],\n    "recommendations": {\n        "N_pop": 60,\n        "omega_range": [0.1, 0.9],\n        "z_elimination": 15,\n        "rationale": "Rastrigin has numerous local optima. Large population (60) explores broadly, high elimination (15) maintains diversity to avoid premature convergence. Full omega range allows adaptive learning."\n    }\n}\n\n**Example 2: Sphere Function**\nProblem: Sphere, dim=50, bounds=[-100, 100]\nAnalysis:\n{\n    "function_type": "unimodal",\n    "difficulty": "easy",\n    "characteristics": ["convex", "separable", "single optimum", "smooth gradient"],\n    "recommendations": {\n        "N_pop": 40,\n        "omega_range": [0.3, 0.7],\n        "z_elimination": 8,\n        "rationale": "Sphere is unimodal and separable. Moderate population (40) sufficient, low elimination (8) for fast convergence. Narrower omega range focuses on exploitation."\n    }\n}\n\n**Example 3: Rosenbrock Function**\nProblem: Rosenbrock, dim=30, bounds=[-30, 30]\nAnalysis:\n{\n    "function_type": "unimodal",\n    "difficulty": "medium",\n    "characteristics": ["narrow valley", "non-separable", "flat regions", "difficult to navigate"],\n    "recommendations": {\n        "N_pop": 50,\n        "omega_range": [0.2, 0.8],\n        "z_elimination": 10,\n        "rationale": "Rosenbrock has narrow curved valley requiring careful navigation. Medium population (50), moderate elimination (10) balances exploration of valley with convergence along it."\n    }\n}\n\n**Example 4: Ackley Function**\nProblem: Ackley, dim=20, bounds=[-32, 32]\nAnalysis:\n{\n    "function_type": "highly_multimodal",\n    "difficulty": "hard",\n    "characteristics": ["exponential structure", "many local optima", "nearly flat outer region"],\n    "recommendations": {\n        "N_pop": 55,\n        "omega_range": [0.1, 0.9],\n        "z_elimination": 14,\n        "rationale": "Ackley combines global exponential structure with local sinusoidal modulation. Medium-large population (55) with high elimination (14) maintains diversity while navigating deceptive landscape."\n    }\n}\n"""

        prompt = f"""{few_shot_examples}

**Now analyze this problem following the same format:**

**Problem Specification:**
- Function Name: {func_name}
- Dimensionality: {dim}
- Search Bounds: {bounds}

**Your Task:**
1. Identify function type and key characteristics
2. Assess difficulty considering dimensionality
3. Recommend CCCA parameters with clear rationale
4. Consider dimension-specific adjustments

**Output Format (JSON only, no extra text):**
{{
    "function_type": "<unimodal|multimodal|highly_multimodal>",
    "difficulty": "<easy|medium|hard|very_hard>",
    "characteristics": ["<characteristic1>", "<characteristic2>", "<characteristic3>"],
    "recommendations": {{
        "N_pop": <integer 20-100>,
        "omega_range": [<float 0.1-0.9>, <float 0.1-0.9>],
        "z_elimination": <integer 5-20>,
        "rationale": "<detailed explanation>"
    }}
}}

Provide ONLY the JSON object, no additional text."""
        
        if self.use_api:
            response = self._call_llm(
                prompt, system_prompt, "json", stage="problem_analysis"
            )
            result = self._parse_llm_response(
                response, 
                expected_keys=["function_type", "difficulty", "recommendations"]
            )
            if result and result.get('parsed_successfully', True):
                return result
        
        # Rule-based fallback
        self.fallback_response_count += 1
        return self._rule_based_analysis(func_name, dim)
    
    def _rule_based_analysis(self, func_name: str, dim: int) -> Dict:
        """Rule-based problem analysis fallback"""
        func_lower = func_name.lower()
        
        # Function classification
        if func_lower in ['sphere', 'ellipsoid', 'bent_cigar']:
            func_type = "unimodal"
            difficulty = "easy" if dim <= 30 else "medium"
            N_pop = 30
            z_elimination = 8
        elif func_lower in ['rastrigin', 'ackley', 'griewank']:
            func_type = "highly_multimodal"
            difficulty = "hard" if dim >= 30 else "medium"
            N_pop = 50
            z_elimination = 12
        else:
            func_type = "multimodal"
            difficulty = "medium"
            N_pop = 40
            z_elimination = 10
        
        omega_range = [0.1, 0.9]
        
        return {
            "function_type": func_type,
            "difficulty": difficulty,
            "characteristics": [f"{dim}-dimensional", func_type],
            "recommendations": {
                "N_pop": N_pop,
                "omega_range": omega_range,
                "z_elimination": z_elimination,
                "rationale": f"Standard configuration for {func_type} function"
            }
        }
    
    def diagnose_state(self, 
                      population: np.ndarray,
                      fitness: np.ndarray,
                      iteration: int,
                      max_iter: int,
                      best_fitness: float,
                      diversity: float,
                      stagnation_count: int,
                      kg_context: Dict = None,
                      landscape_context: Dict = None, # NEW: Add landscape context
                      global_optimum: float = None) -> Dict:
        """\n        Diagnose current optimization state (Decision Point 2)\n        \n        Args:\n            population: Current population array\n            fitness: Fitness values\n            iteration: Current iteration number\n            max_iter: Maximum iterations\n            best_fitness: Best fitness value found\n            diversity: Population diversity measure\n            stagnation_count: Number of stagnant iterations\n            kg_context: Knowledge graph context (historical patterns and recommendations)\n            \n        Returns:\n            Diagnosis dictionary containing:\n                - diagnosis: Summary description\n                - issues: List of identified problems\n                - phase: Current optimization phase\n                - urgency: Issue severity level\n                - recommendations: Suggested actions\n        """
        # Calculate statistics
        f_mean = np.mean(fitness)
        f_std = np.std(fitness)
        iter_ratio = iteration / max_iter
        fitness_range = np.max(fitness) - np.min(fitness)
        
        # ===== IMPROVEMENT: Track fitness history for trend analysis =====
        self.fitness_history.append(best_fitness)
        if len(self.fitness_history) > 1000:  # Limit memory
            self.fitness_history = self.fitness_history[-500:]
        
        # Store global optimum if provided
        if global_optimum is not None:
            self.global_optimum = global_optimum
        
        # ===== IMPROVEMENT: Check if near global optimum =====
        if self.global_optimum is not None:
            relative_error = abs(best_fitness - self.global_optimum) / (abs(self.global_optimum) + 1e-10)
            if relative_error < 0.01:  # Within 1% of global optimum
                return {
                    "diagnosis": f"Near-optimal solution found (error: {relative_error*100:.4f}%)",
                    "issues": ["None - optimization successful"],
                    "phase": "converged",
                    "urgency": "normal",
                    "recommendations": ["Maintain current solution", "Consider early termination"],
                    "trend": "optimal"
                }
        
        # ===== IMPROVEMENT: Calculate improvement trend =====
        improvement_rate = 0.0
        is_improving = False
        if len(self.fitness_history) >= 50:
            past_fitness = self.fitness_history[-50]
            if past_fitness != 0 and past_fitness > best_fitness:
                improvement_rate = (past_fitness - best_fitness) / abs(past_fitness)
                is_improving = improvement_rate > 0.01  # >1% improvement in last 50 iters
        
        # Build history context
        context_history = ""
        if hasattr(self, 'strategy_history') and self.strategy_history:
            recent_history = self.strategy_history[-3:]  # Last 3 diagnoses
            if recent_history:
                context_history = "\n**Recent Optimization History:**\n"
                for i, record in enumerate(recent_history, 1):
                    diag = record.get('diagnosis', {})
                    strat = record.get('strategy', {})
                    outcome = record.get('outcome', {})
                    context_history += f"\n{i}. Previous State (Iter {record.get('iteration', 'N/A')}):\n"
                    context_history += f"   Issues: {diag.get('issues', ['N/A'])}\n"
                    context_history += f"   Action: {strat.get('strategy', 'N/A')}\n"
                    context_history += f"   Result: {'Improved' if outcome.get('improved', False) else 'No significant change'}\n"
        
        system_prompt = """You are an expert in diagnosing evolutionary algorithm behavior with deep understanding of:\n- Population dynamics and convergence patterns\n- Diversity loss and premature convergence detection\n- Stagnation causes and remedies\n- Exploration-exploitation balance\n\n**Key Diagnostic Patterns:**\n\n1. **Premature Convergence:**\n   - Symptoms: diversity < 0.1, low fitness variance, early in optimization\n   - Causes: Excessive exploitation, insufficient diversity maintenance\n   - Urgency: CRITICAL - immediate intervention needed\n\n2. **Stagnation:**\n   - Symptoms: No improvement > 20 iterations, moderate/high diversity\n   - Causes: Search not finding better regions, ineffective operators\n   - Urgency: CRITICAL if >30 iterations, ATTENTION if 20-30\n\n3. **Slow Convergence:**\n   - Symptoms: High diversity, small improvements, late stage\n   - Causes: Excessive exploration, insufficient exploitation\n   - Urgency: ATTENTION\n\n4. **Healthy Progress:**\n   - Symptoms: Steady improvement, moderate diversity, balanced phases\n   - Urgency: NORMAL\n\n**Phase Identification:**\n- **Exploration** (Early, iter < 30%): High diversity, broad search\n- **Balanced** (Mid, 30-70%): Moderate diversity, refinement begins\n- **Exploitation** (Late, > 70%): Low diversity (acceptable), fine-tuning\n\n**Historical Context Importance:**\n- Track trends: Is diversity increasing or decreasing?\n- Learn from actions: Did previous recommendations help?\n- Avoid repetition: Don't suggest ineffective strategies again

Provide expert diagnosis with historical awareness and actionable recommendations."""

        # Build knowledge graph context section
        kg_section = ""
        if kg_context:
            kg_section = "\n**Knowledge Graph Insights (Historical Patterns):**\n"
            kg_section += kg_context.get('patterns_summary', 'No patterns available.')
            
            if kg_context.get('recommended_actions'):
                kg_section += "\n\n**Historically Effective Actions for Similar States:**"
                for action in kg_context['recommended_actions'][:3]:
                    kg_section += f"\n- {action.get('strategy', 'unknown')} (effectiveness: {action.get('effectiveness', 0):.3f})"
            kg_section += "\n"

        # --- NEW: Build Landscape Analysis Section ---
        landscape_section = ""
        if landscape_context:
            landscape_section = "\n**Adaptive Landscape Analysis (Local Area):**\n"
            landscape_section += f"- Local Ruggedness: {landscape_context.get('ruggedness', 0):.3f}\n"
            landscape_section += f"- Modality Score: {landscape_context.get('modality_score', 0):.3f} (higher indicates more peaks)\n"
            landscape_section += f"- Is Local Optimum: {'Yes' if landscape_context.get('is_local_optimum') else 'No'}\n"

        prompt = f"""{context_history}\n{kg_section}\n{landscape_section}\n**Current Optimization State:**\n- Iteration Progress: {iteration}/{max_iter} ({iter_ratio*100:.1f}%)\n- Best Fitness: {best_fitness:.6e}\n- Mean Fitness: {f_mean:.6e}\n- Fitness Std Dev: {f_std:.6e}\n- Fitness Range: {fitness_range:.6e}\n- Population Diversity: {diversity:.4f}\n- Stagnation Count: {stagnation_count} iterations\n\n**Your Diagnostic Task:**\n1. Analyze current state against historical trend\n2. Identify root causes of any issues (not just symptoms)\n3. Determine if this is normal for current phase or problematic\n4. Prioritize most urgent issues\n5. Provide specific, actionable recommendations\n6. Avoid repeating ineffective past recommendations\n\n**Output Format (JSON only, no extra text):**\n{{\n    "diagnosis": "<concise 1-2 sentence summary>",\n    "issues": ["<issue1 with severity>", "<issue2 with severity>"],\n    "phase": "exploration|balanced|exploitation",\n    "urgency": "normal|attention|critical",\n    "recommendations": ["<specific action1>", "<specific action2>", "<specific action3>"],\n    "trend": "improving|stable|degrading"\n}}\n\nProvide ONLY the JSON object."""
        
        if self.use_api:
            response = self._call_llm(
                prompt, system_prompt, "json", stage="state_diagnosis"
            )
            result = self._parse_llm_response(
                response,
                expected_keys=["diagnosis", "phase", "urgency"]
            )
            if result and result.get('parsed_successfully', True):
                return result
        
        # Rule-based fallback
        self.fallback_response_count += 1
        return self._rule_based_diagnosis(iter_ratio, diversity, stagnation_count, f_std)
    
    def _rule_based_diagnosis(self, iter_ratio: float, diversity: float, 
                             stagnation_count: int, f_std: float) -> Dict:
        """Rule-based state diagnosis fallback with improved logic"""
        issues = []
        recommendations = []
        urgency = "normal"
        
        # ===== IMPROVEMENT: Check if near global optimum first =====
        if self.global_optimum is not None and len(self.fitness_history) > 0:
            current_best = self.fitness_history[-1]
            relative_error = abs(current_best - self.global_optimum) / (abs(self.global_optimum) + 1e-10)
            if relative_error < 0.01:  # Within 1% of global optimum
                return {
                    "diagnosis": f"Optimization converged to near-optimal solution (error: {relative_error*100:.4f}%)",
                    "issues": ["None - optimization successful"],
                    "phase": "converged",
                    "urgency": "normal",
                    "recommendations": ["Solution is near-optimal", "Consider early termination"],
                    "trend": "optimal"
                }
        
        # ===== IMPROVEMENT: Check improvement trend =====
        is_improving = False
        improvement_rate = 0.0
        if len(self.fitness_history) >= 50:
            past_fitness = self.fitness_history[-50]
            current_best = self.fitness_history[-1]
            if past_fitness != 0 and past_fitness > current_best:
                improvement_rate = (past_fitness - current_best) / abs(past_fitness)
                is_improving = improvement_rate > 0.01  # >1% improvement in last 50 iters
        
        # ===== IMPROVEMENT: Dynamic diversity threshold based on phase =====
        # Later phases allow lower diversity (natural convergence)
        expected_min_diversity = max(0.05, 0.3 * (1 - iter_ratio))  # Decreases over time
        
        # Diversity checks with dynamic threshold
        if diversity < expected_min_diversity:
            if is_improving:
                # Low diversity but still improving - this is OK
                issues.append(f"Low diversity ({diversity:.4f}) but optimization is progressing")
                urgency = "attention"  # Not critical if improving
            elif iter_ratio > 0.7:
                # Late stage, low diversity is acceptable
                issues.append("Late-stage convergence (expected behavior)")
                urgency = "normal"
            else:
                issues.append("Severe loss of diversity - premature convergence risk")
                recommendations.append("Increase exploration: boost competition weight")
                urgency = "critical"
        elif diversity < 0.2 and not is_improving:
            issues.append("Low population diversity detected")
            recommendations.append("Consider increasing elimination intensity")
            urgency = "attention"
        
        # Stagnation checks - BUT consider improvement trend
        if stagnation_count > 20:
            if is_improving:
                # Short-term stagnation but long-term improvement
                issues.append(f"Minor stagnation ({stagnation_count} iters) but long-term progress OK")
                if urgency == "normal":
                    urgency = "attention"
            else:
                issues.append(f"Extended stagnation: {stagnation_count} iterations")
                recommendations.append("Apply strong perturbation mechanisms")
                urgency = "critical"
        elif stagnation_count > 10:
            issues.append("Moderate stagnation detected")
            recommendations.append("Enhance competition-based search")
            if urgency == "normal":
                urgency = "attention"
        
        # Fitness variance check
        if f_std < 1e-10:
            if self.global_optimum is not None:
                # Check if converged to optimum
                current_best = self.fitness_history[-1] if self.fitness_history else float('inf')
                if abs(current_best - self.global_optimum) / (abs(self.global_optimum) + 1e-10) < 0.05:
                    issues.append("Converged to near-optimal region")
                    urgency = "normal"
                else:
                    issues.append("Fitness variance near zero - population converged")
                    recommendations.append("Consider restart or diversity injection")
                    urgency = "critical"
            else:
                issues.append("Fitness variance near zero - population converged")
                recommendations.append("Consider restart or diversity injection")
                if urgency == "normal":
                    urgency = "attention"
        
        # Phase determination
        if iter_ratio < 0.3:
            phase = "exploration"
        elif iter_ratio < 0.7:
            phase = "balanced"
        else:
            phase = "exploitation"
        
        # Map to paper's 5 macro-strategies (Section III-C)
        # Strategies: 0=Exploration, 1=Exploitation, 2=Diversification, 3=Intensification, 4=Restart
        if urgency == "critical" and stagnation_count > 15:
            recommended_strategy = "Restart"
        elif diversity < 0.15 and not is_improving:
            recommended_strategy = "Diversification"
        elif iter_ratio > 0.7 and is_improving:
            recommended_strategy = "Intensification"
        elif iter_ratio < 0.3:
            recommended_strategy = "Exploration"
        else:
            recommended_strategy = "Exploitation"
        
        # ===== IMPROVEMENT: Add trend info to diagnosis =====
        trend_info = ""
        if is_improving:
            trend_info = f" [Improving: {improvement_rate*100:.2f}% in last 50 iters]"
        
        diagnosis = f"Optimization in {phase} phase.{trend_info} "
        diagnosis += ", ".join(issues) if issues else "System operating normally"
        
        if not recommendations:
            recommendations = ["Maintain current strategy"]
        
        return {
            "diagnosis": diagnosis,
            "issues": issues if issues else ["No critical issues detected"],
            "phase": phase,
            "urgency": urgency,
            "recommendations": recommendations,
            "recommended_strategy": recommended_strategy,
            "trend": "improving" if is_improving else ("stable" if stagnation_count < 10 else "stagnating")
        }
    
    def generate_strategy(self, 
                         diagnosis: Dict,
                         current_params: Dict) -> Dict:
        """\n        Generate strategic parameter adjustments (Decision Point 3)\n        \n        Args:\n            diagnosis: Diagnosis results from diagnose_state()\n            current_params: Current CCCA parameters\n            \n        Returns:\n            Strategy dictionary containing:\n                - strategy: Strategy description\n                - parameter_adjustments: Specific parameter changes\n                - reason: Rationale for adjustments\n                - confidence: Confidence level (0-1)\n        """
        system_prompt = """You are an expert in adaptive optimization strategy control.\nYour task is to generate parameter adjustments for the CCCA algorithm based on diagnostic information.\n\n**CCCA Parameters:**\n- cooperation_weight: [0, 1] - Emphasis on cooperative learning\n- competition_weight: [0, 1] - Emphasis on competitive search\n- elimination_intensity: [0.5, 2.0] - Strength of elimination mechanism\n- help_frequency_scale: [0.5, 2.0] - Frequency of helping mechanism\n\n**Strategic Principles:**\n**Strategy-to-DE Parameter Mapping:**\nThe CCCA framework uses a jSO-style differential evolution mechanism internally.\nYour strategy parameters are mapped to DE parameters as follows:\n- cooperation_weight → Higher values increase CR (crossover rate), focusing on inheriting good traits\n- competition_weight → Higher values increase F (mutation factor), enabling broader exploration\n- elimination_intensity → Controls diversity maintenance through worst-individual replacement\n\n**Recommended Adjustments by Scenario:**\n- Premature convergence (low diversity): cooperation=0.3, competition=0.7, elimination=1.5\n- Stagnation (no improvement): cooperation=0.2, competition=0.8, elimination=2.0\n- Good progress: maintain current or slight adjustment\n- Exploitation phase: cooperation=0.6-0.7, competition=0.3-0.4, elimination=0.8\n- Exploration phase: cooperation=0.3-0.4, competition=0.6-0.7, elimination=1.2\n\nProvide well-reasoned, balanced adjustments with clear rationale."""

        prompt = f"""Generate optimization strategy based on diagnostics:

**Current Diagnosis:**
{json.dumps(convert_to_serializable(diagnosis), indent=2)}

**Current Parameters:**
{json.dumps(convert_to_serializable(current_params), indent=2)}

**Strategy Generation Task:**
Propose parameter adjustments to address identified issues and optimize performance.

**Output Format (JSON):**
```json
{{
    "strategy": "<strategy description>",
    "parameter_adjustments": {{
        "cooperation_weight": <float in [0, 1]>,
        "competition_weight": <float in [0, 1]>,
        "elimination_intensity": <float in [0.5, 2.0]>,
        "help_frequency_scale": <float in [0.5, 2.0]>
    }},
    "reason": "<detailed rationale>",
    "confidence": <float in [0, 1]>
}}
```

Ensure cooperation_weight + competition_weight ≈ 1.0
Provide strategy in valid JSON format."""
        
        if self.use_api:
            response = self._call_llm(
                prompt, system_prompt, "json", stage="strategy_generation"
            )
            result = self._parse_llm_response(
                response,
                expected_keys=["parameter_adjustments"]
            )
            if result and "parameter_adjustments" in result:
                # Validate and constrain parameters
                result["parameter_adjustments"] = self._validate_and_constrain_parameters(
                    result["parameter_adjustments"]
                )
                return result
        
        # Rule-based fallback
        self.fallback_response_count += 1
        return self._rule_based_strategy(diagnosis)
    
    def _rule_based_strategy(self, diagnosis: Dict) -> Dict:
        """Rule-based strategy generation fallback"""
        urgency = diagnosis.get('urgency', 'normal')
        phase = diagnosis.get('phase', 'balanced')
        issues = diagnosis.get('issues', [])
        
        # Default parameters
        cooperation_weight = 0.5
        competition_weight = 0.5
        elimination_intensity = 1.0
        help_frequency_scale = 1.0
        strategy = "Balanced exploration-exploitation"
        reason = "Standard balanced strategy"
        confidence = 0.7
        
        # Adjust based on urgency
        if urgency == "critical":
            if "diversity" in str(issues).lower():
                cooperation_weight = 0.3
                competition_weight = 0.7
                elimination_intensity = 1.5
                strategy = "Aggressive diversity recovery"
                reason = "Critical diversity loss requires strong exploration boost"
                confidence = 0.9
            elif "stagnation" in str(issues).lower():
                competition_weight = 0.8
                cooperation_weight = 0.2
                elimination_intensity = 2.0
                strategy = "Anti-stagnation intensive search"
                reason = "Extended stagnation requires maximum competition and elimination"
                confidence = 0.85
        
        elif phase == "exploration":
            cooperation_weight = 0.4
            competition_weight = 0.6
            elimination_intensity = 1.2
            help_frequency_scale = 0.8
            strategy = "Exploration-focused strategy"
            reason = "Early phase benefits from competitive exploration"
            confidence = 0.8
            
        elif phase == "exploitation":
            cooperation_weight = 0.6
            competition_weight = 0.4
            elimination_intensity = 0.8
            help_frequency_scale = 1.2
            strategy = "Exploitation-focused refinement"
            reason = "Late phase emphasizes cooperative fine-tuning"
            confidence = 0.8
        
        return {
            "strategy": strategy,
            "parameter_adjustments": {
                "cooperation_weight": cooperation_weight,
                "competition_weight": competition_weight,
                "elimination_intensity": elimination_intensity,
                "help_frequency_scale": help_frequency_scale
            },
            "reason": reason,
            "confidence": confidence
        }
    
    def record_strategy_outcome(self, strategy: Dict, outcome: Dict):
        """\n        Record strategy application outcome for pattern learning\n        \n        Args:\n            strategy: Applied strategy parameters\n            outcome: Resulting performance metrics\n        """
        self.strategy_history.append({
            "strategy": strategy,
            "outcome": outcome
        })
        
        # Enforce history size limit (rolling window)
        if len(self.strategy_history) > self.max_history_size:
            self.strategy_history = self.strategy_history[-self.max_history_size:]
        
        # Identify successful patterns
        if outcome.get('fitness_improvement', 0) > 0:
            self.successful_patterns.append({
                "strategy": strategy,
                "improvement": outcome['fitness_improvement'],
                "context": outcome.get('context', {})
            })
            
            # Enforce pattern size limit
            if len(self.successful_patterns) > self.max_history_size:
                # Keep highest improvement patterns
                self.successful_patterns.sort(key=lambda x: x['improvement'], reverse=True)
                self.successful_patterns = self.successful_patterns[:self.max_history_size]
    
    def retrieve_similar_successful_strategy(self, current_diagnosis: Dict) -> Optional[Dict]:
        """\n        Retrieve similar successful strategy from history\n        \n        Args:\n            current_diagnosis: Current diagnostic information\n            \n        Returns:\n            Similar successful strategy if found, None otherwise\n        """
        if not self.successful_patterns:
            return None
        
        current_phase = current_diagnosis.get('phase', 'balanced')
        current_urgency = current_diagnosis.get('urgency', 'normal')
        
        # Find patterns matching current context
        matching_patterns = [
            p for p in self.successful_patterns
            if p['context'].get('phase') == current_phase
        ]
        
        if matching_patterns:
            # Return best performing match
            best_pattern = max(matching_patterns, key=lambda x: x['improvement'])
            return best_pattern['strategy']
        
        return None
    
    def generate_report(self, 
                       best_fitness: float,
                       convergence_history: List[float],
                       strategy_timeline: List[Dict],
                       total_iterations: int) -> str:
        """\n        Generate comprehensive optimization report (Decision Point 4 - Enhanced)\n        \n        Args:\n            best_fitness: Final best fitness value\n            convergence_history: Fitness history over iterations\n            strategy_timeline: History of strategy adjustments\n            total_iterations: Total number of iterations\n            \n        Returns:\n            Formatted optimization report\n        """
        if not convergence_history:
            return "No optimization history available"
        
        # Calculate statistics
        initial_fitness = convergence_history[0]
        improvement = initial_fitness - best_fitness
        improvement_ratio = (improvement / abs(initial_fitness) * 100) if initial_fitness != 0 else 0
        
        # Identify major improvement points
        major_improvements = []
        for i in range(1, len(convergence_history)):
            if abs(convergence_history[i] - convergence_history[i-1]) > improvement * 0.1:
                major_improvements.append((i, convergence_history[i]))
        
        # Generate LLM-enhanced report
        if self.use_api and strategy_timeline:
            system_prompt = """You are an expert in optimization analysis.\nGenerate a comprehensive, professional optimization report analyzing the convergence behavior, \nstrategy effectiveness, and key success factors."""

            prompt = f"""Generate an optimization analysis report:

**Performance Metrics:**
- Final Best Fitness: {best_fitness:.6e}
- Initial Fitness: {initial_fitness:.6e}
- Total Improvement: {improvement:.6e} ({improvement_ratio:.2f}%)
- Total Iterations: {total_iterations}
- Major Improvement Points: {[i for i, _ in major_improvements[:5]]}

**Strategy Adjustment History (last 10):**
{json.dumps(convert_to_serializable(strategy_timeline[-10:]), indent=2)}

**Report Sections Required:**
1. **Executive Summary**: Brief overview of optimization outcome
2. **Convergence Analysis**: Analysis of convergence behavior and patterns
3. **Strategy Effectiveness**: Evaluation of adaptive strategy adjustments
4. **Key Success Factors**: Identification of critical success elements
5. **Recommendations**: Suggestions for similar future optimizations

Provide a professional, analytical report."""

            llm_analysis = self._call_llm(
                prompt, system_prompt, "text", stage="report_generation"
            )
            if llm_analysis:
                report = f"""\n{'='*70}\nLLM-ENHANCED OPTIMIZATION REPORT\n{'='*70}\n\n{llm_analysis}\n\n{'='*70}\nNUMERICAL STATISTICS\n{'='*70}\n- Best Fitness Achieved: {best_fitness:.6e}\n- Total Improvement: {improvement:.6e} ({improvement_ratio:.2f}%)\n- Iterations Completed: {total_iterations}\n- Strategy Adjustments: {len(strategy_timeline)}\n- Successful Patterns Identified: {len(self.successful_patterns)}\n{'='*70}\n"""
                return report
        
        # Fallback: Generate basic report
        report = f"""\n{'='*70}\nOPTIMIZATION REPORT\n{'='*70}\n\nFINAL RESULTS:\n- Best Fitness: {best_fitness:.6e}\n- Initial Fitness: {initial_fitness:.6e}\n- Total Improvement: {improvement:.6e} ({improvement_ratio:.2f}%)\n- Iterations: {total_iterations}\n\nKEY IMPROVEMENT POINTS:\n"""
        for iter_num, fitness in major_improvements[:5]:
            report += f"  • Iteration {iter_num}: {fitness:.6e}\n"
        
        convergence_type = "Rapid convergence" if len(major_improvements) < 5 else "Gradual convergence"
        report += f"\nCONVERGENCE PATTERN: {convergence_type}\n"
        report += f"STRATEGY ADJUSTMENTS: {len(strategy_timeline)} adaptive changes\n"
        report += f"SUCCESSFUL PATTERNS: {len(self.successful_patterns)} identified\n"
        report += f"\n{'='*70}\n"
        
        return report
    
    def get_usage_statistics(self) -> Dict:
        """\n        Get LLM usage statistics and cost information.\n\n        ``request_attempts`` counts every HTTP attempt, including failed\n        retries; ``successful_calls`` counts successful provider responses.\n        """
        # Pricing (approximate, as of 2025)
        pricing = {
            'gpt-4': 0.03 / 1000,           # $0.03 per 1K tokens
            'gpt-4-turbo': 0.01 / 1000,      # $0.01 per 1K tokens
            'gpt-4o': 0.005 / 1000,          # $0.005 per 1K tokens
            'gpt-4o-mini': 0.00015 / 1000,   # $0.00015 per 1K tokens
            'gpt-3.5-turbo': 0.0005 / 1000,  # $0.0005 per 1K tokens
        }
        
        # Determine pricing rate
        price_per_token = pricing.get('gpt-4o-mini', 0.0002 / 1000)  # Default
        for model_key in pricing:
            if model_key in self.model.lower():
                price_per_token = pricing[model_key]
                break
        
        estimated_cost = self.total_tokens_used * price_per_token
        
        return {
            'api_calls': self.request_attempts,
            'request_attempts': self.request_attempts,
            'successful_calls': self.api_call_count,
            'failed_attempts': self.failed_attempts,
            'total_tokens': self.total_tokens_used,
            'input_tokens': self.total_input_tokens,
            'output_tokens': self.total_output_tokens,
            'estimated_cost_usd': round(estimated_cost, 4),
            'budget_remaining_calls': max(0, self.max_api_calls - self.request_attempts),
            'budget_remaining_attempts': max(0, self.max_api_calls - self.request_attempts),
            'model': self.model,
            'cost_per_call_avg': round(estimated_cost / max(1, self.api_call_count), 6),
            'api_available': bool(self.api_key),
            'use_api': bool(self.use_api),
            'parse_successes': self.parse_success_count,
            'parse_failures': self.parse_failure_count,
            'fallback_responses': self.fallback_response_count,
            'call_log': list(self.call_log),
        }
    
    def print_usage_report(self):
        """Print a formatted usage statistics report"""
        stats = self.get_usage_statistics()
        
        print("\n" + "="*70)
        print("  LLM API Usage Report")
        print("="*70)
        print(f"Model:                {stats['model']}")
        print(f"Request Attempts:     {stats['request_attempts']:,}")
        print(f"Successful Responses:  {stats['successful_calls']:,}")
        print(f"Failed Attempts:      {stats['failed_attempts']:,}")
        print(f"Total Tokens:         {stats['total_tokens']:,}")
        print(f"Estimated Cost:       ${stats['estimated_cost_usd']:.4f} USD")
        print(f"Avg Cost per Call:    ${stats['cost_per_call_avg']:.6f} USD")
        print(f"Budget Remaining:     {stats['budget_remaining_attempts']:,} attempts")
        print("="*70 + "\n")

