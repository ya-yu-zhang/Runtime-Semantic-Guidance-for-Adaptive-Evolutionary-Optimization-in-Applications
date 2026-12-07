"""
Decision Logger for SLIM-SACCCA Framework
===========================================

This module provides a structured logging system to capture the decision-making
process of the LLM orchestrator, turning the 'black-box' optimization into a
'glass-box' for better analysis and interpretability.

Author: SLIM-SACCCA Research Team
Date: 2024-12-01
"""

import json
from pathlib import Path
from datetime import datetime
from typing import List, Dict, Any

class DecisionLogger:
    """A logger for capturing detailed LLM decision points during optimization."""

    def __init__(self, log_dir: str = 'logs/decisions'):
        """
        Initializes the logger.

        Args:
            log_dir: The directory to save log files.
        """
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.session_id = datetime.now().strftime('%Y%m%d_%H%M%S')
        self.log_data: List[Dict[str, Any]] = []

    def log_decision(
        self,
        iteration: int,
        trigger: str,
        prompt_input: Dict,
        llm_response: Dict,
        outcome: Dict
    ):
        """
        Records a single decision event.

        Args:
            iteration: The current iteration number.
            trigger: The reason for the LLM invocation (e.g., 'stagnation').
            prompt_input: The data sent to the LLM as context.
            llm_response: The full response from the LLM, including any chain-of-thought.
            outcome: The result of applying the LLM's strategy.
        """
        decision_record = {
            'timestamp': datetime.now().isoformat(),
            'iteration': iteration,
            'trigger': trigger,
            'context': prompt_input,
            'llm_analysis': llm_response,
            'outcome': outcome
        }
        self.log_data.append(decision_record)

    def save_log(self, filename: str = None):
        """
        Saves all recorded decisions to a JSON file.

        Args:
            filename: Optional custom filename. If None, a default is used.
        """
        if not self.log_data:
            print("[DecisionLogger] No decisions to log.")
            return

        if filename is None:
            filename = f"decision_log_{self.session_id}.json"
        
        log_path = self.log_dir / filename

        try:
            with open(log_path, 'w', encoding='utf-8') as f:
                json.dump(self.log_data, f, indent=2, default=str)
            print(f"[DecisionLogger] Decision log saved to: {log_path}")
        except Exception as e:
            print(f"[DecisionLogger] Error saving log file: {e}")

# --- Example Usage ---
# The following shows how you would integrate this logger into `llm_orchestrator.py`

if __name__ == '__main__':
    # In your main script or LLMRLCCCAOptimizer's __init__:
    logger = DecisionLogger()

    # Inside your LLM orchestrator, when a decision is made:
    example_iteration = 150
    example_trigger = 'stagnation_detected'
    example_prompt_input = {
        'current_fitness': 1.23e-4,
        'diversity': 0.15,
        'stagnation_generations': 20,
        'historical_performance': [0.5, 0.4, 0.2, 0.1, 0.1, 0.1]
    }
    example_llm_response = {
        'analysis': 'The population has lost diversity and is stuck in a local optimum.',
        'strategy': 'Introduce a perturbation operator and increase mutation strength.',
        'suggested_params': {'mutation_strength': 0.8, 'perturbation_rate': 0.3}
    }
    example_outcome = {
        'action_taken': 'Applied new parameters from LLM.',
        'next_5_gens_improvement': 0.05,
        'diversity_change': 0.2
    }

    logger.log_decision(
        iteration=example_iteration,
        trigger=example_trigger,
        prompt_input=example_prompt_input,
        llm_response=example_llm_response,
        outcome=example_outcome
    )

    # At the end of the optimization run:
    logger.save_log()


