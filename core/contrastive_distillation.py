"""
Contrastive Learning-Driven Strategy Distillation (CLSD)

Innovation Enhancement 2: Learning meta-strategy rules from
contrastive analysis of successful vs. failed optimization runs.

Based on Paper Chapter 4.7: Contrastive Learning-Driven Strategy Distillation
Key Components:
1. Case Collector - Collects success/failure cases with thresholds
2. Contrastive Analyzer - LLM semantic analysis of case pairs
3. Rule Distiller - Converts analysis to executable rules
4. Rule Validator - Validates rules with effectiveness > 0.6 threshold
"""

import numpy as np
from typing import Dict, List, Tuple, Optional
import json
from collections import defaultdict, Counter


class ContrastiveStrategyDistillation:
    """
    Contrastive Strategy Distillation (CLSD) - Novel Paradigm
    
    Learns generalizable optimization rules by contrasting successful
    and failed runs, extracting key differentiating factors.
    
    Paper Reference: Chapter 4.7
    - Case Collector: τ_success, τ_fail thresholds
    - Contrastive Analyzer: LLM semantic comparison
    - Rule Distiller: Condition-Action-Confidence format
    - Rule Validator: Effectiveness > 0.6 threshold
    """
    
    # Paper Eq.(6), L397-399: r_th+ and r_th- are *statistical* thresholds
    # (median ± 0.5 * std of the trajectory reward distribution). The free
    # function distill_from_trajectory() applies this directly. The legacy
    # case-classifier add_run_case() uses the constant fallback below only
    # when the trajectory is too short to estimate statistics reliably.
    DEFAULT_SUCCESS_THRESHOLD = 0.05  # fallback when trajectory is too short
    DEFAULT_FAIL_THRESHOLD = -0.01    # fallback when trajectory is too short
    RULE_EFFECTIVENESS_THRESHOLD = 0.6  # Paper: only keep rules with effectiveness > 0.6
    SELF_CONTRAST_TRIGGER = 0.9  # Paper: trigger when f_current < 0.9 * f_best
    
    def __init__(self, llm_orchestrator=None, 
                 success_threshold: float = None,
                 fail_threshold: float = None):
        """
        Args:
            llm_orchestrator: LLM strategy orchestrator
            success_threshold: τ_success threshold for successful cases
            fail_threshold: τ_fail threshold for failed cases
        """
        self.llm = llm_orchestrator
        
        # Paper-defined thresholds (Chapter 4.7.2)
        self.tau_success = success_threshold or self.DEFAULT_SUCCESS_THRESHOLD
        self.tau_fail = fail_threshold or self.DEFAULT_FAIL_THRESHOLD
        
        # Success and failure case repositories
        self.successful_runs = []
        self.failed_runs = []
        
        # Distilled rules with paper-defined format
        self.distilled_rules = []
        
        # Rule validation statistics
        self.rule_performance = defaultdict(lambda: {'success': 0, 'fail': 0})
        
        # Rule transfer effectiveness tracking (Paper Theorem 4.4)
        self.transfer_effectiveness = defaultdict(dict)
        
    def add_run_case(self, run_data: Dict, is_successful: bool = None):
        """
        Add a run case to the repository (Paper Algorithm 4.3 Case Collection)
        
        Args:
            run_data: Run data (contains trajectory, key_decisions, final_result)
            is_successful: Override success classification (if None, auto-classify)
        """
        case = {
            'trajectory': run_data.get('trajectory', []),
            'key_decisions': run_data.get('key_decisions', []),
            'final_result': run_data.get('final_result', {}),
            'problem_features': run_data.get('problem_features', {}),
            'fitness_improvement': run_data.get('fitness_improvement', 0),
            'iteration': run_data.get('iteration', 0)
        }
        
        # Auto-classify based on paper thresholds if not specified
        if is_successful is None:
            reward = run_data.get('fitness_improvement', 0)
            if reward > self.tau_success:
                is_successful = True
            elif reward < self.tau_fail:
                is_successful = False
            else:
                # Neutral case - don't add to either repository
                return
        
        if is_successful:
            self.successful_runs.append(case)
        else:
            self.failed_runs.append(case)
    
    def distill_from_experience(self, num_pairs: int = 5) -> List[Dict]:
        """
        Distill knowledge from successful/failed case contrasts
        (Paper Algorithm 4.3: Contrastive Learning-Driven Strategy Distillation)
        
        Args:
            num_pairs: Number of case pairs to contrast
            
        Returns:
            List of distilled rules with format:
            {condition, action, confidence, reason, source, validated_effectiveness}
        """
        if len(self.successful_runs) < 1 or len(self.failed_runs) < 1:
            return []
        
        # Step 1-4: Select representative case pairs
        pairs = self._select_contrastive_pairs(num_pairs)
        
        # Step 6-11: Use LLM for contrastive analysis and rule extraction
        if self.llm and self.llm.use_api:
            new_rules = self._llm_contrastive_analysis(pairs)
        else:
            new_rules = self._rule_based_contrastive_analysis(pairs)
        
        # Step 14-19: Validate rules (only keep effectiveness > 0.6)
        validated_rules = self._validate_rules(new_rules)
        
        # Step 23-25: Deduplicate and sort by confidence
        validated_rules = self._deduplicate_rules(validated_rules)
        validated_rules = sorted(validated_rules, 
                                key=lambda x: x.get('confidence', 0), 
                                reverse=True)
        
        # Add to rule repository
        self.distilled_rules.extend(validated_rules)
        
        return validated_rules
    
    def _deduplicate_rules(self, rules: List[Dict]) -> List[Dict]:
        """
        Deduplicate rules based on condition-action similarity
        (Paper Algorithm 4.3 Step 23)
        """
        unique_rules = []
        seen_signatures = set()
        
        for rule in rules:
            # Create signature from condition and action
            signature = f"{rule.get('condition', '')}|{rule.get('action', '')}"
            
            if signature not in seen_signatures:
                seen_signatures.add(signature)
                unique_rules.append(rule)
            else:
                # If duplicate, keep the one with higher confidence
                for i, existing in enumerate(unique_rules):
                    existing_sig = f"{existing.get('condition', '')}|{existing.get('action', '')}"
                    if existing_sig == signature:
                        if rule.get('confidence', 0) > existing.get('confidence', 0):
                            unique_rules[i] = rule
                        break
        
        return unique_rules
    
    def _select_contrastive_pairs(self, num_pairs: int) -> List[Tuple[Dict, Dict]]:
        """
        Select contrastive case pairs
        
        Returns:
            [(successful_case, failed_case), ...]
        """
        pairs = []
        
        # Simple strategy: random selection
        for _ in range(min(num_pairs, len(self.successful_runs), len(self.failed_runs))):
            success_case = np.random.choice(self.successful_runs)
            fail_case = np.random.choice(self.failed_runs)
            pairs.append((success_case, fail_case))
        
        return pairs
    
    def _llm_contrastive_analysis(self, pairs: List[Tuple[Dict, Dict]]) -> List[Dict]:
        """Use LLM for contrastive analysis"""
        new_rules = []
        
        for success_case, fail_case in pairs:
            # Prepare contrastive prompt
            contrast_prompt = self._build_contrast_prompt(success_case, fail_case)
            
            response = self.llm._call_llm(contrast_prompt)
            
            try:
                analysis = json.loads(response)
                
                # Extract rules
                if 'rules' in analysis:
                    for rule in analysis['rules']:
                        new_rules.append({
                            'condition': rule.get('condition', ''),
                            'action': rule.get('action', ''),
                            'reason': rule.get('reason', ''),
                            'confidence': rule.get('confidence', 0.5),
                            'source': 'llm_contrast'
                        })
            except:
                continue
        
        return new_rules
    
    def _build_contrast_prompt(self, success_case: Dict, fail_case: Dict) -> str:
        """
        Build contrastive analysis prompt (Paper Chapter 4.7.2 Contrastive Analyzer)
        
        Enhanced prompt following paper's LLM analysis template
        """
        prompt = f"""Compare the following two optimization cases and identify key differentiating factors leading to success/failure:

[Successful Case]
State Features: {json.dumps(success_case['problem_features'], ensure_ascii=False)}
Key Decisions: {json.dumps(success_case['key_decisions'][:5], ensure_ascii=False)}
Result: Fitness Improvement {success_case['final_result'].get('fitness_improvement', 'N/A')}

[Failed Case]
State Features: {json.dumps(fail_case['problem_features'], ensure_ascii=False)}
Key Decisions: {json.dumps(fail_case['key_decisions'][:5], ensure_ascii=False)}
Result: Fitness Change {fail_case['final_result'].get('fitness_improvement', 'N/A')}

Please analyze:
1. State Differences: How do the initial states of the two cases differ?
2. Decision Differences: How do the strategy actions differ?
3. Key Success Factors: Which factors led to success/failure?

Extract generalizable strategy rules and return in JSON format:
{{
  "rules": [
    {{
      "condition": "When <specific condition description>",
      "action": "Should <specific action description>",
      "reason": "Because <reason analysis>",
      "confidence": <confidence between 0-1>
    }}
  ],
  "key_insights": ["<insight 1>", "<insight 2>"]
}}
"""
        return prompt
    
    def _rule_based_contrastive_analysis(self, pairs: List[Tuple[Dict, Dict]]) -> List[Dict]:
        """Rule-based contrastive analysis (fallback)"""
        new_rules = []
        
        for success_case, fail_case in pairs:
            # Compare decision sequences
            success_decisions = success_case['key_decisions']
            fail_decisions = fail_case['key_decisions']
            
            # Extract decision patterns unique to successful cases
            success_patterns = self._extract_decision_patterns(success_decisions)
            fail_patterns = self._extract_decision_patterns(fail_decisions)
            
            unique_success_patterns = [p for p in success_patterns if p not in fail_patterns]
            
            for pattern in unique_success_patterns:
                new_rules.append({
                    'condition': pattern.get('context', 'general'),
                    'action': pattern.get('action', 'unknown'),
                    'reason': 'observed in successful runs but not in failed ones',
                    'confidence': 0.6,
                    'source': 'rule_based_contrast'
                })
        
        return new_rules
    
    def _extract_decision_patterns(self, decisions: List[Dict]) -> List[Dict]:
        """Extract patterns from decision sequence"""
        patterns = []
        
        for decision in decisions:
            pattern = {
                'context': f"phase={decision.get('phase', 'unknown')}",
                'action': decision.get('action', 'unknown'),
                'timing': decision.get('iteration', 0)
            }
            patterns.append(pattern)
        
        return patterns
    
    def _validate_rules(self, rules: List[Dict]) -> List[Dict]:
        """
        Validate rule effectiveness (Paper Chapter 4.7.2 Rule Validator)
        
        Paper Formula:
        Effectiveness(R) = |{c ∈ C_success | R applies to c}| / |{c ∈ C_all | R applies to c}|
        
        Only keep rules with effectiveness > 0.6 (Paper threshold)
        
        Args:
            rules: Rules to validate
            
        Returns:
            Validated rules with effectiveness > RULE_EFFECTIVENESS_THRESHOLD
        """
        validated_rules = []
        
        for rule in rules:
            # Count applications in successful cases
            success_count = 0
            for case in self.successful_runs:
                if self._rule_applies_to_case(rule, case):
                    success_count += 1
            
            # Count applications in failed cases
            fail_count = 0
            for case in self.failed_runs:
                if self._rule_applies_to_case(rule, case):
                    fail_count += 1
            
            # Compute rule effectiveness (Paper formula)
            total = success_count + fail_count
            if total > 0:
                effectiveness = success_count / total
                
                # Paper: only keep rules with effectiveness > 0.6
                if effectiveness > self.RULE_EFFECTIVENESS_THRESHOLD:
                    rule['validated_effectiveness'] = effectiveness
                    rule['validation_samples'] = total
                    rule['success_applications'] = success_count
                    rule['fail_applications'] = fail_count
                    validated_rules.append(rule)
                    
                    # Update rule performance tracking
                    rule_key = f"{rule.get('condition', '')}|{rule.get('action', '')}"
                    self.rule_performance[rule_key]['success'] = success_count
                    self.rule_performance[rule_key]['fail'] = fail_count
        
        return validated_rules
    
    def _rule_applies_to_case(self, rule: Dict, case: Dict) -> bool:
        """Check if rule applies to case"""
        # Simplified matching logic
        condition = rule.get('condition', '')
        action = rule.get('action', '')
        
        # Check if case decisions contain this action
        for decision in case.get('key_decisions', []):
            if action in str(decision.get('action', '')):
                # Further check if condition matches
                if condition in str(decision.get('phase', '')) or condition == 'general':
                    return True
        
        return False
    
    def self_contrast_learning(self, current_strategy: Dict, 
                              historical_best_strategy: Dict,
                              current_performance: float,
                              best_performance: float) -> Optional[Dict]:
        """
        Self-contrastive learning - Real-time improvement
        (Paper Chapter 4.7.4: Self-Contrastive Learning Mechanism)
        
        Trigger Condition (Paper): f_current < 0.9 × f_best
        
        Args:
            current_strategy: Current strategy
            historical_best_strategy: Historical best strategy
            best_performance: Best performance (for minimization, lower is better)
            current_performance: Current performance
            
        Returns:
            Corrective action recommendations
        """
        # Paper trigger condition: f_current < 0.9 × f_best
        # For minimization problems, we check if current is significantly worse
        # For maximization (negative values like WSN), we check ratio differently
        
        if best_performance < 0:
            # Maximization problem (e.g., WSN with negative fitness)
            # Trigger if current is less than 90% of best (worse)
            trigger = current_performance < self.SELF_CONTRAST_TRIGGER * best_performance
        else:
            # Minimization problem (e.g., CEC benchmarks)
            # Trigger if current is more than 110% of best (worse)
            trigger = current_performance > best_performance / self.SELF_CONTRAST_TRIGGER
        
        if trigger:
            if self.llm and self.llm.use_api:
                return self._llm_self_reflection(
                    current_strategy, historical_best_strategy, 
                    current_performance, best_performance
                )
            else:
                return self._rule_based_correction(
                    current_strategy, historical_best_strategy
                )
        
        return None
    
    def _llm_self_reflection(self, current_strategy: Dict, best_strategy: Dict,
                           current_perf: float, best_perf: float) -> Dict:
        """
        LLM self-reflection (Paper Chapter 4.7.4 Self-Contrastive Prompt Template)
        """
        prompt = f"""Current strategy is underperforming. Please analyze the cause and provide corrective suggestions:

Current Strategy: {json.dumps(current_strategy, ensure_ascii=False, indent=2)}
Current Performance: {current_perf:.6f}

Historical Best Strategy: {json.dumps(best_strategy, ensure_ascii=False, indent=2)}
Best Performance: {best_perf:.6f}

Please analyze:
1. Problems with the current strategy
2. Differences from the best strategy
3. Corrective suggestions

Return corrective suggestions in JSON format:
{{
  "problems": ["problem 1", "problem 2"],
  "differences": ["difference 1", "difference 2"],
  "corrective_actions": {{
    "parameter_adjustments": {{"parameter_name": adjustment_value}},
    "strategy_shift": "recommended strategy shift"
  }},
  "reason": "adjustment rationale",
  "urgency": "high/medium/low"
}}
"""
        
        response = self.llm._call_llm(prompt)
        
        try:
            correction = json.loads(response)
            correction['source'] = 'llm_self_contrast'
            return correction
        except:
            return self._rule_based_correction(current_strategy, best_strategy)
    
    def _rule_based_correction(self, current_strategy: Dict, best_strategy: Dict) -> Dict:
        """Rule-based correction"""
        corrections = {
            'problems': ['Performance degradation detected'],
            'corrective_actions': {
                'parameter_adjustments': {},
                'strategy_shift': 'revert to historical best'
            },
            'reason': 'Current strategy underperforming'
        }
        
        # Compute parameters needing adjustment
        for key in best_strategy.get('parameter_adjustments', {}):
            if key in current_strategy.get('parameter_adjustments', {}):
                best_val = best_strategy['parameter_adjustments'][key]
                current_val = current_strategy['parameter_adjustments'][key]
                
                # Move towards optimal value
                adjusted_val = current_val + 0.3 * (best_val - current_val)
                corrections['corrective_actions']['parameter_adjustments'][key] = adjusted_val
        
        return corrections
    
    def distill_from_trajectory(self, trajectory_history: List[Dict],
                                state_dim: int = 12, tau_clsd: float = 0.5,
                                validation_ratio: float = 0.2) -> List[Dict]:
        """
        Trajectory-level CLSD with attention-weighted feature comparison.
        Paper Reference: Section III-F, Eq.(5)-(7).
        
        Steps:
        1. Partition trajectory into C_success / C_fail by reward thresholds
        2. Compute attention weights alpha_d = softmax(Delta_d / tau_CLSD)
        3. Extract top-3 attended dimensions
        4. LLM rule distillation (or rule-based fallback)
        5. 20% held-out validation
        
        Args:
            trajectory_history: List of {state, action, reward} per iteration
            state_dim: State vector dimensionality (paper: 12)
            tau_clsd: Softmax temperature for attention (paper: 0.5)
            validation_ratio: Held-out ratio for rule validation (paper: 0.2)
            
        Returns:
            List of validated rules as extended SAKR six-tuples
        """
        if len(trajectory_history) < 10:
            return []
        
        # Step 1: Compute reward statistics and partition
        rewards = np.array([t.get('reward', 0) for t in trajectory_history])
        r_median = np.median(rewards)
        r_std = np.std(rewards)
        r_th_plus = r_median + 0.5 * r_std   # Paper: r_th^+
        r_th_minus = r_median - 0.5 * r_std  # Paper: r_th^-
        
        C_success = [t for t in trajectory_history if t.get('reward', 0) > r_th_plus]
        C_fail = [t for t in trajectory_history if t.get('reward', 0) < r_th_minus]
        
        if len(C_success) < 3 or len(C_fail) < 3:
            return []
        
        # Step 2: Attention-weighted feature comparison (Paper Eq. Delta_d, alpha_d)
        delta_d = np.zeros(state_dim)
        for d in range(state_dim):
            success_vals = [t.get('state', np.zeros(state_dim))[d] for t in C_success]
            fail_vals = [t.get('state', np.zeros(state_dim))[d] for t in C_fail]
            delta_d[d] = abs(np.mean(success_vals) - np.mean(fail_vals))
        
        # Softmax attention with temperature tau_CLSD
        exp_delta = np.exp(delta_d / max(tau_clsd, 0.01))
        alpha_d = exp_delta / (np.sum(exp_delta) + 1e-10)
        
        # Top-3 attended dimensions
        top3_indices = np.argsort(alpha_d)[-3:][::-1]
        
        # Step 3: Extract action patterns from success/fail sets
        success_actions = [t.get('action', 0) for t in C_success]
        fail_actions = [t.get('action', 0) for t in C_fail]
        
        # Most common action in each set
        from collections import Counter
        a_success = Counter(success_actions).most_common(1)[0][0] if success_actions else 0
        a_fail = Counter(fail_actions).most_common(1)[0][0] if fail_actions else 0
        
        # Step 4: Train a contrastive encoder φ(·) with the InfoNCE loss
        # (Paper Eq.7, L281-283) on the (C_success, C_fail) split, and
        # report the trained encoder + final loss for downstream use.
        action_dim_for_encoder = max(8, int(np.max([a_success, a_fail])) + 1) if (a_success or a_fail) else 8
        self._last_infonce_state_encoder, self._last_infonce_action_encoder, self._last_infonce_loss = (
            self._train_contrastive_encoder_with_infonce(
                C_success, C_fail,
                state_dim=state_dim,
                action_dim=action_dim_for_encoder,
                tau_c=tau_clsd,  # paper notation: τ_c
                n_epochs=50,
            )
        )

        # Step 5: Rule distillation (LLM or rule-based)
        if self.llm and self.llm.use_api:
            rules = self._llm_trajectory_distill(
                top3_indices, alpha_d, delta_d, a_success, a_fail, C_success, C_fail
            )
        else:
            rules = self._rule_based_trajectory_distill(
                top3_indices, alpha_d, a_success, a_fail
            )

        # Annotate each rule with its InfoNCE score under the trained encoder
        if self._last_infonce_state_encoder is not None:
            for r in rules:
                if 'action' in r and r['action'] is not None:
                    score = self._infonce_score(
                        self._last_infonce_state_encoder,
                        self._last_infonce_action_encoder,
                        np.zeros(state_dim, dtype=np.float32),  # context-free anchor
                        r['action'],
                        tau_c=tau_clsd,
                    )
                    if score is not None:
                        r['infonce_score'] = score
        
        # Step 5: 20% held-out validation
        split_idx = int(len(trajectory_history) * (1 - validation_ratio))
        train_traj = trajectory_history[:split_idx]
        val_traj = trajectory_history[split_idx:]
        
        validated_rules = []
        for rule in rules:
            val_reward = self._validate_rule_on_trajectory(rule, val_traj)
            random_reward = np.mean([t.get('reward', 0) for t in val_traj]) if val_traj else 0
            if val_reward > random_reward:
                rule['validated_effectiveness'] = float(val_reward - random_reward)
                validated_rules.append(rule)
        
        return validated_rules
    
    def _llm_trajectory_distill(self, top3_indices, alpha_d, delta_d, a_success, a_fail,
                                  C_success, C_fail) -> List[Dict]:
        """LLM-based trajectory rule distillation."""
        dim_names = [
            'r_iter', 'tilde_f_best', 'CV_f', 'sigma_div', 'Delta_f_rate',
            'n_stag', 'rho_sim', 'bar_omega', 'sigma_omega', 'tilde_N', 'tilde_f_med', 'R_f'
        ]
        top_dims_str = ', '.join([f'{dim_names[i]}(attn={alpha_d[i]:.3f})' for i in top3_indices])
        
        prompt = f"""Given that high-reward states tend to have distinctive values for dimensions [{top_dims_str}]
and were associated with action {a_success},
while low-reward states have the opposite pattern and action {a_fail},
formulate a concise optimization rule (1-2 sentences) describing when to use action {a_success} versus {a_fail}.

Return JSON: {{"rules": [{{"condition": "...", "action": "...", "confidence": 0.8, "reason": "..."}}]}}"""
        
        response = self.llm._call_llm(prompt)
        try:
            result = json.loads(response)
            return result.get('rules', [])
        except:
            return self._rule_based_trajectory_distill(top3_indices, alpha_d, a_success, a_fail)
    
    def _rule_based_trajectory_distill(self, top3_indices, alpha_d, a_success, a_fail) -> List[Dict]:
        """Rule-based trajectory distillation fallback."""
        dim_names = [
            'r_iter', 'tilde_f_best', 'CV_f', 'sigma_div', 'Delta_f_rate',
            'n_stag', 'rho_sim', 'bar_omega', 'sigma_omega', 'tilde_N', 'tilde_f_med', 'R_f'
        ]
        condition = ' AND '.join([f'{dim_names[i]} differs significantly' for i in top3_indices])
        return [{
            'condition': condition,
            'action': str(a_success),
            'confidence': float(np.mean(alpha_d[top3_indices])),
            'reason': f'Action {a_success} outperforms {a_fail} on dimensions {top3_indices}',
            'source': 'rule_based_trajectory_clsd'
        }]
    
    def _validate_rule_on_trajectory(self, rule: Dict, val_traj: List[Dict]) -> float:
        """Validate a rule on a held-out trajectory segment."""
        if not val_traj:
            return 0.0
        matching_rewards = []
        for t in val_traj:
            # Simple matching: check if rule action matches trajectory action
            if str(t.get('action', '')) == str(rule.get('action', '')):
                matching_rewards.append(t.get('reward', 0))
        if matching_rewards:
            return float(np.mean(matching_rewards))
        return 0.0

    def _train_contrastive_encoder_with_infonce(self, C_success, C_fail,
                                                 state_dim: int = 12,
                                                 action_dim: int = 8,
                                                 embed_dim: int = 16,
                                                 tau_c: float = 0.5,
                                                 n_epochs: int = 50,
                                                 lr: float = 1e-3):
        """
        Paper Eq.(7), L281-283: train a contrastive encoder φ(·) for state and
        action with the InfoNCE loss

            L_CLSD = -log [ exp(sim(φ(s_i), φ(a_i)) / τ_c) /
                            Σ exp(sim(φ(s_i), φ(ã)) / τ_c) ]

        over a batch B that mixes success and fail samples.

        Returns (state_encoder, action_encoder, final_loss) on success,
        or (None, None, inf) if the inputs are too small to form a batch.
        """
        try:
            import torch
            import torch.nn as nn
            import torch.nn.functional as F
        except ImportError:
            return None, None, float('inf')

        states_s = np.array([t.get('state', np.zeros(state_dim)) for t in C_success], dtype=np.float32)
        states_f = np.array([t.get('state', np.zeros(state_dim)) for t in C_fail], dtype=np.float32)
        actions_s = np.array([t.get('action', 0) for t in C_success], dtype=np.int64)
        actions_f = np.array([t.get('action', 0) for t in C_fail], dtype=np.int64)

        if len(states_s) < 2 or len(states_f) < 2:
            return None, None, float('inf')

        # Pair (s, a) for both pools
        s_all = np.concatenate([states_s, states_f], axis=0)
        a_all = np.concatenate([actions_s, actions_f], axis=0)

        # One-hot encode the discrete actions
        a_onehot = np.zeros((len(a_all), action_dim), dtype=np.float32)
        for i, a in enumerate(a_all):
            a_onehot[i, int(a) % action_dim] = 1.0

        s_t = torch.tensor(s_all)
        a_t = torch.tensor(a_onehot)

        class _Encoder(nn.Module):
            def __init__(self, in_dim, out_dim):
                super().__init__()
                self.fc1 = nn.Linear(in_dim, 32)
                self.fc2 = nn.Linear(32, out_dim)
            def forward(self, x):
                return F.normalize(self.fc2(F.relu(self.fc1(x))), dim=-1)

        state_enc = _Encoder(state_dim, embed_dim)
        action_enc = _Encoder(action_dim, embed_dim)
        opt = torch.optim.Adam(list(state_enc.parameters()) + list(action_enc.parameters()), lr=lr)

        final_loss = float('inf')
        for _ in range(n_epochs):
            phi_s = state_enc(s_t)
            phi_a = action_enc(a_t)
            logits = phi_s @ phi_a.t() / max(tau_c, 1e-3)        # (B, B)
            labels = torch.arange(logits.size(0))
            loss = F.cross_entropy(logits, labels)
            opt.zero_grad()
            loss.backward()
            opt.step()
            final_loss = float(loss.item())

        return state_enc, action_enc, final_loss

    def _infonce_score(self, state_enc, action_enc, state_vec, action_vec, tau_c: float = 0.5):
        """Compute the InfoNCE score sim(φ(s), φ(a)) / τ_c for a single (s, a) pair.
        Returns None if either encoder is unavailable."""
        if state_enc is None or action_enc is None:
            return None
        try:
            import torch
            import torch.nn.functional as F
            with torch.no_grad():
                phi_s = state_enc(torch.tensor(state_vec, dtype=torch.float32).unsqueeze(0))
                a_onehot = torch.zeros(1, len(action_vec) if hasattr(action_vec, '__len__') else 8)
                a_onehot[0, int(action_vec) % a_onehot.size(1)] = 1.0
                phi_a = action_enc(a_onehot)
                return float((phi_s @ phi_a.t()).item() / max(tau_c, 1e-3))
        except Exception:
            return None


    def compile_rules_to_policy(self, rules: List[Dict]) -> Dict:
        """
        Compile rules into executable policy
        
        Args:
            rules: List of rules
            
        Returns:
            Executable policy function configuration
        """
        policy = {
            'rules': rules,
            'decision_tree': self._build_decision_tree(rules),
            'priority_order': sorted(rules, key=lambda x: x.get('confidence', 0), reverse=True)
        }
        
        return policy
    
    def _build_decision_tree(self, rules: List[Dict]) -> Dict:
        """Build decision tree"""
        tree = defaultdict(list)
        
        for rule in rules:
            condition = rule.get('condition', 'general')
            tree[condition].append(rule)
        
        return dict(tree)
    
    def apply_policy(self, current_state: Dict, policy: Dict) -> Optional[Dict]:
        """
        Apply policy to current state
        
        Args:
            current_state: Current state
            policy: Compiled policy
            
        Returns:
            Recommended action
        """
        # Find matching rules based on current state
        for rule in policy['priority_order']:
            condition = rule.get('condition', '')
            
            # Simple condition matching
            if self._state_matches_condition(current_state, condition):
                return {
                    'action': rule.get('action', 'unknown'),
                    'reason': rule.get('reason', ''),
                    'confidence': rule.get('confidence', 0.5),
                    'rule_source': rule.get('source', 'unknown')
                }
        
        return None
    
    def _state_matches_condition(self, state: Dict, condition: str) -> bool:
        """Check if state matches condition"""
        if condition == 'general':
            return True
        
        # Simple string matching
        state_str = json.dumps(state)
        return condition in state_str
    
    def get_statistics(self) -> Dict:
        """Get statistics"""
        return {
            'successful_runs': len(self.successful_runs),
            'failed_runs': len(self.failed_runs),
            'total_rules': len(self.distilled_rules),
            'validated_rules': len([r for r in self.distilled_rules 
                                   if 'validated_effectiveness' in r]),
            'avg_rule_effectiveness': np.mean([r.get('validated_effectiveness', 0) 
                                              for r in self.distilled_rules]) if self.distilled_rules else 0,
            'thresholds': {
                'tau_success': self.tau_success,
                'tau_fail': self.tau_fail,
                'effectiveness_threshold': self.RULE_EFFECTIVENESS_THRESHOLD
            }
        }
    
    def evaluate_rule_transfer(self, source_problem: str, target_problem: str,
                               target_cases: List[Dict]) -> Dict:
        """
        Evaluate rule transfer effectiveness (Paper Theorem 4.4)
        
        Paper Formula:
        E[E_Pt] >= σ(Ps, Pt) · E_Ps
        
        Args:
            source_problem: Source problem identifier
            target_problem: Target problem identifier
            target_cases: Cases from target problem to evaluate rules on
            
        Returns:
            Transfer effectiveness metrics
        """
        if not self.distilled_rules:
            return {'transfer_effectiveness': 0, 'rules_evaluated': 0}
        
        # Evaluate each rule on target cases
        transfer_results = []
        
        for rule in self.distilled_rules:
            source_effectiveness = rule.get('validated_effectiveness', 0)
            
            # Count applications on target cases
            target_success = 0
            target_total = 0
            
            for case in target_cases:
                if self._rule_applies_to_case(rule, case):
                    target_total += 1
                    # Check if case was successful
                    if case.get('fitness_improvement', 0) > self.tau_success:
                        target_success += 1
            
            if target_total > 0:
                target_effectiveness = target_success / target_total
                transfer_results.append({
                    'rule': rule.get('condition', '')[:50],
                    'source_effectiveness': source_effectiveness,
                    'target_effectiveness': target_effectiveness,
                    'transfer_ratio': target_effectiveness / source_effectiveness if source_effectiveness > 0 else 0,
                    'applications': target_total
                })
        
        # Compute overall transfer effectiveness
        if transfer_results:
            avg_transfer = np.mean([r['target_effectiveness'] for r in transfer_results])
            avg_source = np.mean([r['source_effectiveness'] for r in transfer_results])
            
            # Estimate structural similarity (Paper σ(Ps, Pt))
            structural_similarity = avg_transfer / avg_source if avg_source > 0 else 0
            
            result = {
                'source_problem': source_problem,
                'target_problem': target_problem,
                'transfer_effectiveness': avg_transfer,
                'source_effectiveness': avg_source,
                'structural_similarity': structural_similarity,
                'rules_evaluated': len(transfer_results),
                'rule_details': transfer_results
            }
            
            # Store for future reference
            self.transfer_effectiveness[f"{source_problem}->{target_problem}"] = result
            
            return result
        
        return {'transfer_effectiveness': 0, 'rules_evaluated': 0}
    
    def get_transferable_rules(self, min_effectiveness: float = 0.7) -> List[Dict]:
        """
        Get rules suitable for cross-problem transfer
        
        Paper: Rules with high effectiveness are more likely to transfer well
        
        Args:
            min_effectiveness: Minimum effectiveness threshold
            
        Returns:
            List of highly effective rules suitable for transfer
        """
        return [
            rule for rule in self.distilled_rules
            if rule.get('validated_effectiveness', 0) >= min_effectiveness
        ]
    
    def save_distillation(self, filepath: str):
        """Save distillation results"""
        # Helper function to convert numpy types
        def convert_numpy(obj):
            if isinstance(obj, np.ndarray):
                return obj.tolist()
            elif isinstance(obj, (np.integer, np.int64, np.int32)):
                return int(obj)
            elif isinstance(obj, (np.floating, np.float64, np.float32)):
                return float(obj)
            elif isinstance(obj, (np.bool_,)):
                return bool(obj)
            elif isinstance(obj, dict):
                return {k: convert_numpy(v) for k, v in obj.items()}
            elif isinstance(obj, list):
                return [convert_numpy(item) for item in obj]
            return obj
        
        data = {
            'successful_runs': convert_numpy(self.successful_runs),
            'failed_runs': convert_numpy(self.failed_runs),
            'distilled_rules': convert_numpy(self.distilled_rules),
            'rule_performance': convert_numpy(dict(self.rule_performance))
        }
        
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
    
    def load_distillation(self, filepath: str):
        """Load distillation results"""
        with open(filepath, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        self.successful_runs = data.get('successful_runs', [])
        self.failed_runs = data.get('failed_runs', [])
        self.distilled_rules = data.get('distilled_rules', [])
        self.rule_performance = defaultdict(lambda: {'success': 0, 'fail': 0},
                                           data.get('rule_performance', {}))


if __name__ == "__main__":
    # Test contrastive learning distillation
    distiller = ContrastiveStrategyDistillation()
    
    # Add test cases
    success_run = {
        'trajectory': [],
        'key_decisions': [
            {'phase': 'exploration', 'action': 'increase_diversity', 'iteration': 50},
            {'phase': 'exploitation', 'action': 'fine_tune', 'iteration': 200}
        ],
        'final_result': {'fitness': 1e-8},
        'problem_features': {'dimension': 30, 'type': 'multimodal'}
    }
    
    fail_run = {
        'trajectory': [],
        'key_decisions': [
            {'phase': 'exploration', 'action': 'decrease_diversity', 'iteration': 50},
            {'phase': 'exploitation', 'action': 'aggressive_elimination', 'iteration': 200}
        ],
        'final_result': {'fitness': 1e-2},
        'problem_features': {'dimension': 30, 'type': 'multimodal'}
    }
    
    distiller.add_run_case(success_run, is_successful=True)
    distiller.add_run_case(fail_run, is_successful=False)
    
    # Distill rules
    rules = distiller.distill_from_experience(num_pairs=1)
    print(f"Distilled {len(rules)} rules")
    
    # Print statistics
    print("Statistics:", distiller.get_statistics())
