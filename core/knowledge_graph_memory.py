"""
Knowledge Graph Enhanced Evolutionary Memory System

Run-local temporal experience retrieval, with optional transfer utilities.
The graph records associations; edge labels do not establish causality.

Based on Paper Chapter 7: Cross-Domain Analysis and Knowledge Transfer Validation
Key Components:
1. Semantic Knowledge Abstraction (SAKR): K = <C, R, S, A>
2. Knowledge Transfer Mapping: φ: K_S → K_T
3. Semantic Similarity: sim(k_s, k_t) = α·concept_sim + β·structure_sim
4. Transfer Effectiveness Threshold: ρ ≥ 0.6 for effective transfer
"""


import numpy as np
from typing import Dict, List, Tuple, Optional
import json
from collections import defaultdict


class EvolutionaryKnowledgeGraph:
    """
    Evolutionary state--action--outcome experience graph.
    
    Constructs a temporal knowledge graph from optimization trajectories,
    enabling strategy reasoning, pattern extraction, and contradiction detection.
    
    Paper Reference: Chapter 7
    - SAKR: Semantic Abstract Knowledge Representation
    - Transfer threshold: ρ ≥ 0.6 (effective), ρ ≥ 0.7 (significant)
    - Negative transfer risk: ρ < 0.4
    """

    
    # Paper-defined thresholds (Chapter 7.5.3)
    EFFECTIVE_TRANSFER_THRESHOLD = 0.6   # ρ ≥ 0.6 for effective transfer
    SIGNIFICANT_TRANSFER_THRESHOLD = 0.7  # ρ ≥ 0.7 for significant effect
    NEGATIVE_TRANSFER_THRESHOLD = 0.4     # ρ < 0.4 risk of negative transfer
    
    # Semantic similarity weights (Paper 7.1.2)
    CONCEPT_SIM_WEIGHT = 0.5  # α
    STRUCTURE_SIM_WEIGHT = 0.5  # β
    
    # Paper Section III-E: Temporal decay and transfer confidence
    TEMPORAL_DECAY_FACTOR = 0.95    # λ_decay: edge weight decay per epoch
    TRANSFER_CONFIDENCE_DISCOUNT = 0.8  # δ_transfer: confidence discount for transferred knowledge
    
    def __init__(self, llm_orchestrator=None,
                 concept_sim_weight: float = None,
                 structure_sim_weight: float = None):
        """
        Args:
            llm_orchestrator: LLM strategy orchestrator (for causal extraction)
            concept_sim_weight: α weight for concept similarity
            structure_sim_weight: β weight for structure similarity
        """

        self.llm = llm_orchestrator
        
        # Paper-defined similarity weights (Chapter 7.1.2)
        self.alpha = concept_sim_weight or self.CONCEPT_SIM_WEIGHT
        self.beta = structure_sim_weight or self.STRUCTURE_SIM_WEIGHT
        
        # SAKR Components (Paper 7.1.2): K = <C, R, S, A>
        self.concepts = set()      # C: Concept set (e.g., "load_balance", "resource_allocation")
        self.relations = set()     # R: Relation set (e.g., "influences", "constrains")
        self.strategies = set()    # S: Strategy set (e.g., "exploration_enhance", "local_search")
        self.conditions = set()    # A: Applicable conditions (e.g., "multimodal", "constrained")
        
        # Nodes
        self.nodes = {
            'states': [],      # Population state nodes
            'actions': [],     # Strategy action nodes
            'outcomes': [],    # Optimization outcome nodes
            'patterns': [],    # Successful pattern nodes
            'sakr': [],        # SAKR 5-tuple nodes (paper L382, k = <context, strategy, outcome, confidence, timestamp>)
        }
        
        # Edges
        self.edges = {
            'causes': [],      # Causal edges: state -> action -> outcome
            'correlates': [],  # Correlation edges: pattern similarity
            'contradicts': []  # Contradiction edges: strategy conflicts
        }
        
        # Node ID counter
        self.node_id_counter = 0
        
        # Problem type to successful path mapping
        self.problem_solution_map = defaultdict(list)
        
        # Cross-domain transfer records (Paper 7.2.2)
        self.transfer_records = defaultdict(dict)
        
    def _generate_node_id(self) -> str:
        """Generate unique node ID"""
        self.node_id_counter += 1
        return f"node_{self.node_id_counter}"
    
    def add_optimization_trajectory(self, trajectory: Dict):
        """
        Add optimization trajectory to knowledge graph

        Stores both the legacy 3-node+1-edge representation (for backward
        compatibility with existing retrieval code) AND a single SAKR
        5-tuple node (paper L382, k = <context, strategy, outcome,
        confidence, timestamp>).

        Args:
            trajectory: Trajectory fragment containing state, action, outcome
        """

        # Create state node
        state_id = self._generate_node_id()
        state_node = {
            'id': state_id,
            'type': 'state',
            'data': trajectory['state']
        }
        self.nodes['states'].append(state_node)

        # Create action node
        action_id = self._generate_node_id()
        action_node = {
            'id': action_id,
            'type': 'action',
            'data': trajectory['action']
        }
        self.nodes['actions'].append(action_node)

        # Create outcome node
        outcome_id = self._generate_node_id()
        outcome_node = {
            'id': outcome_id,
            'type': 'outcome',
            'data': trajectory['outcome']
        }
        self.nodes['outcomes'].append(outcome_node)

        # Create causal edge with timestamp for temporal decay (Paper §III-E: λ_decay=0.95)
        causal_edge = {
            'from': state_id,
            'via': action_id,
            'to': outcome_id,
            'strength': trajectory['outcome'].get('fitness_improvement', 0),
            'context': trajectory.get('context', {}),
            'epoch': len(self.edges['causes'])  # monotonic epoch counter
        }
        self.edges['causes'].append(causal_edge)

        # Paper L382: SAKR 5-tuple node k = <context, strategy, outcome, confidence, timestamp>
        # Confidence is nonnegative raw fitness gain, followed by decay on
        # later insertions; it is not the shaped controller reward.
        sakr_id = self._generate_node_id()
        outcome_reward = float(trajectory['outcome'].get('fitness_improvement', 0))
        sakr_node = {
            'id': sakr_id,
            'type': 'sakr_5tuple',
            'context':    trajectory['state'],                          # 1) context
            'strategy':   trajectory['action'],                         # 2) strategy
            'outcome':    trajectory['outcome'],                        # 3) outcome
            'confidence': max(0.0, outcome_reward),                     # 4) confidence (c_init = r_t+)
            'timestamp':  len(self.nodes['sakr']),                      # 5) timestamp
            'ref_state_id':  state_id,
            'ref_action_id': action_id,
            'ref_outcome_id': outcome_id,
            'ref_edge_idx':   len(self.edges['causes']) - 1,
            'lambda_decay':   self.TEMPORAL_DECAY_FACTOR,
        }
        self.nodes['sakr'].append(sakr_node)

        # Apply temporal decay (λ=0.95) to existing SAKR confidence
        # This decay applies to SAKR confidence, not to the temporal edges.
        for n in self.nodes['sakr'][:-1]:
            n['confidence'] *= self.TEMPORAL_DECAY_FACTOR

        # Extract a reusable successful pattern at insertion time.  This was
        # previously located after the return statement of the retrieval
        # method, making the pattern store permanently empty during normal
        # optimization runs.
        if outcome_reward > 0.01:
            self._extract_successful_pattern(
                state_node, action_node, outcome_node, causal_edge
            )

    def query_topk_sakr_by_similarity(self, state_vector, top_k: int = 5):
        """
        Paper L248: Retrieve the top-k SAKR 5-tuple nodes from K by
        cosine similarity ρ_sim(s_t, s_i) on the 12-dim state vector.
        Returns a list of sakr nodes ordered by decreasing similarity.
        """
        if not self.nodes['sakr']:
            return []
        s = self._similarity_vector(state_vector)
        sims = []
        for n in self.nodes['sakr']:
            ctx = self._similarity_vector(n.get('context', {}))
            denom = (np.linalg.norm(s) * np.linalg.norm(ctx)) + 1e-12
            sim = float(np.dot(s, ctx) / denom) if denom > 0 else 0.0
            sims.append((sim, n))
        sims.sort(key=lambda x: -x[0])
        return [n for _, n in sims[:top_k]]

    def _similarity_vector(self, context) -> np.ndarray:
        """Encode stored dictionaries and live states through the same path.

        The similarity component itself is excluded to avoid recursively
        matching previous similarity scores. Neural clipping is local here;
        the raw stagnation counter remains available to the runtime trigger.
        """
        if isinstance(context, dict):
            context = context.get('state_vector', self._state_dict_to_vector(context))
        vector = np.asarray(context, dtype=float).reshape(-1)
        if vector.size != 12:
            raise ValueError("Knowledge retrieval requires a 12-dimensional state")
        vector = np.clip(np.nan_to_num(vector, nan=0., posinf=10., neginf=-10.), -10., 10.)
        vector[6] = 0.
        return vector

    def max_state_similarity(self, state_vector) -> float:
        """Maximum cosine match with this run's stored SAKR contexts."""
        query = self._similarity_vector(state_vector)
        matches = self.query_topk_sakr_by_similarity(query, top_k=1)
        if not matches:
            return 0.
        context = self._similarity_vector(matches[0]['context'])
        denominator = np.linalg.norm(query) * np.linalg.norm(context)
        similarity = np.dot(query, context) / denominator if denominator > 0 else 0.
        return float(np.clip(similarity, 0., 1.))
    
    def _extract_successful_pattern(self, state_node: Dict, action_node: Dict, 
                                    outcome_node: Dict, causal_edge: Dict):
        """Extract pattern from successful case"""
        pattern_id = self._generate_node_id()
        
        pattern = {
            'id': pattern_id,
            'state_features': self._extract_state_features(state_node['data']),
            'action_type': action_node['data'].get('strategy', 'unknown'),
            'effectiveness': outcome_node['data'].get('fitness_improvement', 0),
            'context': causal_edge['context']
        }
        
        self.nodes['patterns'].append(pattern)
        
        # Add correlation edges to similar patterns
        for existing_pattern in self.nodes['patterns'][:-1]:
            similarity = self._compute_pattern_similarity(pattern, existing_pattern)
            if similarity > 0.7:
                self.edges['correlates'].append({
                    'from': pattern_id,
                    'to': existing_pattern['id'],
                    'similarity': similarity
                })
    
    def _extract_state_features(self, state_data: Dict) -> Dict:
        """Extract key features from state"""
        return {
            'phase': state_data.get('phase', 'unknown'),
            'diversity': state_data.get('diversity', 0),
            'urgency': state_data.get('urgency', 'normal'),
            'stagnation': state_data.get('stagnation', 0)
        }
    
    def _compute_pattern_similarity(self, pattern1: Dict, pattern2: Dict) -> float:
        """\n        Compute similarity between two patterns\n        (Paper 7.1.2: sim(k_s, k_t) = α·concept_sim + β·structure_sim)\n        """
        feat1 = pattern1['state_features']
        feat2 = pattern2['state_features']
        
        # Concept similarity (semantic matching)
        concept_sim = 0.0
        if feat1.get('phase') == feat2.get('phase'):
            concept_sim += 0.5
        if feat1.get('urgency') == feat2.get('urgency'):
            concept_sim += 0.5
        
        # Structure similarity (numerical feature matching)
        structure_sim = 0.0
        if abs(feat1.get('diversity', 0) - feat2.get('diversity', 0)) < 0.2:
            structure_sim += 0.5
        if abs(feat1.get('stagnation', 0) - feat2.get('stagnation', 0)) < 10:
            structure_sim += 0.5
        
        # Paper formula: sim = α·concept_sim + β·structure_sim
        similarity = self.alpha * concept_sim + self.beta * structure_sim
        
        return similarity
    
    def compute_semantic_similarity(self, source_concept: str, target_concepts: List[str]) -> float:
        """
        Compute semantic similarity between source concept and target domain concepts
        (Paper 7.1.2 Semantic Similarity Calculation)
        
        Args:
            source_concept: Concept from source domain
            target_concepts: List of concepts in target domain
            
        Returns:
            Maximum semantic similarity score
        """

        if not target_concepts:
            return 0.0
        
        # Predefined concept mappings (Paper Table 7.2.2)
        concept_mappings = {
            # MUCTA -> WSN mappings
            ('task_load_balance', 'node_coverage_balance'): 0.89,
            ('uav_path_optimization', 'node_position_optimization'): 0.82,
            ('communication_connectivity', 'network_connectivity'): 0.95,
            ('energy_consumption', 'sensor_energy_optimization'): 0.91,
            ('multi_agent_coordination', 'multi_node_collaboration'): 0.76,
            # Generic mappings
            ('exploration', 'global_search'): 0.85,
            ('exploitation', 'local_search'): 0.85,
            ('diversity', 'population_spread'): 0.90,
            ('convergence', 'solution_quality'): 0.80,
        }
        
        max_sim = 0.0
        source_lower = source_concept.lower().replace(' ', '_')
        
        for target in target_concepts:
            target_lower = target.lower().replace(' ', '_')
            
            # Check predefined mappings
            key1 = (source_lower, target_lower)
            key2 = (target_lower, source_lower)
            
            if key1 in concept_mappings:
                max_sim = max(max_sim, concept_mappings[key1])
            elif key2 in concept_mappings:
                max_sim = max(max_sim, concept_mappings[key2])
            elif source_lower == target_lower:
                max_sim = max(max_sim, 1.0)
            else:
                # Simple string similarity fallback
                common_words = set(source_lower.split('_')) & set(target_lower.split('_'))
                if common_words:
                    word_sim = len(common_words) / max(len(source_lower.split('_')), len(target_lower.split('_')))
                    max_sim = max(max_sim, word_sim * 0.7)
        
        return max_sim
    
    def extract_causal_chain_with_llm(self, history: List[Dict]) -> List[Dict]:
        """
        Extract causal chains using LLM with deep reasoning
        
        Args:
            history: Optimization history records
            
        Returns:
            List of causal chains with confidence scores
        """

        if not self.llm or not self.llm.use_api:
            return self._rule_based_causal_extraction(history)
        
        # Prepare LLM input
        history_summary = self._summarize_history(history[-20:])
        
        system_prompt = """You are an expert in causal inference for evolutionary optimization.
Your task is to identify causal relationships between optimization states, actions, and outcomes.

**Causal Analysis Principles:**
1. **Temporal precedence:** Cause must precede effect
2. **Correlation strength:** Strong correlation suggests causation
3. **Mechanism plausibility:** Explain why cause leads to effect
4. **Confounding elimination:** Rule out alternative explanations

**Pattern Types:**
- State patterns: Low diversity, high stagnation, specific phase
- Action patterns: Parameter changes, strategy shifts
- Outcome patterns: Fitness improvement, convergence, divergence

**Causal Strength Assessment:**
- Strong (0.8-1.0): Clear mechanism, consistent effect
- Medium (0.5-0.8): Plausible mechanism, variable effect
- Weak (0.3-0.5): Correlation only, unclear mechanism"""

        prompt = f"""Analyze this optimization trajectory and extract causal chains:

**Trajectory Data:**
{history_summary}

**Analysis Tasks:**
1. Identify state patterns that triggered actions
2. Trace actions to their outcomes
3. Assess causal strength based on mechanism plausibility
4. Provide evidence from specific iteration ranges

**Output Format (JSON only):**
{{
    "causal_chains": [
        {{
            "cause_state": "<state description with metrics>",
            "trigger_condition": "<specific condition>",
            "action_taken": "<strategy/parameter change>",
            "outcome": "<effect description>",
            "mechanism": "<why this cause leads to effect>",
            "strength": <float 0-1>,
            "iterations": "<range like '10-15'>",
            "confidence": <float 0-1>
        }}
    ],
    "key_insights": ["<insight1>", "<insight2>"]
}}

Provide ONLY the JSON object."""
        
        response = self.llm._call_llm(prompt, system_prompt, "json")
        
        # Use robust parsing
        if hasattr(self.llm, '_parse_llm_response'):
            result = self.llm._parse_llm_response(response, expected_keys=["causal_chains"])
            if result:
                return result.get('causal_chains', [])
        
        # Fallback parsing
        try:
            causal_info = json.loads(response)
            return causal_info.get('causal_chains', [])
        except:
            return self._rule_based_causal_extraction(history)
    
    def _summarize_history(self, history: List[Dict]) -> str:
        """Summarize optimization history"""
        summary_lines = []
        for i, record in enumerate(history):
            summary_lines.append(
                f"Step {i}: diversity={record.get('diversity', 0):.3f}, "
                f"fitness_improvement={record.get('fitness_improvement', 0):.6f}, "
                f"strategy={record.get('strategy', 'unknown')}"
            )
        return "\n".join(summary_lines)
    
    def _rule_based_causal_extraction(self, history: List[Dict]) -> List[Dict]:
        """Rule-based causal extraction (fallback)"""
        causal_chains = []
        
        for i in range(1, len(history)):
            prev = history[i-1]
            curr = history[i]
            
            improvement = curr.get('fitness_improvement', 0) - prev.get('fitness_improvement', 0)
            
            if improvement > 0.01:
                causal_chains.append({
                    'cause': f"diversity={prev.get('diversity', 0):.2f}",
                    'action': prev.get('strategy', 'unknown'),
                    'effect': f"fitness improved by {improvement:.6f}",
                    'strength': min(improvement / 0.1, 1.0)
                })
        
        return causal_chains
    
    def reason_on_graph(self, current_state: Dict) -> Optional[Dict]:
        """
        Reason on knowledge graph to recommend best strategy
        
        Args:
            current_state: Current state
            
        Returns:
            Recommended strategy
        """

        # Find similar historical states
        similar_states = self._find_similar_states(current_state)
        
        if not similar_states:
            return None
        
        # Extract successful paths from these states
        successful_paths = self._extract_successful_paths(similar_states)
        
        if not successful_paths:
            return None
        
        # Use LLM for comprehensive reasoning (if available)
        if self.llm and self.llm.use_api:
            return self._llm_reasoning(current_state, successful_paths)
        else:
            # Rule-based: select most effective path
            best_path = max(successful_paths, key=lambda x: x.get('effectiveness', 0))
            return best_path['action']
    
    def _find_similar_states(self, current_state: Dict, top_k: int = 5) -> List[Dict]:
        """Find similar historical states"""
        current_features = self._extract_state_features(current_state)
        
        similarities = []
        for state_node in self.nodes['states']:
            state_features = self._extract_state_features(state_node['data'])
            similarity = self._compute_feature_similarity(current_features, state_features)
            similarities.append((similarity, state_node))
        
        # Return top_k most similar
        similarities.sort(reverse=True, key=lambda x: x[0])
        return [node for _, node in similarities[:top_k]]
    
    def _compute_feature_similarity(self, feat1: Dict, feat2: Dict) -> float:
        """Compute feature similarity"""
        similarity = 0.0
        
        if feat1.get('phase') == feat2.get('phase'):
            similarity += 0.4
        if feat1.get('urgency') == feat2.get('urgency'):
            similarity += 0.3
        
        diversity_diff = abs(feat1.get('diversity', 0) - feat2.get('diversity', 0))
        similarity += max(0, 0.3 * (1 - diversity_diff))
        
        return similarity
    
    def _extract_successful_paths(self, similar_states: List[Dict]) -> List[Dict]:
        """Extract successful paths with temporal decay (Paper §III-E: λ_decay=0.95)"""
        successful_paths = []
        current_epoch = len(self.edges['causes'])
        
        for state_node in similar_states:
            # Find causal edges from this state
            for edge in self.edges['causes']:
                if edge['from'] == state_node['id'] and edge['strength'] > 0.01:
                    # Apply temporal decay: strength * λ^(current_epoch - edge_epoch)
                    age = current_epoch - edge.get('epoch', 0)
                    decayed_strength = edge['strength'] * (self.TEMPORAL_DECAY_FACTOR ** age)
                    
                    if decayed_strength < 0.005:
                        continue  # Skip edges that have decayed below threshold
                    
                    # Find corresponding action
                    action_node = next((n for n in self.nodes['actions'] 
                                      if n['id'] == edge['via']), None)
                    if action_node:
                        successful_paths.append({
                            'state': state_node,
                            'action': action_node['data'],
                            'effectiveness': decayed_strength,
                            'context': edge['context']
                        })
        
        return successful_paths
    
    def _llm_reasoning(self, current_state: Dict, successful_paths: List[Dict]) -> Dict:
        """Use LLM for reasoning"""
        paths_summary = "\n".join([
            f"- Strategy: {p['action'].get('strategy', 'unknown')}, "
            f"Effectiveness: {p['effectiveness']:.3f}"
            for p in successful_paths[:5]
        ])
        
        prompt = f"""
Current state: {json.dumps(current_state, ensure_ascii=False, indent=2)}

Successful strategies in historically similar situations:
{paths_summary}

Analyze comprehensively and recommend the best strategy, return in JSON:
{{
  "recommended_strategy": "strategy_name",
  "parameters": {{"key": value}},
  "reason": "recommendation rationale"
}}
"""

        
        response = self.llm._call_llm(prompt)
        
        try:
            recommendation = json.loads(response)
            return recommendation
        except:
            # Fallback: return most effective strategy
            best_path = max(successful_paths, key=lambda x: x['effectiveness'])
            return best_path['action']
    
    def detect_contradictions(self, use_llm: bool = True) -> List[Dict]:
        """
        Detect and analyze strategy contradictions
        
        Args:
            use_llm: Use LLM for deep contradiction analysis
            
        Returns:
            List of detected contradictions with explanations
        """

        contradictions = []
        
        # Find similar actions with different/opposite effects
        for i, pattern1 in enumerate(self.nodes['patterns']):
            for pattern2 in self.nodes['patterns'][i+1:]:
                # Check if actions are similar
                if pattern1['action_type'] == pattern2['action_type']:
                    # Check effectiveness difference
                    eff_diff = abs(pattern1['effectiveness'] - pattern2['effectiveness'])
                    
                    # Significant difference suggests context-dependent effectiveness
                    if eff_diff > 0.05:
                        contradiction = {
                            'pattern1': pattern1,
                            'pattern2': pattern2,
                            'type': 'context_dependent',
                            'effectiveness_diff': eff_diff
                        }
                        
                        # Use LLM for deep analysis
                        if use_llm and self.llm and self.llm.use_api:
                            explanation = self._llm_analyze_contradiction(pattern1, pattern2)
                            contradiction['llm_explanation'] = explanation
                        else:
                            contradiction['explanation'] = (
                                f"Same action '{pattern1['action_type']}' shows different "
                                f"effectiveness: {pattern1['effectiveness']:.3f} vs "
                                f"{pattern2['effectiveness']:.3f}"
                            )
                        
                        contradictions.append(contradiction)
                        
                        # Add contradiction edge
                        self.edges['contradicts'].append({
                            'from': pattern1['id'],
                            'to': pattern2['id'],
                            'type': 'context_dependent',
                            'strength': eff_diff
                        })
        
        return contradictions
    
    def _llm_analyze_contradiction(self, pattern1: Dict, pattern2: Dict) -> str:
        """Use LLM to explain contradiction"""
        system_prompt = """You are an expert in analyzing optimization strategy effectiveness.
Explain why the same strategy produces different results in different contexts."""
        
        prompt = f"""Analyze why the same strategy shows different effectiveness:

**Pattern 1:**
- State: {pattern1['state_features']}
- Action: {pattern1['action_type']}
- Effectiveness: {pattern1['effectiveness']:.3f}
- Context: {pattern1.get('context', {})}

**Pattern 2:**
- State: {pattern2['state_features']}
- Action: {pattern2['action_type']}
- Effectiveness: {pattern2['effectiveness']:.3f}
- Context: {pattern2.get('context', {})}

Explain in 2-3 sentences why the effectiveness differs, focusing on context differences."""
        
        response = self.llm._call_llm(prompt, system_prompt)
        return response.strip()
    
    def cross_domain_semantic_mapping(self, 
                                     source_problem: str, 
                                     target_problem: str,
                                     source_patterns: List[Dict]) -> List[Dict]:
        """
        Map successful patterns from source problem domain to target domain using LLM
        (Paper Chapter 7.2.2: Cross-Domain Semantic Mapping)
        
        Paper Transfer Thresholds:
        - ρ ≥ 0.6: Effective transfer
        - ρ ≥ 0.7: Significant effect
        - ρ < 0.4: Negative transfer risk
        
        Args:
            source_problem: Source problem type (e.g., "MUCTA")
            target_problem: Target problem type (e.g., "WSN")
            source_patterns: Successful patterns from source domain
            
        Returns:
            Mapped strategies applicable to target domain with transferability scores
        """
        if not self.llm or not self.llm.use_api:
            return self._rule_based_domain_mapping(source_patterns)
        
        system_prompt = """You are an expert in cross-domain knowledge transfer, responsible for mapping optimization strategies from one problem domain to another.

**Mapping Principles (Paper 7.1.2):**
1. **Abstract Patterns**: Extract high-level principles from the source domain
2. **Identify Analogies**: Find structural similarities between domains
3. **Adapt Strategies**: Translate actions to the target domain context
4. **Assess Transferability**: Evaluate transfer confidence

**Transfer Effectiveness Thresholds:**
- ρ ≥ 0.7: Significant effect
- ρ ≥ 0.6: Effective transfer
- ρ < 0.4: Negative transfer risk

**Example Mapping:**
Source: "Increase elimination to escape local optima (Rastrigin)"
Target: "Increase solution pruning to escape suboptimal reactor states (Industrial)"
Transferability: High - both handle avoiding poor local solutions"""

        # Prepare source patterns summary
        patterns_summary = "\n".join([
            f"{i+1}. State: {p['state_features']}, "
            f"Action: {p['action_type']}, "
            f"Effectiveness: {p['effectiveness']:.3f}"
            for i, p in enumerate(source_patterns[:5])
        ])
        
        prompt = f"""Map successful patterns from source domain to target domain:

**Source Domain:** {source_problem}
**Target Domain:** {target_problem}

**Source Domain Patterns:**
{patterns_summary}

**Mapping Task:**
For each pattern, provide:
1. Abstract principle (domain-agnostic)
2. Analogous situation in the target domain
3. Adapted target domain strategy
4. Transferability confidence (0-1)

**Output Format (JSON only):**
{{
    "mappings": [
        {{
            "source_pattern_id": <int>,
            "abstract_principle": "<high-level principle>",
            "target_analogy": "<situation in target domain>",
            "adapted_strategy": "<target domain strategy>",
            "transferability": <float 0-1>,
            "rationale": "<why this transfer makes sense>",
            "transfer_type": "direct/structural/abstract"
        }}
    ],
    "overall_confidence": <float 0-1>,
    "negative_transfer_risks": ["<risk 1>", "<risk 2>"]
}}

Provide JSON object only."""
        
        response = self.llm._call_llm(prompt, system_prompt, "json")
        
        # Parse response
        if hasattr(self.llm, '_parse_llm_response'):
            result = self.llm._parse_llm_response(response, expected_keys=["mappings"])
            if result:
                mappings = result.get('mappings', [])
                # Filter by transferability threshold
                return self._filter_by_transferability(mappings)
        
        # Fallback parsing
        try:
            mapping_result = json.loads(response)
            mappings = mapping_result.get('mappings', [])
            return self._filter_by_transferability(mappings)
        except:
            return self._rule_based_domain_mapping(source_patterns)
    
    def _filter_by_transferability(self, mappings: List[Dict]) -> List[Dict]:
        """
        Filter mappings by transferability threshold (Paper 7.5.3)
        
        - Keep mappings with ρ ≥ 0.6 (effective transfer)
        - Mark mappings with ρ < 0.4 as negative transfer risk
        """
        filtered = []
        for mapping in mappings:
            transferability = mapping.get('transferability', 0)
            
            if transferability >= self.EFFECTIVE_TRANSFER_THRESHOLD:
                mapping['transfer_status'] = 'effective'
                if transferability >= self.SIGNIFICANT_TRANSFER_THRESHOLD:
                    mapping['transfer_status'] = 'significant'
                filtered.append(mapping)
            elif transferability < self.NEGATIVE_TRANSFER_THRESHOLD:
                mapping['transfer_status'] = 'negative_risk'
                # Don't include in results but log warning
                print(f"Warning: Negative transfer risk detected for pattern {mapping.get('source_pattern_id')}")
        
        return filtered
    
    def _rule_based_domain_mapping(self, patterns: List[Dict]) -> List[Dict]:
        """

        Simple rule-based domain mapping (fallback)
        (Paper 7.5.3: Conservative transfer with effectiveness-based confidence)
        """
        mappings = []
        
        for i, pattern in enumerate(patterns):
            effectiveness = pattern.get('effectiveness', 0)
            
            # Paper: strategies that work generally transfer
            # Conservative estimate: transferability = min(effectiveness * 2, 0.7)
            if effectiveness > 0.05:
                transferability = min(effectiveness * 2, 0.7)
                
                # Check against thresholds
                if transferability >= self.EFFECTIVE_TRANSFER_THRESHOLD:
                    mappings.append({
                        'source_pattern_id': i,
                        'abstract_principle': f"Strategy {pattern['action_type']} is effective",
                        'adapted_strategy': pattern['action_type'],  # Direct transfer
                        'transferability': transferability,
                        'transfer_status': 'effective' if transferability >= self.SIGNIFICANT_TRANSFER_THRESHOLD else 'moderate',
                        'rationale': "Direct transfer based on effectiveness",
                        'transfer_type': 'direct'
                    })
                elif transferability < self.NEGATIVE_TRANSFER_THRESHOLD:
                    print(f"Warning: Pattern {i} has low transferability ({transferability:.2f}), skipping")
        
        return mappings
    
    def compute_transfer_potential(self, source_domain: str, target_domain: str) -> Dict:
        """

        Compute transfer potential between domains (Paper Theorem 3)
        
        Paper Formula:
        ΔP_transfer ≤ ρ · P_potential · (1 - ξ(K_S, K_T))
        
        Args:
            source_domain: Source domain identifier
            target_domain: Target domain identifier
            
        Returns:
            Transfer potential metrics
        """
        # Get patterns from source domain
        source_patterns = [p for p in self.nodes['patterns'] 
                         if p.get('context', {}).get('domain') == source_domain]
        
        if not source_patterns:
            return {
                'structural_similarity': 0,
                'transfer_potential': 0,
                'recommendation': 'insufficient_data'
            }
        
        # Estimate structural similarity based on pattern characteristics
        avg_effectiveness = np.mean([p.get('effectiveness', 0) for p in source_patterns])
        
        # Predefined domain similarities (Paper Supplementary Appendix I)
        # MUCTA ≡ UAV task assignment; ρ values from paper Table 9
        domain_similarities = {
            ('MUCTA', 'UAV'): 0.85,
            ('MUCTA', 'WSN'): 0.71,   # Paper: ρ₁=0.65, ρ₂=0.72, ρ₃=0.74 → 0.71
            ('MUCTA', 'facility_location'): 0.45,
            ('MUCTA', 'function_optimization'): 0.35,
            ('CEC2020', 'CEC2022'): 0.80,
            ('UAV', 'WSN'): 0.71,     # Same as MUCTA→WSN (MUCTA ≡ UAV)
        }
        
        key1 = (source_domain, target_domain)
        key2 = (target_domain, source_domain)
        
        if key1 in domain_similarities:
            rho = domain_similarities[key1]
        elif key2 in domain_similarities:
            rho = domain_similarities[key2]
        else:
            rho = 0.5  # Default moderate similarity
        
        # Compute transfer potential with confidence discount (Paper §III-E)
        p_potential = avg_effectiveness
        xi = 0.1  # Knowledge compatibility loss (estimated)
        
        # Apply δ_transfer confidence discount for cross-domain transfer
        transfer_potential = rho * p_potential * (1 - xi) * self.TRANSFER_CONFIDENCE_DISCOUNT
        
        # Determine recommendation based on thresholds
        if rho >= self.SIGNIFICANT_TRANSFER_THRESHOLD:
            recommendation = 'highly_recommended'
        elif rho >= self.EFFECTIVE_TRANSFER_THRESHOLD:
            recommendation = 'recommended'
        elif rho >= self.NEGATIVE_TRANSFER_THRESHOLD:
            recommendation = 'cautious'
        else:
            recommendation = 'not_recommended'
        
        return {
            'structural_similarity': rho,
            'potential_improvement': p_potential,
            'compatibility_loss': xi,
            'transfer_potential': transfer_potential,
            'recommendation': recommendation,
            'source_patterns_count': len(source_patterns)
        }
    
    def get_statistics(self) -> Dict:
        """Get knowledge graph statistics"""
        return {
            'total_states': len(self.nodes['states']),
            'total_actions': len(self.nodes['actions']),
            'total_patterns': len(self.nodes['patterns']),
            'causal_edges': len(self.edges['causes']),
            'correlations': len(self.edges['correlates']),
            'contradictions': len(self.edges['contradicts']),
            'sakr_components': {
                'concepts': len(self.concepts),
                'relations': len(self.relations),
                'strategies': len(self.strategies),
                'conditions': len(self.conditions)
            },
            'transfer_thresholds': {
                'effective': self.EFFECTIVE_TRANSFER_THRESHOLD,
                'significant': self.SIGNIFICANT_TRANSFER_THRESHOLD,
                'negative_risk': self.NEGATIVE_TRANSFER_THRESHOLD
            },
            'similarity_weights': {
                'alpha_concept': self.alpha,
                'beta_structure': self.beta
            }
        }
    
    @property
    def summary(self) -> Dict:
        """Get a summary dictionary of the knowledge graph state."""
        return {
            'num_nodes': sum(len(v) for v in self.nodes.values()),
            'num_edges': sum(len(v) for v in self.edges.values()),
            'num_patterns': len(self.nodes.get('patterns', [])),
            'num_states': len(self.nodes.get('states', [])),
            'num_actions': len(self.nodes.get('actions', [])),
            'num_outcomes': len(self.nodes.get('outcomes', [])),
            'num_concepts': len(self.concepts),
            'num_strategies': len(self.strategies),
        }

    def save_knowledge_graph(self, filepath: str):
        """Save knowledge graph to file"""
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
        
        graph_data = {
            'nodes': convert_numpy(self.nodes),
            'edges': convert_numpy(self.edges),
            'problem_solution_map': convert_numpy(dict(self.problem_solution_map)),
            'node_id_counter': self.node_id_counter
        }
        
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(graph_data, f, ensure_ascii=False, indent=2)
    
    def load_knowledge_graph(self, filepath: str):
        """Load knowledge graph from file"""
        with open(filepath, 'r', encoding='utf-8') as f:
            graph_data = json.load(f)
        
        self.nodes = graph_data['nodes']
        self.edges = graph_data['edges']
        self.problem_solution_map = defaultdict(list, graph_data.get('problem_solution_map', {}))
        self.node_id_counter = graph_data.get('node_id_counter', 0)
    
    def get_successful_patterns_summary(self, top_k: int = 5) -> str:
        """

        Get a summary of successful patterns for LLM context
        
        Args:
            top_k: Number of top patterns to include
            
        Returns:
            Formatted string summary of successful patterns
        """
        if not self.nodes['patterns']:
            return "No successful patterns recorded yet."
        
        # Sort patterns by effectiveness
        sorted_patterns = sorted(
            self.nodes['patterns'], 
            key=lambda x: x.get('effectiveness', 0), 
            reverse=True
        )[:top_k]
        
        summary_lines = ["**Historical Successful Patterns:**"]
        for i, pattern in enumerate(sorted_patterns, 1):
            state_feat = pattern.get('state_features', {})
            summary_lines.append(
                f"{i}. Phase: {state_feat.get('phase', 'unknown')}, "
                f"Urgency: {state_feat.get('urgency', 'normal')} → "
                f"Strategy: {pattern.get('action_type', 'unknown')} "
                f"(Effectiveness: {pattern.get('effectiveness', 0):.3f})"
            )
        
        return "\n".join(summary_lines)
    
    def compute_max_cosine_similarity(self, population: 'np.ndarray', fitness: 'np.ndarray',
                                       iteration: int, max_iter: int, omega: 'np.ndarray',
                                       diversity: float, stagnation_count: int) -> float:
        """
        Compute max cosine similarity between current state and all stored SAKR contexts.
        Paper Reference: Section III-B, Eq.(1) rho_sim component.
        
        Args:
            population: Current population matrix
            fitness: Current fitness values
            iteration: Current iteration number
            max_iter: Maximum iterations
            omega: Learning ability array
            diversity: Population diversity
            stagnation_count: Raw stagnation count
            
        Returns:
            Maximum cosine similarity (0.0 if KG is empty)
        """

        import numpy as np
        
        # Build current 12D state vector (matching paper Eq.1)
        iter_ratio = iteration / max_iter
        f_best = np.min(fitness)
        f_worst = np.max(fitness)
        f_mean = np.mean(fitness)
        f_std = np.std(fitness)
        f_med = np.median(fitness)
        
        # Use current-population-based normalization for KG comparison
        f_range = abs(f_worst - f_best)
        tilde_f_best = (f_best - f_worst) / (f_range + 1e-10) if f_range > 1e-10 else 0.0
        tilde_f_med = (f_med - f_worst) / (f_range + 1e-10) if f_range > 1e-10 else 0.0
        cv_f = f_std / (abs(f_mean) + 1e-10) if abs(f_mean) > 1e-10 else 0.0
        
        k = max(5, int(0.01 * max_iter))
        delta_f_rate = 0.0  # simplified for KG context
        
        omega_avg = np.mean(omega)
        omega_std = np.std(omega)
        tilde_N = len(population) / max(1, len(population))
        R_f = abs(tilde_f_best - tilde_f_med) / (tilde_f_med + 1e-8) if abs(tilde_f_med) > 1e-10 else 0.0
        
        current_vec = np.array([
            iter_ratio, tilde_f_best, cv_f, diversity, delta_f_rate,
            float(stagnation_count), 0.0, omega_avg, omega_std, tilde_N, tilde_f_med, R_f
        ])
        current_vec = np.nan_to_num(current_vec, nan=0.0)
        current_norm = np.linalg.norm(current_vec)
        if current_norm < 1e-10:
            return 0.0
        
        max_sim = 0.0
        for node in self.nodes.get('states', []):
            ctx = node.get('data', {})
            if isinstance(ctx, dict):
                stored_vec = self._state_dict_to_vector(ctx)
                if stored_vec is not None:
                    stored_norm = np.linalg.norm(stored_vec)
                    if stored_norm > 1e-10:
                        sim = np.dot(current_vec, stored_vec) / (current_norm * stored_norm)
                        max_sim = max(max_sim, sim)
        
        return float(np.clip(max_sim, 0.0, 1.0))
    
    def _state_dict_to_vector(self, state_dict: Dict) -> 'np.ndarray':
        """Convert a stored state dict to a 12D vector for cosine comparison."""
        import numpy as np
        vec = np.zeros(12)
        vec[0] = float(state_dict.get('iter_ratio', 0))
        vec[1] = float(state_dict.get('tilde_f_best', 0))
        vec[2] = float(state_dict.get('cv_f', 0))
        vec[3] = float(state_dict.get('sigma_div', state_dict.get('diversity', 0)))
        vec[4] = float(state_dict.get('delta_f_rate', 0))
        vec[5] = float(state_dict.get('n_stag', state_dict.get('stagnation', 0)))
        vec[6] = 0.0  # rho_sim placeholder
        vec[7] = float(state_dict.get('omega_avg', 0))
        vec[8] = float(state_dict.get('omega_std', 0))
        vec[9] = float(state_dict.get('tilde_N', 1.0))
        vec[10] = float(state_dict.get('tilde_f_med', 0))
        vec[11] = float(state_dict.get('R_f', 0))
        return vec

    def get_context_for_llm(self, current_state: Dict) -> Dict:
        """
        Get knowledge graph context for LLM prompts
        
        Args:
            current_state: Current optimization state
            
        Returns:
            Context dictionary for LLM
        """

        context = {
            'patterns_summary': self.get_successful_patterns_summary(),
            'similar_historical_states': [],
            'recommended_actions': []
        }

        if 'state_vector' in current_state:
            matches = self.query_topk_sakr_by_similarity(current_state['state_vector'], top_k=3)
            for node in matches:
                stored = node.get('context', {})
                context['similar_historical_states'].append({
                    'phase': stored.get('phase', 'unknown') if isinstance(stored, dict) else 'unknown',
                    'state_vector': self._similarity_vector(stored).tolist(),
                })
                action = node.get('strategy', {})
                context['recommended_actions'].append({
                    'strategy': action.get('macro_strategy_name', action.get('strategy', 'unknown')),
                    'effectiveness': node.get('outcome', {}).get('fitness_improvement', 0.),
                    'confidence': node.get('confidence', 0.),
                })
            return context
        
        # Find similar historical states
        similar_states = self._find_similar_states(current_state, top_k=3)
        for state_node in similar_states:
            state_data = state_node.get('data', {})
            context['similar_historical_states'].append({
                'phase': state_data.get('phase', 'unknown'),
                'diversity': state_data.get('diversity', 0),
                'urgency': state_data.get('urgency', 'normal')
            })
        
        # Get recommended actions from successful paths
        successful_paths = self._extract_successful_paths(similar_states)
        for path in successful_paths[:3]:
            action = path.get('action', {})
            context['recommended_actions'].append({
                'strategy': action.get('strategy', 'unknown'),
                'effectiveness': path.get('effectiveness', 0)
            })
        
        return context


if __name__ == "__main__":
    # Test knowledge graph
    kg = EvolutionaryKnowledgeGraph()
    
    # Add test trajectory
    trajectory = {
        'state': {'phase': 'exploration', 'diversity': 0.25, 'urgency': 'attention'},
        'action': {'strategy': 'increase_competition', 'params': {'intensity': 0.8}},
        'outcome': {'fitness_improvement': 0.05},
        'context': {'iteration': 100}
    }
    
    kg.add_optimization_trajectory(trajectory)
    
    # Print statistics
    print("Knowledge Graph Statistics:", kg.get_statistics())
    
    # Test reasoning
    current_state = {'phase': 'exploration', 'diversity': 0.22, 'urgency': 'attention'}
    recommendation = kg.reason_on_graph(current_state)
    print("Recommendation:", recommendation)
