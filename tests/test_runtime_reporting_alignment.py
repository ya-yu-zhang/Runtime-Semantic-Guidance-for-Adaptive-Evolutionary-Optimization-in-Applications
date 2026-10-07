"""Behavioral regressions for retained results and versioned execution fixes."""
from pathlib import Path
import hashlib

import numpy as np

from core.integration import LLMRLCCCAOptimizer
from core.knowledge_graph_memory import EvolutionaryKnowledgeGraph
from experiments.algorithm_registry import AlgorithmFactory
from experiments.unified_runner import run_single_trial
from tools.sync_paper_results import rank_statistics
from utils.metrics import compute_diversity
from wsn.wsn_optimizer import ForestFireWSNOptimizer


def config():
    return {
        'llm': {'enabled': False, 'min_diagnosis_interval': 5},
        'rl': {'enabled': False},
        'ccca': {'N_pop': 8, 'max_iter': 100, 'k_help': 3, 'S_threshold': 3,
                 'R_helpers': 2, 'sigma': .4, 'eta': .8, 'theta': .6,
                 'omega_min': .1, 'omega_max': .9, 'z_eliminate': 2},
        'experiment': {'max_fes': 1000, 'max_iter': 100, 'random_seed': None},
        'enable_knowledge_graph': False, 'enable_distillation': False,
        'enable_landscape_analysis': False, 'enable_transfer': False,
    }


def optimizer():
    opt = LLMRLCCCAOptimizer(lambda x: 1., 2, (-1., 1.), config())
    opt.ccca.initialize()
    opt.llm_enabled = True  # Exercise scheduling without a remote request.
    return opt


def test_stagnation_above_ten_reaches_runtime_trigger():
    opt = optimizer()
    opt.fitness_history = [1.] * 31
    state = opt._extract_state_features(10)
    assert state[5] == 30
    state[3] = .3
    accepted, reason = opt._diagnosis_trigger(10, state)
    assert accepted and reason == 'stagnation=30>=15'


def test_cooldown_does_not_consume_pending_milestone():
    opt = optimizer()
    state = np.zeros(12)
    state[0], state[3] = .26, .3
    opt.last_diagnosis_iter = 23
    assert not opt._diagnosis_trigger(26, state)[0]
    assert .25 not in opt.diagnosed_milestones
    assert opt._diagnosis_trigger(28, state) == (True, 'milestone=25%')
    assert .25 in opt.diagnosed_milestones


def test_diversity_threshold_is_invariant_to_domain_units():
    population = np.array([[0., 0.], [2., 2.]])
    assert compute_diversity(population, (0., 2.)) == 1.
    assert compute_diversity(100 * population, (0., 200.)) == 1.
    assert compute_diversity(population) > 1.  # Legacy distance API remains available.


def test_sakr_dictionary_context_is_retrieved_on_live_state():
    kg = EvolutionaryKnowledgeGraph()
    state = np.arange(12, dtype=float) / 12
    stored = state.copy()
    stored[6] = .99  # Similarity is not recursively included in matching.
    kg.add_optimization_trajectory({
        'state': {'phase': 'exploration', 'state_vector': stored.tolist()},
        'action': {'macro_strategy_name': 'exploration'},
        'outcome': {'fitness_improvement': .2}, 'context': {},
    })
    assert kg.query_topk_sakr_by_similarity(state)[0]['strategy']['macro_strategy_name'] == 'exploration'
    assert np.isclose(kg.max_state_similarity(state), 1.)
    context = kg.get_context_for_llm({'state_vector': state.tolist()})
    assert context['recommended_actions'][0]['strategy'] == 'exploration'


def test_shrinking_population_uses_actual_fe_budget_including_partial_generation():
    cfg = config()
    cfg['ccca']['N_pop'] = 20
    cfg['experiment']['max_fes'] = 137
    calls = []
    opt = AlgorithmFactory.get_algorithm('LSHADE-RSP', 3, (-1., 1.), cfg)
    def objective(x):
        calls.append(x.copy())
        return float(np.sum(x*x))
    _, _, history = opt.optimize(objective)
    assert opt.n_evals == len(calls) == 137
    assert len(history) == len(opt.history_fes)
    assert opt.history_fes[0] == 20 and opt.history_fes[-1] == 137
    assert all(a < b for a, b in zip(opt.history_fes, opt.history_fes[1:]))


def test_normalized_wsn_evaluation_is_repeatable_and_does_not_mutate_candidate():
    problem = ForestFireWSNOptimizer(
        {'width': 100., 'height': 100., 'terrain': 'flat', 'vegetation': 'sparse'},
        [{'x': 50., 'y': 50., 'radius': 10., 'priority': 'high'}],
        {'num_nodes': 4, 'sampling': {'seed': 7}},
    )
    candidate = np.array([-5., 30., 20., 40., 60., 50., 120., 70.])
    original = candidate.copy()
    np.random.seed(23)
    expected_random = np.random.random()
    np.random.seed(23)
    scores = [problem.enhanced_objective_function(candidate) for _ in range(3)]
    assert scores[0] == scores[1] == scores[2]
    assert np.random.random() == expected_random
    assert np.array_equal(candidate, original)
    assert scores[0] >= problem.objective_specification()['lower_bound'] == -58.


def test_trial_seed_reaches_optimizer_and_does_not_modify_master_config():
    cfg = config()
    cfg['experiment'].update({'max_iter': 2, 'max_fes': 24})
    first = run_single_trial('DE', 'sphere', {'dim': 2}, 3, cfg)
    second = run_single_trial('DE', 'sphere', {'dim': 2}, 3, cfg)
    assert first['fitness'] == second['fitness']
    assert first['run_result'].seed == 342
    assert first['run_result'].additional_metrics['objective_specification']['optimization_seed'] == 342
    assert cfg['experiment']['random_seed'] is None


def test_function_level_rank_statistics_and_all_tied_case():
    ordered = rank_statistics(np.tile(np.arange(9), (2, 1)))
    assert np.isclose(ordered['friedman_chi_square'], 16.)
    assert ordered['average_ranks'] == list(range(1, 10))
    assert rank_statistics(np.ones((2, 9)))['friedman_p'] == 1.


def test_confirmed_reference_is_unchanged_byte_for_byte():
    reference = Path(__file__).parents[1] / 'results/planB/planB_results.json'
    assert hashlib.sha256(reference.read_bytes()).hexdigest() == 'ef13c5f1b8fa43b6bc750c1572439258cf0911c4c89ee9a5a53ca2d846c3b894'


def test_landscape_probes_share_the_global_evaluation_counter():
    cfg = config()
    cfg['llm'].update({'enabled': False, 'diversity_threshold': 1.,
                       'min_diagnosis_interval': 1})
    cfg['enable_landscape_analysis'] = True
    cfg['experiment']['max_fes'] = 1000
    calls = []
    def objective(x):
        calls.append(x.copy())
        return float(np.sum(x*x))
    opt = LLMRLCCCAOptimizer(objective, 2, (-1., 1.), cfg)
    opt.llm_enabled = True
    opt.optimize(verbose=False)
    assert opt.landscape_analyzer.landscape_history
    assert len(calls) == opt.fe_counter <= 1000
