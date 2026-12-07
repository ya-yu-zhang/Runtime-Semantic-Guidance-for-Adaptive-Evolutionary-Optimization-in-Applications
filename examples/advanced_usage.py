"""
Advanced Usage Example: Demonstrates integrated use of all innovative features
Showcases the powerful capabilities of knowledge graph memory system and contrastive learning distillation
"""

import sys
from pathlib import Path

# Add project root to Python path BEFORE importing project modules
sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
from utils.path_helper import init_project_path
init_project_path()

from core.integration import LLMRLCCCAOptimizer
from core.knowledge_graph_memory import EvolutionaryKnowledgeGraph
from core.contrastive_distillation import ContrastiveStrategyDistillation
from utils.benchmark_functions import sphere, rastrigin, ackley
from core.config_loader import load_config


def run_optimization_with_knowledge_graph(func, func_name, dim=30):
    """
    Run optimization and build knowledge graph
    
    Args:
        func: Objective function
        func_name: Function name
        dim: Dimension
    """
    print(f"\n{'='*60}")
    print(f"Optimization problem: {func_name}, Dimension: {dim}")
    print(f"{'='*60}\n")
    
    # 1. Load configuration
    config = load_config()
    
    # 2. Initialize optimizer
    optimizer = LLMRLCCCAOptimizer(
        objective_func=func,
        dim=dim,
        bounds=(-5.12, 5.12),
        config=config
    )
    
    # 3. Initialize knowledge graph
    knowledge_graph = EvolutionaryKnowledgeGraph(
        llm_orchestrator=optimizer.llm
    )
    
    # 4. Initialize contrastive learning distiller
    distiller = ContrastiveStrategyDistillation(
        llm_orchestrator=optimizer.llm
    )
    
    print("🚀 Starting optimization...\n")
    
    # 5. Run optimization
    best_solution, best_fitness, history = optimizer.optimize(verbose=True)
    
    print(f"\n✅ Optimization complete!")
    print(f"   Best fitness: {best_fitness:.6e}")
    print(f"   Best solution: {best_solution[:5]}... (first 5 dimensions)")
    
    # 6. Build knowledge graph
    print("\n📊 Building knowledge graph...")
    
    # Extract trajectory segments from history
    for i in range(0, len(history.get('fitness_history', [])), 10):
        if i+10 < len(history.get('fitness_history', [])):
            trajectory = {
                'state': {
                    'phase': 'exploration' if i < len(history['fitness_history']) * 0.5 else 'exploitation',
                    'diversity': history.get('diversity_history', [0.5])[min(i, len(history.get('diversity_history', []))-1)],
                    'urgency': 'normal',
                    'stagnation': 0
                },
                'action': history.get('strategy_history', [{}])[min(i//10, len(history.get('strategy_history', []))-1)],
                'outcome': {
                    'fitness_improvement': abs(history['fitness_history'][i] - history['fitness_history'][min(i+10, len(history['fitness_history'])-1)])
                },
                'context': {'iteration': i}
            }
            knowledge_graph.add_optimization_trajectory(trajectory)
    
    # Extract causal chains
    print("   Extracting causal relationship chains...")
    causal_chains = knowledge_graph.extract_causal_chain_with_llm(
        history.get('steps', [])[:20]
    )
    print(f"   Identified {len(causal_chains)} causal chains")
    
    # Detect contradictions
    contradictions = knowledge_graph.detect_contradictions()
    if contradictions:
        print(f"   ⚠️ Detected {len(contradictions)} strategy contradictions")
    
    # Print knowledge graph statistics
    stats = knowledge_graph.get_statistics()
    print(f"\n   Knowledge graph statistics:")
    print(f"   - State nodes: {stats['total_states']}")
    print(f"   - Action nodes: {stats['total_actions']}")
    print(f"   - Success patterns: {stats['total_patterns']}")
    print(f"   - Causal edges: {stats['causal_edges']}")
    
    # 7. Contrastive learning distillation
    print("\n🧪 Contrastive learning distillation...")
    
    # Determine if successful
    is_successful = best_fitness < 1e-6
    
    # Add to distiller
    run_data = {
        'trajectory': history.get('fitness_history', []),
        'key_decisions': history.get('strategy_history', []),
        'final_result': {'fitness': best_fitness},
        'problem_features': {'dimension': dim, 'type': func_name}
    }
    
    distiller.add_run_case(run_data, is_successful=is_successful)
    
    # If enough cases, perform distillation
    if len(distiller.successful_runs) > 0 and len(distiller.failed_runs) > 0:
        print("   Distilling rules from successful/failed cases...")
        rules = distiller.distill_from_experience(num_pairs=min(3, len(distiller.successful_runs)))
        print(f"   Distilled {len(rules)} rules")
        
        # Print first 3 rules
        for i, rule in enumerate(rules[:3]):
            print(f"\n   Rule {i+1}:")
            print(f"   - Condition: {rule.get('condition', 'N/A')}")
            print(f"   - Action: {rule.get('action', 'N/A')}")
            print(f"   - Confidence: {rule.get('confidence', 0):.2f}")
    
    # Print distiller statistics
    distill_stats = distiller.get_statistics()
    print(f"\n   Distiller statistics:")
    print(f"   - Successful cases: {distill_stats['successful_runs']}")
    print(f"   - Failed cases: {distill_stats['failed_runs']}")
    print(f"   - Total rules: {distill_stats['total_rules']}")
    print(f"   - Validated rules: {distill_stats['validated_rules']}")
    
    # 8. Save knowledge
    print("\n💾 Saving knowledge...")
    knowledge_graph.save_knowledge_graph(f'results/kg_{func_name}.json')
    distiller.save_distillation(f'results/distill_{func_name}.json')
    print(f"   Knowledge graph saved to: results/kg_{func_name}.json")
    print(f"   Distilled rules saved to: results/distill_{func_name}.json")
    
    return knowledge_graph, distiller, best_fitness


def demonstrate_knowledge_reuse():
    """
    Demonstrate knowledge reuse: Utilize historical knowledge on new problems
    """
    print(f"\n{'='*60}")
    print(f"🔄 Demonstrating knowledge reuse")
    print(f"{'='*60}\n")
    
    # Assume we have previously saved knowledge
    try:
        # Load previous knowledge graph
        kg = EvolutionaryKnowledgeGraph()
        kg.load_knowledge_graph('results/kg_sphere.json')
        
        print("✅ Successfully loaded historical knowledge graph")
        stats = kg.get_statistics()
        print(f"   Contains {stats['total_patterns']} success patterns")
        
        # Reason on current state
        current_state = {
            'phase': 'exploration',
            'diversity': 0.25,
            'urgency': 'attention',
            'stagnation': 20
        }
        
        print(f"\n📊 Current state: {current_state}")
        print("\n🤔 Reasoning based on knowledge graph...")
        
        recommendation = kg.reason_on_graph(current_state)
        
        if recommendation:
            print(f"\n💡 Recommended strategy:")
            print(f"   {recommendation}")
        else:
            print("\n   No matching historical knowledge found")
        
        # Load distilled rules
        distiller = ContrastiveStrategyDistillation()
        distiller.load_distillation('results/distill_sphere.json')
        
        print(f"\n✅ Successfully loaded distilled rules")
        print(f"   Contains {len(distiller.distilled_rules)} rules")
        
        # Apply rules
        if distiller.distilled_rules:
            policy = distiller.compile_rules_to_policy(distiller.distilled_rules)
            action = distiller.apply_policy(current_state, policy)
            
            if action:
                print(f"\n💡 Distilled strategy recommendation:")
                print(f"   Action: {action.get('action', 'N/A')}")
                print(f"   Reason: {action.get('reason', 'N/A')}")
                print(f"   Confidence: {action.get('confidence', 0):.2f}")
        
    except FileNotFoundError:
        print("⚠️ Historical knowledge files not found, please run optimization task first")


def main():
    """Main function: Run complete example"""
    
    print("\n" + "="*60)
    print("🌟 SLIM-SACCCA Advanced Features Demo")
    print("   - Knowledge Graph Memory System")
    print("   - Contrastive Learning Strategy Distillation")
    print("="*60)
    
    # Create results directory
    import os
    os.makedirs('results', exist_ok=True)
    
    # Example 1: Optimize on Sphere function and build knowledge
    print("\n[Example 1] Building knowledge on Sphere function")
    kg1, distiller1, fitness1 = run_optimization_with_knowledge_graph(
        sphere, 'sphere', dim=10  # Use smaller dimension to speed up demo
    )
    
    # Example 2: Optimize on Rastrigin function
    print("\n[Example 2] Building knowledge on Rastrigin function")
    kg2, distiller2, fitness2 = run_optimization_with_knowledge_graph(
        rastrigin, 'rastrigin', dim=10
    )
    
    # Example 3: Demonstrate knowledge reuse
    print("\n[Example 3] Knowledge reuse demonstration")
    demonstrate_knowledge_reuse()
    
    # Summary
    print("\n" + "="*60)
    print("🎉 Demo complete!")
    print(f"   Sphere best fitness: {fitness1:.6e}")
    print(f"   Rastrigin best fitness: {fitness2:.6e}")
    print("\n💡 Key achievements:")
    print("   ✅ Built knowledge graph with causal relationships")
    print("   ✅ Distilled meta-strategy rules from successful/failed cases")
    print("   ✅ Demonstrated knowledge reuse capability on new problems")
    print("\n📚 Knowledge files saved to results/ directory")
    print("   - Can load and use this knowledge in subsequent optimizations")
    print("   - Enables cross-problem strategy transfer")
    print("="*60 + "\n")


if __name__ == "__main__":
    # Run demo
    main()
    
    # Tips
    print("\n💡 Tips:")
    print("   1. Modify LLM API configuration in config.yaml to enable LLM enhancement")
    print("   2. Run multiple times to accumulate more knowledge")
    print("   3. Test knowledge transfer capability on complex problems")
    print("\n   For detailed documentation, refer to: INNOVATION_IMPLEMENTATION_REPORT.md\n")
