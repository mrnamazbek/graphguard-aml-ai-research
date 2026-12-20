"""
Runner script for Lab 1 Part 1 experiments.
Runs 100 independent trials for each agent on 5x5 and 10x10 grids with p=0.3.
Generates results_plot.png and logs data for statistical and failure analysis.
"""

import os
import json
import csv
import random
from typing import Dict, List, Any
import numpy as np
import matplotlib.pyplot as plt

from environment import Environment
from agents import RandomAgent, SimpleReflexAgent


def run_trial(agent, n: int, p: float, step_cap: int = 500, trial_seed: int = None) -> Dict[str, Any]:
    """
    Executes a single simulation trial.
    
    Returns:
        Dict with metrics and trajectory log.
    """
    env = Environment(n=n, p=p, seed=trial_seed)
    agent.reset(seed=trial_seed + 10000 if trial_seed is not None else None)

    # Start agent in top-left cell (0, 0)
    agent_pos = (0, 0)
    steps = 0
    total_reward = 0.0
    trajectory = []

    initial_dirt = env.initial_dirty_count

    while steps < step_cap and not env.is_fully_clean():
        percept = env.sense(agent_pos)
        action = agent.act(percept)

        trajectory.append({
            'step': steps + 1,
            'pos': agent_pos,
            'status': percept['status'],
            'action': action
        })

        new_pos, reward = env.step(agent_pos, action)
        total_reward += reward
        agent_pos = new_pos
        steps += 1

    percent_cleaned = env.percent_cleaned()
    fully_cleaned = env.is_fully_clean()

    return {
        'steps': steps,
        'fully_cleaned': fully_cleaned,
        'percent_cleaned': percent_cleaned,
        'initial_dirt': initial_dirt,
        'remaining_dirt': env.current_dirty_count,
        'total_reward': total_reward,
        'trajectory': trajectory
    }


def run_benchmark(num_trials: int = 100, step_cap: int = 500) -> Dict[str, Any]:
    """Runs all 100-trial benchmarks across agents and grid sizes."""
    grid_sizes = [5, 10]
    dirt_prob = 0.3

    agents_to_test = [
        ('RandomAgent', lambda s: RandomAgent(seed=s)),
        ('SimpleReflex(Random)', lambda s: SimpleReflexAgent(movement_mode='random', seed=s)),
        ('SimpleReflex(Fixed)', lambda s: SimpleReflexAgent(movement_mode='fixed', seed=s)),
    ]

    all_results = {}
    csv_rows = []
    failure_cases = []

    print(f"Starting Benchmark: {num_trials} trials per configuration, step cap = {step_cap}, p = {dirt_prob}")

    for n in grid_sizes:
        all_results[n] = {}
        for agent_name, agent_factory in agents_to_test:
            trial_steps = []
            trial_pct_cleaned = []
            trial_rewards = []
            full_clean_count = 0

            for trial_idx in range(num_trials):
                seed = trial_idx * 17 + n * 101
                agent_inst = agent_factory(seed)
                res = run_trial(agent_inst, n=n, p=dirt_prob, step_cap=step_cap, trial_seed=seed)

                trial_steps.append(res['steps'])
                trial_pct_cleaned.append(res['percent_cleaned'])
                trial_rewards.append(res['total_reward'])
                if res['fully_cleaned']:
                    full_clean_count += 1

                csv_rows.append({
                    'grid_size': n,
                    'agent': agent_name,
                    'trial': trial_idx + 1,
                    'steps': res['steps'],
                    'fully_cleaned': res['fully_cleaned'],
                    'percent_cleaned': round(res['percent_cleaned'], 2),
                    'total_reward': round(res['total_reward'], 2),
                    'initial_dirt': res['initial_dirt'],
                    'remaining_dirt': res['remaining_dirt']
                })

                # Capture representative failure scenario for Simple Reflex Agent
                if agent_name.startswith('SimpleReflex') and not res['fully_cleaned'] and len(failure_cases) < 5:
                    failure_cases.append({
                        'grid_size': n,
                        'agent': agent_name,
                        'trial': trial_idx + 1,
                        'initial_dirt': res['initial_dirt'],
                        'remaining_dirt': res['remaining_dirt'],
                        'percent_cleaned': res['percent_cleaned'],
                        'sample_trajectory': res['trajectory'][:30]  # First 30 steps showing loop
                    })

            all_results[n][agent_name] = {
                'avg_steps': float(np.mean(trial_steps)),
                'median_steps': float(np.median(trial_steps)),
                'std_steps': float(np.std(trial_steps)),
                'avg_pct_cleaned': float(np.mean(trial_pct_cleaned)),
                'std_pct_cleaned': float(np.std(trial_pct_cleaned)),
                'success_rate': (full_clean_count / num_trials) * 100.0,
                'raw_steps': trial_steps,
                'raw_pct_cleaned': trial_pct_cleaned
            }

            print(f"[{n}x{n}] {agent_name:24} -> Avg Steps: {np.mean(trial_steps):6.1f} | "
                  f"Success Rate: {all_results[n][agent_name]['success_rate']:5.1f}% | "
                  f"Avg Cleaned: {np.mean(trial_pct_cleaned):5.1f}%")

    return all_results, csv_rows, failure_cases


def plot_results(results: Dict[int, Any], output_path: str = "results_plot.png"):
    """
    Renders professional comparative plots in Mintlify style:
    - Steps to fully clean (Boxplot / Bar comparison)
    - Dirt cleaned percentage
    - Scaling comparison across grid sizes
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 6), dpi=300)
    plt.subplots_adjust(wspace=0.25)

    colors = {
        'RandomAgent': '#94A3B8',           # Slate
        'SimpleReflex(Random)': '#0284C7',  # Cyan / Blue
        'SimpleReflex(Fixed)': '#EF4444'    # Red warning
    }

    labels = ['RandomAgent', 'SimpleReflex(Random)', 'SimpleReflex(Fixed)']
    x = np.arange(len(labels))
    width = 0.35

    # Subplot 1: Steps to Clean (5x5 vs 10x10)
    ax1 = axes[0]
    means_5 = [results[5][l]['avg_steps'] for l in labels]
    stds_5 = [results[5][l]['std_steps'] for l in labels]
    means_10 = [results[10][l]['avg_steps'] for l in labels]
    stds_10 = [results[10][l]['std_steps'] for l in labels]

    rects1 = ax1.bar(x - width/2, means_5, width, label='5x5 Grid', color='#38BDF8', edgecolor='#0284C7', alpha=0.9)
    rects2 = ax1.bar(x + width/2, means_10, width, label='10x10 Grid (Capped at 500)', color='#0284C7', edgecolor='#0369A1', alpha=0.9)

    ax1.set_ylabel('Average Steps (Lower is Better)', fontsize=11, fontweight='bold', color='#1E293B')
    ax1.set_title('Efficiency: Average Steps to Completion', fontsize=13, fontweight='bold', color='#0F172A', pad=12)
    ax1.set_xticks(x)
    ax1.set_xticklabels(['Random\nAgent', 'SimpleReflex\n(Random Move)', 'SimpleReflex\n(Fixed Move)'], fontsize=10)
    ax1.legend(frameon=True, facecolor='#F8FAFC', edgecolor='#E2E8F0')
    ax1.grid(axis='y', linestyle='--', alpha=0.4, color='#CBD5E1')
    ax1.set_ylim(0, 550)

    # Annotate values on bars
    for rect in rects1:
        h = rect.get_height()
        ax1.annotate(f'{h:.0f}', xy=(rect.get_x() + rect.get_width() / 2, h),
                     xytext=(0, 3), textcoords="offset points", ha='center', va='bottom', fontsize=9, fontweight='semibold')
    for rect in rects2:
        h = rect.get_height()
        ax1.annotate(f'{h:.0f}', xy=(rect.get_x() + rect.get_width() / 2, h),
                     xytext=(0, 3), textcoords="offset points", ha='center', va='bottom', fontsize=9, fontweight='semibold')

    # Subplot 2: % Dirt Cleaned within 500-step Cap
    ax2 = axes[1]
    pct_5 = [results[5][l]['avg_pct_cleaned'] for l in labels]
    pct_10 = [results[10][l]['avg_pct_cleaned'] for l in labels]

    rects3 = ax2.bar(x - width/2, pct_5, width, label='5x5 Grid', color='#34D399', edgecolor='#059669', alpha=0.9)
    rects4 = ax2.bar(x + width/2, pct_10, width, label='10x10 Grid', color='#059669', edgecolor='#047857', alpha=0.9)

    ax2.set_ylabel('% Dirt Cleaned (Higher is Better)', fontsize=11, fontweight='bold', color='#1E293B')
    ax2.set_title('Effectiveness: % Initial Dirt Cleaned within 500 Steps', fontsize=13, fontweight='bold', color='#0F172A', pad=12)
    ax2.set_xticks(x)
    ax2.set_xticklabels(['Random\nAgent', 'SimpleReflex\n(Random Move)', 'SimpleReflex\n(Fixed Move)'], fontsize=10)
    ax2.legend(frameon=True, facecolor='#F8FAFC', edgecolor='#E2E8F0')
    ax2.grid(axis='y', linestyle='--', alpha=0.4, color='#CBD5E1')
    ax2.set_ylim(0, 115)

    for rect in rects3:
        h = rect.get_height()
        ax2.annotate(f'{h:.1f}%', xy=(rect.get_x() + rect.get_width() / 2, h),
                     xytext=(0, 3), textcoords="offset points", ha='center', va='bottom', fontsize=9, fontweight='semibold')
    for rect in rects4:
        h = rect.get_height()
        ax2.annotate(f'{h:.1f}%', xy=(rect.get_x() + rect.get_width() / 2, h),
                     xytext=(0, 3), textcoords="offset points", ha='center', va='bottom', fontsize=9, fontweight='semibold')

    plt.tight_layout()
    os.makedirs(os.path.dirname(output_path) or '.', exist_ok=True)
    plt.savefig(output_path, dpi=300)
    plt.close()
    print(f"Results plot successfully saved to {output_path}")


def main():
    os.makedirs('data', exist_ok=True)
    os.makedirs('figures', exist_ok=True)

    results, csv_rows, failure_cases = run_benchmark(num_trials=100, step_cap=500)

    # Save CSV
    csv_file = 'data/experiment_results.csv'
    with open(csv_file, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=csv_rows[0].keys())
        writer.writeheader()
        writer.writerows(csv_rows)
    print(f"Raw trial logs saved to {csv_file}")

    # Save Failure Case Log
    fail_file = 'data/failure_cases.json'
    with open(fail_file, 'w') as f:
        json.dump(failure_cases, f, indent=2)
    print(f"Failure case logs saved to {fail_file}")

    # Generate Plots
    plot_results(results, output_path='results_plot.png')
    plot_results(results, output_path='figures/results_plot.png')

    # Save summary stats JSON for report generation
    summary_file = 'data/summary_metrics.json'
    serializable_summary = {
        str(n): {
            agent: {
                'avg_steps': metrics['avg_steps'],
                'median_steps': metrics['median_steps'],
                'std_steps': metrics['std_steps'],
                'avg_pct_cleaned': metrics['avg_pct_cleaned'],
                'std_pct_cleaned': metrics['std_pct_cleaned'],
                'success_rate': metrics['success_rate']
            } for agent, metrics in agents.items()
        } for n, agents in results.items()
    }
    with open(summary_file, 'w') as f:
        json.dump(serializable_summary, f, indent=2)
    print(f"Summary metrics saved to {summary_file}")


if __name__ == '__main__':
    main()
