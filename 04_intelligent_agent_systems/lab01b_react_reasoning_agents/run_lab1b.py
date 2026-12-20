"""
Experiment Runner & Benchmark Shootout for Lab 1 Part 2.

Evaluates 5 Agent Architectures:
1. RandomAgent
2. SimpleReflexAgent(random)
3. ModelBasedReflexAgent
4. GoalBasedAgent
5. UtilityBasedAgent

Experimental Setup:
- Grid Sizes: 5x5, 10x10, 15x15
- Wall Density: 15% (0.15)
- Dirt Probability: 30% (0.30)
- Trials: 30 per grid size per agent (well-controlled identical seeds)
- Metrics: Mean Steps-to-Clean, % Cleaned within Budget, Success Rate, Execution Time, LoC Proxy
- Generates: CSV logs, JSON summary, high-resolution comparison plots
"""

import time
import json
from pathlib import Path
from typing import Dict, List, Any
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from environment_v2 import EnvironmentV2
from agents_v2 import (
    RandomAgent,
    SimpleReflexAgent,
    ModelBasedReflexAgent,
    GoalBasedAgent,
    UtilityBasedAgent,
)

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
FIG_DIR = BASE_DIR / "figures"
DATA_DIR.mkdir(exist_ok=True)
FIG_DIR.mkdir(exist_ok=True)

# Lines of code (LoC) proxy for complexity discussion
AGENT_LOC_MAP = {
    "RandomAgent": 15,
    "SimpleReflexAgent(random)": 28,
    "ModelBasedReflexAgent": 68,
    "GoalBasedAgent": 98,
    "UtilityBasedAgent": 132,
    "ReActLLMAgent": 165
}


def run_single_trial(
    agent_cls,
    agent_kwargs: Dict[str, Any],
    n: int,
    seed: int,
    wall_prob: float = 0.15,
    dirt_prob: float = 0.30
) -> Dict[str, Any]:
    """Runs a single controlled trial of an agent on an N x N environment."""
    # Step budget scaled with grid size
    max_steps = max(100, int(3.5 * n * n))
    env = EnvironmentV2(
        n=n,
        dirt_prob=dirt_prob,
        wall_prob=wall_prob,
        max_steps=max_steps,
        seed=seed
    )

    agent = agent_cls(seed=seed, **agent_kwargs)
    agent.reset(seed=seed, max_steps=max_steps)

    start_t = time.perf_counter()
    percept = env.sense()
    done = False
    step = 0

    while not done and step < max_steps:
        step += 1
        action = agent.act(percept)
        percept, reward, done, info = env.step(action)

    elapsed_t = time.perf_counter() - start_t

    return {
        "grid_size": f"{n}x{n}",
        "n": n,
        "trial_id": seed,
        "agent_name": agent.name,
        "steps": step,
        "max_steps": max_steps,
        "percent_cleaned": env.percent_cleaned(),
        "is_fully_clean": env.is_fully_clean(),
        "total_reward": env.total_reward,
        "initial_dirty": env.initial_dirty_count,
        "passable_cells": env.total_passable_cells,
        "elapsed_time_sec": elapsed_t,
        "decisions_per_step": 1.0,
        "loc_proxy": AGENT_LOC_MAP.get(agent.name, 50)
    }


def run_full_benchmark(
    grid_sizes: List[int] = [5, 10, 15],
    num_trials: int = 30,
    wall_prob: float = 0.15,
    dirt_prob: float = 0.30
) -> pd.DataFrame:
    """Executes the full controlled benchmark across all grid sizes and agent architectures."""
    agents_config = [
        (RandomAgent, {}),
        (SimpleReflexAgent, {"movement_mode": "random"}),
        (ModelBasedReflexAgent, {}),
        (GoalBasedAgent, {}),
        (UtilityBasedAgent, {}),
    ]

    all_records = []
    total_configs = len(grid_sizes) * num_trials * len(agents_config)
    print(f"Starting Benchmark Shootout: {total_configs} total trial runs...")

    count = 0
    for n in grid_sizes:
        print(f"\n---> Evaluating Grid Size: {n}x{n} (15% walls, 30 trials per agent)")
        for trial_idx in range(num_trials):
            seed = 2026_000 + n * 100 + trial_idx

            for agent_cls, kwargs in agents_config:
                record = run_single_trial(
                    agent_cls=agent_cls,
                    agent_kwargs=kwargs,
                    n=n,
                    seed=seed,
                    wall_prob=wall_prob,
                    dirt_prob=dirt_prob
                )
                all_records.append(record)
                count += 1

            if (trial_idx + 1) % 10 == 0:
                print(f"     Progress: Trial {trial_idx + 1}/{num_trials} complete.")

    df = pd.DataFrame(all_records)
    csv_path = DATA_DIR / "benchmark_results.csv"
    df.to_csv(csv_path, index=False)
    print(f"\n[OK] Benchmark raw dataset saved to: {csv_path}")
    return df


def generate_summary_table(df: pd.DataFrame) -> pd.DataFrame:
    """Computes aggregated metrics: mean steps, % cleaned, success rate, time, LoC."""
    grouped = df.groupby(["grid_size", "n", "agent_name"]).agg(
        mean_steps=("steps", "mean"),
        std_steps=("steps", "std"),
        median_steps=("steps", "median"),
        mean_percent_cleaned=("percent_cleaned", "mean"),
        success_rate=("is_fully_clean", lambda s: np.mean(s) * 100.0),
        mean_time_ms=("elapsed_time_sec", lambda t: np.mean(t) * 1000.0),
        loc_proxy=("loc_proxy", "first")
    ).reset_index()

    # Sort logically by n and agent hierarchy
    agent_order = [
        "RandomAgent",
        "SimpleReflexAgent(random)",
        "ModelBasedReflexAgent",
        "GoalBasedAgent",
        "UtilityBasedAgent"
    ]
    grouped["agent_rank"] = grouped["agent_name"].apply(lambda a: agent_order.index(a) if a in agent_order else 99)
    grouped = grouped.sort_values(by=["n", "agent_rank"]).drop(columns=["agent_rank"])

    # Save summary JSON
    summary_dict = grouped.to_dict(orient="records")
    json_path = DATA_DIR / "benchmark_summary.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(summary_dict, f, indent=2)
    print(f"[OK] Benchmark summary JSON saved to: {json_path}")

    return grouped


def plot_benchmark_charts(summary_df: pd.DataFrame, raw_df: pd.DataFrame):
    """Generates publication-quality charts for the benchmark results."""
    plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
    plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Helvetica", "Arial"]

    palette = {
        "RandomAgent": "#75758A",
        "SimpleReflexAgent(random)": "#FF7759",
        "ModelBasedReflexAgent": "#E3A008",
        "GoalBasedAgent": "#1863DC",
        "UtilityBasedAgent": "#0E9F6E"
    }

    grid_sizes = ["5x5", "10x10", "15x15"]
    agent_names = [
        "RandomAgent",
        "SimpleReflexAgent(random)",
        "ModelBasedReflexAgent",
        "GoalBasedAgent",
        "UtilityBasedAgent"
    ]

    # Figure 1: Mean Steps-to-Clean & % Cleaned (Side-by-Side Bar Charts)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5), dpi=300)

    x = np.arange(len(grid_sizes))
    width = 0.16

    for idx, agent in enumerate(agent_names):
        sub = summary_df[summary_df["agent_name"] == agent]
        steps_vals = [sub[sub["grid_size"] == g]["mean_steps"].values[0] for g in grid_sizes]
        clean_vals = [sub[sub["grid_size"] == g]["mean_percent_cleaned"].values[0] for g in grid_sizes]

        ax1.bar(x + idx * width - 0.32, steps_vals, width, label=agent, color=palette.get(agent, "#333"), alpha=0.9, edgecolor="black", linewidth=0.5)
        ax2.bar(x + idx * width - 0.32, clean_vals, width, label=agent, color=palette.get(agent, "#333"), alpha=0.9, edgecolor="black", linewidth=0.5)

    ax1.set_title("Mean Steps to Clean / Budget Cap (Lower is Better)", fontsize=12, fontweight="bold", pad=10)
    ax1.set_xlabel("Grid Size (15% Wall Density)", fontsize=10, fontweight="bold")
    ax1.set_ylabel("Mean Steps", fontsize=10, fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels(grid_sizes, fontsize=10)
    ax1.legend(loc="upper left", frameon=True, fontsize=8)

    ax2.set_title("Mean % Cleaned within Budget (Higher is Better)", fontsize=12, fontweight="bold", pad=10)
    ax2.set_xlabel("Grid Size (15% Wall Density)", fontsize=10, fontweight="bold")
    ax2.set_ylabel("% Cleaned", fontsize=10, fontweight="bold")
    ax2.set_ylim(0, 105)
    ax2.set_xticks(x)
    ax2.set_xticklabels(grid_sizes, fontsize=10)
    ax2.axhline(100, color="gray", linestyle="--", alpha=0.5)

    plt.tight_layout()
    fig1_path = FIG_DIR / "benchmark_steps_by_grid.png"
    plt.savefig(fig1_path)
    plt.close()
    print(f"[OK] Figure 1 saved to: {fig1_path}")

    # Figure 2: Complexity vs Performance Trade-off (Shootout Scatter)
    fig, ax = plt.subplots(figsize=(8.5, 6), dpi=300)

    sub_15 = summary_df[summary_df["grid_size"] == "15x15"]
    for _, row in sub_15.iterrows():
        agent = row["agent_name"]
        loc = row["loc_proxy"]
        cleaned = row["mean_percent_cleaned"]
        steps = row["mean_steps"]
        color = palette.get(agent, "#333")

        scatter = ax.scatter(loc, cleaned, s=steps * 0.4 + 100, color=color, alpha=0.85, edgecolors="black", linewidth=1.2)
        ax.annotate(
            f"{agent}\n({cleaned:.1f}%, {steps:.0f} steps)",
            (loc, cleaned),
            textcoords="offset points",
            xytext=(10, -5 if loc > 80 else 10),
            fontsize=9,
            fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.3", fc="white", ec=color, alpha=0.8)
        )

    ax.set_title("Architecture Shootout: Complexity (LoC) vs % Cleaned (15x15 Grid)\nBubble size ~ Steps to Clean", fontsize=11, fontweight="bold", pad=12)
    ax.set_xlabel("Approximate Code Complexity (Lines of Code)", fontsize=10, fontweight="bold")
    ax.set_ylabel("Mean % Cleaned within Budget", fontsize=10, fontweight="bold")
    ax.set_ylim(20, 105)
    ax.set_xlim(0, 160)
    ax.grid(True, linestyle="--", alpha=0.6)

    plt.tight_layout()
    fig2_path = FIG_DIR / "benchmark_complexity_shootout.png"
    plt.savefig(fig2_path)
    plt.close()
    print(f"[OK] Figure 2 saved to: {fig2_path}")


def print_ascii_table(summary_df: pd.DataFrame):
    """Prints a formatted comparative table in terminal output."""
    print("\n" + "=" * 105)
    print("                LAB 1 PART 2: AGENT ARCHITECTURE SHOOTOUT BENCHMARK TABLE")
    print("=" * 105)
    header = f"{'Grid':<8} | {'Agent Architecture':<26} | {'Mean Steps':<11} | {'% Cleaned':<10} | {'Success':<8} | {'Time (ms)':<10} | {'LoC':<5}"
    print(header)
    print("-" * 105)
    for _, row in summary_df.iterrows():
        print(
            f"{row['grid_size']:<8} | "
            f"{row['agent_name']:<26} | "
            f"{row['mean_steps']:>7.1f}±{row['std_steps']:<4.1f} | "
            f"{row['mean_percent_cleaned']:>8.1f}% | "
            f"{row['success_rate']:>6.1f}% | "
            f"{row['mean_time_ms']:>8.2f}ms | "
            f"{row['loc_proxy']:>5d}"
        )
    print("=" * 105 + "\n")


if __name__ == "__main__":
    df_raw = run_full_benchmark(grid_sizes=[5, 10, 15], num_trials=30, wall_prob=0.15, dirt_prob=0.30)
    df_summary = generate_summary_table(df_raw)
    plot_benchmark_charts(df_summary, df_raw)
    print_ascii_table(df_summary)
