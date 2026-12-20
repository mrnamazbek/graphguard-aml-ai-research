"""
Lab 2: Scaling Up: Your Agent Joins a Swarm.
Course: DSSC5112 — Artificial Intelligence (Fall 2026)
Author: Namazbek Bekzhanov (25MD0317)

Implements:
1. Track A: Particle Swarm Optimization (PSO) with inertia, cognitive, and social components
   to minimize Sphere and Rastrigin functions in 2, 5, and 10 dimensions.
2. Baseline Comparison: Uniform Random Search under identical function evaluation budgets.
3. Parameter Sensitivity Experiments:
   - Inertia weight w in [0.2, 0.4, 0.7, 0.9, 1.2]
   - Swarm size S in [10, 20, 50, 100] with fixed evaluation budget
4. Track B (Integrated Extension): Boids 2D Flocking Simulation with Separation, Alignment,
   and Cohesion rules + parameter sensitivity on neighbor radius.
"""

from typing import Tuple, Dict, List, Any, Optional, Callable
import time
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
FIG_DIR = BASE_DIR / "figures"
DATA_DIR.mkdir(exist_ok=True)
FIG_DIR.mkdir(exist_ok=True)


# ============================================================================
# 1. Benchmark Objective Functions
# ============================================================================

def sphere_func(x: np.ndarray) -> float:
    """
    Sphere Benchmark Function (Unimodal, continuous, convex).
    f(x) = sum(x_i^2)
    Global minimum: f(0, ..., 0) = 0.0
    Domain: [-5.12, 5.12]^D
    """
    return float(np.sum(x ** 2))


def rastrigin_func(x: np.ndarray) -> float:
    """
    Rastrigin Benchmark Function (Highly multimodal with regular local minima).
    f(x) = 10 * D + sum(x_i^2 - 10 * cos(2 * pi * x_i))
    Global minimum: f(0, ..., 0) = 0.0
    Domain: [-5.12, 5.12]^D
    """
    d = len(x)
    return float(10.0 * d + np.sum(x ** 2 - 10.0 * np.cos(2.0 * np.pi * x)))


BENCHMARK_FUNCS: Dict[str, Tuple[Callable, Tuple[float, float]]] = {
    "Sphere": (sphere_func, (-5.12, 5.12)),
    "Rastrigin": (rastrigin_func, (-5.12, 5.12)),
}


# ============================================================================
# 2. Track A: Particle Swarm Optimization (PSO)
# ============================================================================

class ParticleSwarmOptimizer:
    """
    Vectorized Particle Swarm Optimization (Kennedy & Eberhart 1995, Shi & Eberhart 1998).
    
    Velocity Update Rule:
        v_i(t+1) = w * v_i(t) + c1 * r1 * (p_i - x_i(t)) + c2 * r2 * (g - x_i(t))
    Position Update Rule:
        x_i(t+1) = x_i(t) + v_i(t+1)
        
    Parameters:
        objective_func: Callable objective function f(x) -> float to minimize.
        dim: Dimensionality of search space (e.g. 2, 5, 10).
        bounds: Tuple (lower_bound, upper_bound).
        swarm_size: Number of particles in the swarm.
        w: Inertia weight.
        c1: Cognitive acceleration coefficient.
        c2: Social acceleration coefficient.
        max_iter: Maximum iterations.
        seed: Random seed for reproducibility.
    """

    def __init__(
        self,
        objective_func: Callable[[np.ndarray], float],
        dim: int = 2,
        bounds: Tuple[float, float] = (-5.12, 5.12),
        swarm_size: int = 30,
        w: float = 0.7298,
        c1: float = 1.496,
        c2: float = 1.496,
        max_iter: int = 100,
        seed: Optional[int] = None
    ):
        self.func = objective_func
        self.dim = dim
        self.lower, self.upper = bounds
        self.swarm_size = swarm_size
        self.w = w
        self.c1 = c1
        self.c2 = c2
        self.max_iter = max_iter
        self.rng = np.random.RandomState(seed)

        # Maximum velocity clamped to 20% of dynamic range
        self.v_max = 0.2 * (self.upper - self.lower)

        # State arrays
        self.positions = self.rng.uniform(self.lower, self.upper, (self.swarm_size, self.dim))
        self.velocities = self.rng.uniform(-self.v_max, self.v_max, (self.swarm_size, self.dim))

        # Personal bests
        self.pbest_pos = np.copy(self.positions)
        self.pbest_val = np.array([self.func(x) for x in self.positions])

        # Global best
        best_idx = int(np.argmin(self.pbest_val))
        self.gbest_pos = np.copy(self.pbest_pos[best_idx])
        self.gbest_val = float(self.pbest_val[best_idx])

        # Tracking metrics
        self.history_gbest_val = [self.gbest_val]
        self.evaluations_count = self.swarm_size

    def step(self) -> None:
        """Executes one synchronized iteration of velocity and position updates."""
        r1 = self.rng.uniform(0.0, 1.0, (self.swarm_size, self.dim))
        r2 = self.rng.uniform(0.0, 1.0, (self.swarm_size, self.dim))

        # Velocity update
        cognitive = self.c1 * r1 * (self.pbest_pos - self.positions)
        social = self.c2 * r2 * (self.gbest_pos - self.positions)
        self.velocities = self.w * self.velocities + cognitive + social

        # Velocity clamping
        self.velocities = np.clip(self.velocities, -self.v_max, self.v_max)

        # Position update
        self.positions += self.velocities

        # Boundary handling: clamp to domain
        self.positions = np.clip(self.positions, self.lower, self.upper)

        # Evaluate fitness
        for i in range(self.swarm_size):
            fitness = self.func(self.positions[i])
            self.evaluations_count += 1
            if fitness < self.pbest_val[i]:
                self.pbest_val[i] = fitness
                self.pbest_pos[i] = np.copy(self.positions[i])
                if fitness < self.gbest_val:
                    self.gbest_val = fitness
                    self.gbest_pos = np.copy(self.positions[i])

        self.history_gbest_val.append(self.gbest_val)

    def optimize(self) -> Tuple[np.ndarray, float, List[float]]:
        """Runs the optimization loop for max_iter steps."""
        for _ in range(self.max_iter):
            self.step()
        return self.gbest_pos, self.gbest_val, self.history_gbest_val


# ============================================================================
# 3. Baseline: Uniform Random Search
# ============================================================================

class RandomSearchBaseline:
    """
    Uniform Random Search baseline with identical function evaluation budget.
    At each step, samples S candidate solutions uniformly from the domain
    and tracks best-found fitness.
    """

    def __init__(
        self,
        objective_func: Callable[[np.ndarray], float],
        dim: int = 2,
        bounds: Tuple[float, float] = (-5.12, 5.12),
        eval_budget: int = 3000,
        batch_size: int = 30,
        seed: Optional[int] = None
    ):
        self.func = objective_func
        self.dim = dim
        self.lower, self.upper = bounds
        self.eval_budget = eval_budget
        self.batch_size = batch_size
        self.rng = np.random.RandomState(seed)

        self.best_pos = None
        self.best_val = float('inf')
        self.history_best_val = []

    def optimize(self) -> Tuple[np.ndarray, float, List[float]]:
        evals_done = 0
        while evals_done < self.eval_budget:
            current_batch = min(self.batch_size, self.eval_budget - evals_done)
            candidates = self.rng.uniform(self.lower, self.upper, (current_batch, self.dim))
            for cand in candidates:
                val = self.func(cand)
                if val < self.best_val:
                    self.best_val = val
                    self.best_pos = np.copy(cand)
            evals_done += current_batch
            self.history_best_val.append(self.best_val)

        return self.best_pos, self.best_val, self.history_best_val


# ============================================================================
# 4. Track B Extension: Boids 2D Flocking Simulation
# ============================================================================

class BoidsSimulation:
    """
    Reynolds Boids Flocking Model (Reynolds, 1987).
    Simulates N self-propelled agents in 2D space following three local rules:
    1. Separation: Avoid crowding local flockmates (repulsion).
    2. Alignment: Steer towards the average heading of local flockmates.
    3. Cohesion: Steer toward the average center of mass of local flockmates.
    """

    def __init__(
        self,
        num_boids: int = 50,
        box_size: float = 100.0,
        neighbor_radius: float = 15.0,
        crowd_radius: float = 5.0,
        w_sep: float = 1.5,
        w_ali: float = 1.0,
        w_coh: float = 1.0,
        max_speed: float = 2.0,
        seed: Optional[int] = None
    ):
        self.n = num_boids
        self.box_size = box_size
        self.neighbor_radius = neighbor_radius
        self.crowd_radius = crowd_radius
        self.w_sep = w_sep
        self.w_ali = w_ali
        self.w_coh = w_coh
        self.max_speed = max_speed
        self.rng = np.random.RandomState(seed)

        self.positions = self.rng.uniform(0, box_size, (self.n, 2))
        angles = self.rng.uniform(0, 2 * np.pi, self.n)
        self.velocities = np.column_stack([np.cos(angles), np.sin(angles)]) * max_speed

    def step(self) -> None:
        """Updates boids positions using Reynolds 3 rules with toroidal boundaries."""
        new_velocities = np.copy(self.velocities)

        for i in range(self.n):
            # Toroidal distance vector from i to all others
            diff = self.positions - self.positions[i]
            # Wrap around boundaries
            diff = diff - self.box_size * np.round(diff / self.box_size)
            dist = np.linalg.norm(diff, axis=1)

            # Mask neighbors (exclude self)
            neighbors_mask = (dist > 0) & (dist < self.neighbor_radius)
            crowded_mask = (dist > 0) & (dist < self.crowd_radius)

            steer_sep = np.zeros(2)
            steer_ali = np.zeros(2)
            steer_coh = np.zeros(2)

            # 1. Separation
            if np.any(crowded_mask):
                repel_vectors = -diff[crowded_mask] / (dist[crowded_mask, None] ** 2 + 1e-4)
                steer_sep = np.mean(repel_vectors, axis=0)

            # 2. Alignment
            if np.any(neighbors_mask):
                avg_vel = np.mean(self.velocities[neighbors_mask], axis=0)
                steer_ali = avg_vel - self.velocities[i]

            # 3. Cohesion
            if np.any(neighbors_mask):
                center_of_mass = np.mean(self.positions[neighbors_mask], axis=0)
                steer_coh = center_of_mass - self.positions[i]

            # Net acceleration
            accel = self.w_sep * steer_sep + self.w_ali * steer_ali + self.w_coh * steer_coh
            new_v = self.velocities[i] + accel * 0.2

            # Clamp speed
            speed = np.linalg.norm(new_v)
            if speed > self.max_speed:
                new_v = (new_v / speed) * self.max_speed
            elif speed < 0.1:
                new_v = (new_v / (speed + 1e-6)) * 0.5

            new_velocities[i] = new_v

        self.velocities = new_velocities
        self.positions = (self.positions + self.velocities) % self.box_size

    def measure_polarization(self) -> float:
        """Measures flock alignment order parameter in [0, 1]."""
        speeds = np.linalg.norm(self.velocities, axis=1, keepdims=True) + 1e-6
        normalized_vels = self.velocities / speeds
        mean_vel = np.mean(normalized_vels, axis=0)
        return float(np.linalg.norm(mean_vel))


# ============================================================================
# 5. Benchmark Experiments & Sensitivity Analysis
# ============================================================================

def run_benchmark_pso_vs_random(
    dims: List[int] = [2, 5, 10],
    num_trials: int = 30,
    max_iter: int = 100,
    swarm_size: int = 30
) -> pd.DataFrame:
    """
    Executes controlled Monte Carlo trials comparing PSO against Random Search
    with the EXACT same function evaluation budget: Budget = swarm_size * (max_iter + 1).
    """
    eval_budget = swarm_size * (max_iter + 1)
    records = []

    print(f"\n[1/3] Benchmarking PSO vs. Random Search ({num_trials} trials, Budget={eval_budget})...")

    for func_name, (func, bounds) in BENCHMARK_FUNCS.items():
        for d in dims:
            print(f"  -> Testing {func_name} in {d}D...")
            for trial in range(num_trials):
                seed = 2026_000 + d * 100 + trial

                # 1. Run PSO
                pso = ParticleSwarmOptimizer(
                    objective_func=func,
                    dim=d,
                    bounds=bounds,
                    swarm_size=swarm_size,
                    w=0.7298,
                    c1=1.496,
                    c2=1.496,
                    max_iter=max_iter,
                    seed=seed
                )
                t0 = time.perf_counter()
                _, pso_best_val, pso_hist = pso.optimize()
                pso_time = time.perf_counter() - t0

                records.append({
                    "experiment": "pso_vs_random",
                    "function": func_name,
                    "dim": d,
                    "trial": trial,
                    "method": "PSO",
                    "best_fitness": pso_best_val,
                    "evals": pso.evaluations_count,
                    "time_sec": pso_time,
                    "history": pso_hist
                })

                # 2. Run Random Search baseline (matched budget)
                rs = RandomSearchBaseline(
                    objective_func=func,
                    dim=d,
                    bounds=bounds,
                    eval_budget=eval_budget,
                    batch_size=swarm_size,
                    seed=seed
                )
                t0 = time.perf_counter()
                _, rs_best_val, rs_hist = rs.optimize()
                rs_time = time.perf_counter() - t0

                records.append({
                    "experiment": "pso_vs_random",
                    "function": func_name,
                    "dim": d,
                    "trial": trial,
                    "method": "RandomSearch",
                    "best_fitness": rs_best_val,
                    "evals": eval_budget,
                    "time_sec": rs_time,
                    "history": rs_hist
                })

    df = pd.DataFrame(records)
    return df


def run_inertia_sensitivity_experiment(
    func_name: str = "Rastrigin",
    dim: int = 5,
    w_values: List[float] = [0.2, 0.4, 0.7, 0.9, 1.2],
    num_trials: int = 25,
    max_iter: int = 100,
    swarm_size: int = 30
) -> pd.DataFrame:
    """Systematically evaluates the impact of Inertia Weight w on convergence and stability."""
    func, bounds = BENCHMARK_FUNCS[func_name]
    records = []

    print(f"\n[2/3] Parameter Sensitivity: Varying Inertia Weight w in {w_values} ({func_name} {dim}D)...")

    for w in w_values:
        for trial in range(num_trials):
            seed = 5000 + int(w * 100) + trial
            pso = ParticleSwarmOptimizer(
                objective_func=func,
                dim=dim,
                bounds=bounds,
                swarm_size=swarm_size,
                w=w,
                c1=1.496,
                c2=1.496,
                max_iter=max_iter,
                seed=seed
            )
            _, best_val, hist = pso.optimize()
            records.append({
                "w": w,
                "trial": trial,
                "best_fitness": best_val,
                "history": hist
            })

    return pd.DataFrame(records)


def run_swarmsize_sensitivity_experiment(
    func_name: str = "Rastrigin",
    dim: int = 5,
    sizes: List[int] = [10, 20, 50, 100],
    total_eval_budget: int = 3000,
    num_trials: int = 25
) -> pd.DataFrame:
    """Evaluates Swarm Size S under a CONSTANT total evaluation budget."""
    func, bounds = BENCHMARK_FUNCS[func_name]
    records = []

    print(f"\n[3/3] Parameter Sensitivity: Swarm Size S in {sizes} under fixed Budget={total_eval_budget}...")

    for s in sizes:
        max_iter = max(10, total_eval_budget // s - 1)
        for trial in range(num_trials):
            seed = 7000 + s * 10 + trial
            pso = ParticleSwarmOptimizer(
                objective_func=func,
                dim=dim,
                bounds=bounds,
                swarm_size=s,
                w=0.7298,
                c1=1.496,
                c2=1.496,
                max_iter=max_iter,
                seed=seed
            )
            _, best_val, hist = pso.optimize()
            records.append({
                "swarm_size": s,
                "max_iter": max_iter,
                "trial": trial,
                "best_fitness": best_val,
                "history": hist
            })

    return pd.DataFrame(records)


# ============================================================================
# 6. High-Quality Plotting & Visualization
# ============================================================================

def generate_benchmark_plots(
    df_comp: pd.DataFrame,
    df_w: pd.DataFrame,
    df_s: pd.DataFrame
):
    """Renders 300 DPI publication charts for convergence and sensitivity analysis."""
    plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
    plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Helvetica", "Arial"]

    # -------------------------------------------------------------
    # Figure 1: Convergence Curves (PSO vs Random Search)
    # -------------------------------------------------------------
    fig, axes = plt.subplots(2, 3, figsize=(14, 8), dpi=300)
    funcs = ["Sphere", "Rastrigin"]
    dims = [2, 5, 10]

    for row_idx, f_name in enumerate(funcs):
        for col_idx, d in enumerate(dims):
            ax = axes[row_idx, col_idx]

            # PSO curves
            pso_sub = df_comp[(df_comp["function"] == f_name) & (df_comp["dim"] == d) & (df_comp["method"] == "PSO")]
            pso_histories = np.array(pso_sub["history"].tolist())
            pso_mean = np.mean(pso_histories, axis=0)
            pso_std = np.std(pso_histories, axis=0)

            # Random Search curves
            rs_sub = df_comp[(df_comp["function"] == f_name) & (df_comp["dim"] == d) & (df_comp["method"] == "RandomSearch")]
            rs_histories = np.array(rs_sub["history"].tolist())
            rs_mean = np.mean(rs_histories, axis=0)
            rs_std = np.std(rs_histories, axis=0)

            iters = np.arange(len(pso_mean))

            ax.semilogy(iters, pso_mean + 1e-16, label="PSO (Swarm)", color="#1E40AF", linewidth=2.0)
            ax.fill_between(iters, np.maximum(1e-16, pso_mean - 0.5 * pso_std), pso_mean + 0.5 * pso_std, color="#1E40AF", alpha=0.15)

            ax.semilogy(iters, rs_mean + 1e-16, label="Random Search", color="#DC2626", linestyle="--", linewidth=1.8)
            ax.fill_between(iters, np.maximum(1e-16, rs_mean - 0.5 * rs_std), rs_mean + 0.5 * rs_std, color="#DC2626", alpha=0.15)

            ax.set_title(f"{f_name} Function ({d}D)", fontsize=10, fontweight="bold")
            ax.set_xlabel("Iteration", fontsize=8.5)
            ax.set_ylabel("Best Fitness (Log Scale)", fontsize=8.5)
            if row_idx == 0 and col_idx == 0:
                ax.legend(loc="upper right", frameon=True, fontsize=8)

    plt.suptitle("Convergence Comparison: PSO Swarm Intelligence vs. Random Search Baseline", fontsize=12, fontweight="bold", y=0.98)
    plt.tight_layout()
    fig1_path = FIG_DIR / "pso_convergence_comparison.png"
    plt.savefig(fig1_path)
    plt.close()
    print(f"[OK] Convergence plot saved to: {fig1_path}")

    # -------------------------------------------------------------
    # Figure 2: Parameter Sensitivity (Inertia Weight w)
    # -------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(8, 5), dpi=300)
    w_palette = {0.2: "#94A3B8", 0.4: "#F59E0B", 0.7: "#10B981", 0.9: "#3B82F6", 1.2: "#EF4444"}

    for w_val in sorted(df_w["w"].unique()):
        sub = df_w[df_w["w"] == w_val]
        hists = np.array(sub["history"].tolist())
        mean_h = np.mean(hists, axis=0)
        label_text = f"w = {w_val} {'(Divergence)' if w_val >= 1.0 else '(Optimal)' if w_val == 0.7 else ''}"
        ax.semilogy(mean_h + 1e-16, label=label_text, color=w_palette.get(w_val, "#333"), linewidth=2.0)

    ax.set_title("Parameter Sensitivity: Impact of Inertia Weight (w) on Rastrigin 5D", fontsize=11, fontweight="bold", pad=10)
    ax.set_xlabel("Iteration", fontsize=9.5)
    ax.set_ylabel("Mean Best Fitness (Log Scale)", fontsize=9.5)
    ax.legend(loc="upper right", frameon=True, fontsize=8.5)
    plt.tight_layout()
    fig2_path = FIG_DIR / "pso_inertia_sensitivity.png"
    plt.savefig(fig2_path)
    plt.close()
    print(f"[OK] Inertia sensitivity plot saved to: {fig2_path}")

    # -------------------------------------------------------------
    # Figure 3: Swarm Size Sensitivity (Fixed Budget)
    # -------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(8, 5), dpi=300)
    s_palette = {10: "#F59E0B", 20: "#10B981", 50: "#3B82F6", 100: "#8B5CF6"}

    for s_val in sorted(df_s["swarm_size"].unique()):
        sub = df_s[df_s["swarm_size"] == s_val]
        mean_fit = sub["best_fitness"].mean()
        std_fit = sub["best_fitness"].std()
        ax.bar(
            str(s_val),
            mean_fit,
            yerr=std_fit,
            capsize=5,
            color=s_palette.get(s_val, "#475569"),
            alpha=0.85,
            edgecolor="black",
            linewidth=0.8
        )

    ax.set_title("Swarm Size Sensitivity: Final Fitness under Equal Budget (3000 Evals)", fontsize=11, fontweight="bold", pad=10)
    ax.set_xlabel("Swarm Size (S)", fontsize=9.5)
    ax.set_ylabel("Final Best Fitness (Lower is Better)", fontsize=9.5)
    plt.tight_layout()
    fig3_path = FIG_DIR / "pso_swarmsize_sensitivity.png"
    plt.savefig(fig3_path)
    plt.close()
    print(f"[OK] Swarm size sensitivity plot saved to: {fig3_path}")

    # -------------------------------------------------------------
    # Figure 4: Boids 2D Flocking Snapshots
    # -------------------------------------------------------------
    fig, axes = plt.subplots(1, 4, figsize=(16, 4), dpi=300)
    boids = BoidsSimulation(num_boids=60, box_size=100.0, neighbor_radius=18.0, seed=42)
    snapshots = [0, 20, 50, 100]
    snap_idx = 0

    for step_num in range(101):
        if step_num in snapshots:
            ax = axes[snap_idx]
            ax.quiver(
                boids.positions[:, 0],
                boids.positions[:, 1],
                boids.velocities[:, 0],
                boids.velocities[:, 1],
                angles="xy",
                scale_units="xy",
                scale=0.8,
                color="#1E40AF",
                width=0.007
            )
            order_param = boids.measure_polarization()
            ax.set_title(f"t = {step_num} (Order: {order_param:.2f})", fontsize=10, fontweight="bold")
            ax.set_xlim(0, 100)
            ax.set_ylim(0, 100)
            ax.set_aspect("equal")
            snap_idx += 1
        boids.step()

    plt.suptitle("Emergence of Swarm Flocking (Reynolds Boids: Separation, Alignment, Cohesion)", fontsize=12, fontweight="bold", y=1.02)
    plt.tight_layout()
    fig4_path = FIG_DIR / "boids_flocking_snapshots.png"
    plt.savefig(fig4_path)
    plt.close()
    print(f"[OK] Boids snapshots saved to: {fig4_path}")


# ============================================================================
# 7. Main Execution Pipeline
# ============================================================================

def run_all_experiments():
    """Runs complete experimental suite and writes tabular summaries."""
    print("=" * 80)
    print("      LAB 2: SWARM INTELLIGENCE BENCHMARK & PARAMETER SENSITIVITY")
    print("=" * 80)

    # 1. PSO vs Random Search
    df_comp = run_benchmark_pso_vs_random(dims=[2, 5, 10], num_trials=30, max_iter=100, swarm_size=30)
    
    # Save raw CSV
    df_comp_to_save = df_comp.drop(columns=["history"])
    comp_csv = DATA_DIR / "pso_vs_random_results.csv"
    df_comp_to_save.to_csv(comp_csv, index=False)
    print(f"[OK] Benchmark raw results saved to: {comp_csv}")

    # 2. Parameter Sensitivity: Inertia weight w
    df_w = run_inertia_sensitivity_experiment(func_name="Rastrigin", dim=5, w_values=[0.2, 0.4, 0.7, 0.9, 1.2], num_trials=25)
    
    # 3. Parameter Sensitivity: Swarm size S
    df_s = run_swarmsize_sensitivity_experiment(func_name="Rastrigin", dim=5, sizes=[10, 20, 50, 100], total_eval_budget=3000, num_trials=25)

    # 4. Generate all charts
    generate_benchmark_plots(df_comp, df_w, df_s)

    # 5. Build summary table
    summary_grouped = df_comp.groupby(["function", "dim", "method"]).agg(
        mean_best=("best_fitness", "mean"),
        std_best=("best_fitness", "std"),
        median_best=("best_fitness", "median"),
        mean_time_ms=("time_sec", lambda t: np.mean(t) * 1000.0)
    ).reset_index()

    summary_json = summary_grouped.to_dict(orient="records")
    with open(DATA_DIR / "benchmark_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary_json, f, indent=2)

    print("\n" + "=" * 80)
    print(f"{'Function':<12} | {'Dim':<4} | {'Method':<14} | {'Mean Best Fitness':<22} | {'Time (ms)':<10}")
    print("-" * 80)
    for _, r in summary_grouped.iterrows():
        print(f"{r['function']:<12} | {r['dim']:<4} | {r['method']:<14} | {r['mean_best']:>12.4e} ± {r['std_best']:<8.2e} | {r['mean_time_ms']:>8.2f} ms")
    print("=" * 80 + "\n")


if __name__ == "__main__":
    run_all_experiments()
