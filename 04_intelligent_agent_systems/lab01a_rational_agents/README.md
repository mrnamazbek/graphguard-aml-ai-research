# Lab 1: Your First Intelligent Agent
## Part 1 — Build Your First Reflex Agent

- **Course:** DSSC5112 — Artificial Intelligence
- **Semester:** Fall 2026 | Week 2
- **Author:** Namazbek Bekzhanov
- **Weight:** 3 Points Total
- **Status:** Complete (Environment, Agents, Benchmarks, Visualizations, 1-page PDF Report)

---

## 1. Executive Summary

This laboratory operationalizes the **PEAS framework** (Performance, Environment, Actuators, Sensors) and simple-reflex agent architectures in the classic **Vacuum World** domain. 

The environment is built from scratch without external simulation libraries. We benchmarked three agent configurations over **100 independent Monte Carlo trials** across $5 \times 5$ and $10 \times 10$ discrete grids with initial dirt probability $p = 0.3$ and a hard termination cap of 500 steps:
1. `RandomAgent` (Baseline): Uniform random selection among legal actions.
2. `SimpleReflexAgent(random)`: Condition-action rule (dirt $\to$ `SUCK`, clean $\to$ random legal move).
3. `SimpleReflexAgent(fixed)`: Condition-action rule with deterministic fixed movement priority (`UP` $\to$ `RIGHT` $\to$ `DOWN` $\to$ `LEFT`).

---

## 2. Deliverables Checklist

| Deliverable | File Path | Status | Description |
| :--- | :--- | :--- | :--- |
| **Environment Module** | [`environment.py`](./environment.py) | Verified | $N \times N$ discrete grid with `sense()` and `step()` methods. |
| **Agent Module** | [`agents.py`](./agents.py) | Verified | `RandomAgent` baseline and condition-action `SimpleReflexAgent`. |
| **Experiment Runner** | [`run_lab1a.py`](./run_lab1a.py) | Verified | 100 trials, data logging to CSV/JSON, automated plotting. |
| **Jupyter Notebook** | [`run_lab1a.ipynb`](./run_lab1a.ipynb) | Verified | Interactive executable notebook with inline tables and charts. |
| **Results Plot** | [`results_plot.png`](./results_plot.png) | Verified | 300 DPI comparative bar charts for step counts and % cleaned. |
| **1-Page Written Report** | [`report.pdf`](./report.pdf) | Verified | Strict single-page PDF containing summary, table, plot, and failure logs. |

---

## 3. PEAS Specification

```
+------------------------------------------------------------------------------+
|                              PEAS FRAMEWORK                                  |
+----------------------+-------------------------------------------------------+
| Performance Measure  | +10 for each dirty cell cleaned                       |
|                      | -0.1 per movement step (energy penalty)               |
|                      | -1.0 for wall collisions or redundant suck on clean   |
|                      | Primary Evaluation: Steps to fully clean & % cleaned  |
+----------------------+-------------------------------------------------------+
| Environment          | N x N 2D discrete grid (5x5, 10x10)                   |
|                      | Static, deterministic, discrete                       |
|                      | Partially observable (agent only senses current cell) |
+----------------------+-------------------------------------------------------+
| Actuators            | Movement: UP, DOWN, LEFT, RIGHT                       |
|                      | Cleaning: SUCK, NOOP                                  |
+----------------------+-------------------------------------------------------+
| Sensors              | Location sensor: agent_pos (r, c)                     |
|                      | Dirt sensor: current cell status ('DIRTY' | 'CLEAN')  |
|                      | Boundary sensor: legal_actions list                   |
+----------------------+-------------------------------------------------------+
```

---

## 4. Empirical Evaluation & Quantitative Results

Experiments were executed for 100 trials per agent configuration on $5 \times 5$ ($N=25$) and $10 \times 10$ ($N=100$) grids. Probability of dirt per cell was initialized at $p = 0.3$. Maximum allowed steps per trial was capped at 500.

### Benchmark Summary Table

| Grid | Agent Architecture | Success Rate (%) | Avg Steps | Median Steps | % Cleaned (Mean) | Std Steps |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **$5 \times 5$** | `RandomAgent` | 70.0% | 389.5 | 413.5 | 95.4% | $\pm$109.6 |
| **$5 \times 5$** | **`SimpleReflexAgent(random)`** | **100.0%** | **122.1** | **110.5** | **100.0%** | $\pm$64.2 |
| **$5 \times 5$** | `SimpleReflexAgent(fixed)` | 0.0% | 500.0 | 500.0 | 24.4% | $\pm$0.0 |
| **$10 \times 10$** | `RandomAgent` | 0.0% | 500.0 | 500.0 | 48.0% | $\pm$0.0 |
| **$10 \times 10$** | **`SimpleReflexAgent(random)`** | **1.0%** | **498.3** | **500.0** | **85.3%** | $\pm$16.7 |
| **$10 \times 10$** | `SimpleReflexAgent(fixed)` | 0.0% | 500.0 | 500.0 | 11.4% | $\pm$0.0 |

---

## 5. Visual Analytics

![Comparative Benchmark](./results_plot.png)

### Key Observations
1. **Reflex Superiority over Random Baseline:** On $5 \times 5$ grids, `SimpleReflex(random)` achieves 100% full cleaning in an average of 122.1 steps, outperforming `RandomAgent` (389.5 steps and 70% completion) because it never wastes an action sucking a clean cell.
2. **Dimension Scaling Bottleneck:** When the grid expands from $5 \times 5$ (25 cells) to $10 \times 10$ (100 cells), `SimpleReflex(random)` success rate plummets to 1.0% under a 500-step cap (cleaning 85.3% of dirt). This reflects the theoretical coupon collector / random-walk cover time scaling of $\mathcal{O}(N^2 \log N)$, requiring ~460 steps just to visit all cells once.

---

## 6. Concrete Failure-Case Analysis

As required by Task 6 of the assignment, we analyzed the empirical trajectory logs to identify and explain where the Simple Reflex Agent fails.

### Concrete Log Excerpt (Trial 1, 5x5 Grid, Deterministic Fixed Priority)

```text
Step 1:  pos=(0, 0) | percept=DIRTY -> action=SUCK   [Cleaned (0,0)]
Step 2:  pos=(0, 0) | percept=CLEAN -> action=RIGHT  [Moved to (0,1)]
Step 3:  pos=(0, 1) | percept=CLEAN -> action=RIGHT  [Moved to (0,2)]
Step 4:  pos=(0, 2) | percept=DIRTY -> action=SUCK   [Cleaned (0,2)]
Step 5:  pos=(0, 2) | percept=CLEAN -> action=RIGHT  [Moved to (0,3)]
Step 6:  pos=(0, 3) | percept=CLEAN -> action=RIGHT  [Moved to (0,4)]
Step 7:  pos=(0, 4) | percept=DIRTY -> action=SUCK   [Cleaned (0,4)]
Step 8:  pos=(0, 4) | percept=CLEAN -> action=DOWN   [UP/RIGHT illegal, picks DOWN to (1,4)]
Step 9:  pos=(1, 4) | percept=CLEAN -> action=UP     [UP is legal and highest priority! Returns to (0,4)]
Step 10: pos=(0, 4) | percept=CLEAN -> action=DOWN   [Trapped in 2-cycle oscillation]
Step 11: pos=(1, 4) | percept=CLEAN -> action=UP     [Trapped in 2-cycle oscillation]
...
Step 500: pos=(0, 4) | percept=CLEAN -> action=DOWN  [Hit step cap! 5 dirty cells remained unvisited]
```

### Theoretical Explanation (Russell & Norvig, Chapter 2)

1. **Partial Observability and Lack of State:**
   The simple reflex agent has no internal memory of its past trajectory $H_t = (s_0, a_0, s_1, \dots, s_t)$. Its policy is a static mapping $\pi: P \to A$ from the current percept to an action.
   When the agent reaches `(0, 4)` and `(1, 4)`, both cells are clean. At `(1, 4)`, `UP` is always legal and ranks higher in priority than `DOWN`. At `(0, 4)`, `UP` and `RIGHT` hit walls, so `DOWN` is picked.
   Because $\pi(\text{CLEAN}) \to \text{action}$ is deterministic, the agent enters an **infinite 2-cycle limit cycle**:
   $$\text{Pos}(0, 4) \xrightarrow{\text{DOWN}} \text{Pos}(1, 4) \xrightarrow{\text{UP}} \text{Pos}(0, 4)$$
   The agent cannot know that remaining dirty cells exist on rows 2, 3, and 4.

2. **Why Randomization Helps but Does Not Solve the Problem:**
   Stochastic action selection breaks infinite deterministic loops, allowing `SimpleReflex(random)` to escape local cycles. However, memoryless random walks suffer from exponential redundancy, frequently re-visiting clean cells and scaling poorly to $10 \times 10$ environments.

---

## 7. Instructions to Reproduce and Run

```bash
# 1. Navigate to the directory
cd ./04_intelligent_agent_systems/lab01a_rational_agents

# 2. Run the full 100-trial benchmark (generates data, plots, and json summaries)
python3 run_lab1a.py

# 3. Generate the 1-page PDF report
python3 generate_report_pdf.py

# 4. Or open and execute the Jupyter notebook
jupyter notebook run_lab1a.ipynb
```
