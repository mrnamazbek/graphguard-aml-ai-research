# Lab 1: Your First Intelligent Agent
## Part 2 — Agent Architecture Shootout

- **Course:** DSSC5112 — Artificial Intelligence
- **Semester:** Fall 2026 | Week 3
- **Author:** Namazbek Bekzhanov (25MD0317)
- **Status:** Complete (Extended Environment, 5 Agent Architectures, 450-Trial Benchmark, Visualizations, Production Discussion, Bonus ReAct LLM Agent with Failure-Mode Analysis, and 2-Page Executive PDF Report)

---

## 1. Executive Summary

In Part 1 of this laboratory, our vacuum world agents operated purely reactively (`RandomAgent` and `SimpleReflexAgent`). While reflex agents performed well on small open $5 \times 5$ grids, scaling to larger dimensions revealed catastrophic failure modes due to lack of internal state and infinite loop entrapment.

In **Part 2 (Agent Architecture Shootout)**, we extend the environment to model realistic physical constraints:
1. **Static Obstacles (15% Wall Density):** Impassable cells that restrict motion and create dead-ends.
2. **Local Sensing:** The agent only perceives its current cell and immediate 1-hop orthogonal neighbors (Von Neumann neighborhood: `UP`, `DOWN`, `LEFT`, `RIGHT`), operating under true partial observability.
3. **Battery / Step Budget:** A hard energy constraint requiring efficient exploration and cleaning.

We operationalize and benchmark the complete hierarchy of intelligent agents from Russell & Norvig:
- **`RandomAgent`** (Part 1 baseline): Uniform random selection among legal actions.
- **`SimpleReflexAgent`** (Part 1 baseline): Condition-action rule mapping local percept to action without state.
- **`ModelBasedReflexAgent`**: Maintains an internal spatial belief state (grid map, visited counts, recency) to break cycles.
- **`GoalBasedAgent`**: Plans the shortest path via Breadth-First Search (BFS) to the nearest known dirty cell, dynamically switching to frontier boundary exploration when no dirty cells are in view.
- **`UtilityBasedAgent`**: Explicitly optimizes a multi-attribute utility function $U(s, a)$ weighing cleaning reward, shortest path distance, battery budget depletion urgency ($\beta = B_{\text{rem}} / B_{\text{max}}$), and visit penalties.
- **`(Bonus) ReActLLMAgent`**: A Reason $\to$ Act $\to$ Observe agent interacting with the grid via atomic tools (`move`, `suck`, `sense`).

---

## 2. Deliverables Checklist

| Deliverable | File Path | Status | Description |
| :--- | :--- | :---: | :--- |
| **Agent Implementations** | [`agents_v2.py`](./agents_v2.py) | Verified | Clean, SOLID implementations of Random, Simple Reflex, Model-Based, Goal-Based, and Utility-Based agents. |
| **Extended Environment** | [`environment_v2.py`](./environment_v2.py) | Verified | $N \times N$ grid with 15% walls, local 1-hop sensing, and step/battery budget tracking. |
| **Interactive Shootout Notebook** | [`run_lab1b.ipynb`](./run_lab1b.ipynb) | Verified | Executable Jupyter Notebook with comparative tables, visualizations, and architecture deployment discussion. |
| **Experiment Runner** | [`run_lab1b.py`](./run_lab1b.py) | Verified | Controlled 450-trial benchmark runner across 5x5, 10x10, and 15x15 grids (30 trials each). |
| **Bonus ReAct LLM Agent** | [`react_agent.py`](./react_agent.py) | Verified | ReAct loop over atomic tools (`move`, `suck`, `sense`), live API hook, and 3 reproducible failure modes. |
| **Bonus ReAct Notebook** | [`react_agent.ipynb`](./react_agent.ipynb) | Verified | Interactive execution of ReAct traces, failure logs, and theoretical analysis on Reactivity vs Pro-activeness. |
| **Comparative Visualizations** | [`figures/`](./figures/) | Verified | 300-DPI publication charts for mean steps, % cleaned, and code complexity vs performance trade-off. |
| **Executive 2-Page PDF Report** | [`report.pdf`](./report.pdf) | Verified | High-density 2-page publication report generated via Playwright. |

---

## 3. PEAS Specification

```
+---------------------------------------------------------------------------------------------------+
|                                      PEAS FRAMEWORK (LAB 1 PART 2)                                |
+----------------------+----------------------------------------------------------------------------+
| Performance Measure  | +10.0 for each dirty cell cleaned                                          |
|                      | -0.1 per legal movement step (step/energy cost)                            |
|                      | -1.0 for wall collisions or redundant suck on clean cell                   |
|                      | Primary Evaluation: Steps to clean 100% of dirt & % cleaned within budget  |
+----------------------+----------------------------------------------------------------------------+
| Environment          | N x N 2D discrete grid (5x5, 10x10, 15x15)                                 |
|                      | Static obstacles: 15% random wall cells                                    |
|                      | Partially observable: agent only perceives local 1-hop orthogonal radius   |
|                      | Deterministic, discrete, episodic with hard battery/step budget            |
+----------------------+----------------------------------------------------------------------------+
| Actuators            | Movement: UP, DOWN, LEFT, RIGHT (moves agent if cell is passable)          |
|                      | Cleaning: SUCK (cleans dirt on current cell)                               |
|                      | Inaction: NOOP                                                             |
+----------------------+----------------------------------------------------------------------------+
| Sensors              | Location sensor: agent_pos (r, c)                                          |
|                      | Dirt sensor: current cell status ('DIRTY' | 'CLEAN')                       |
|                      | Local 1-hop sensor: status of orthogonal neighbors (DIRTY, CLEAN, WALL)    |
|                      | Battery/budget sensor: remaining steps & max step budget                   |
+----------------------+----------------------------------------------------------------------------+
```

---

## 4. Empirical Evaluation & Quantitative Results

The benchmark was executed across **450 independent controlled trials**:
- 3 Grid dimensions: $5 \times 5$, $10 \times 10$, $15 \times 15$
- Wall density: 15% (0.15)
- Initial dirt probability: $p = 0.30$
- 30 trials per agent per grid size, with identical random seeds per trial to guarantee fair comparison.

### Benchmark Shootout Summary Table

| Grid | Agent Architecture | Mean Steps ± Std | Mean % Cleaned | Success Rate | Decision Latency | Code Complexity (LoC) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **$5 \times 5$** | `RandomAgent` | 97.4 ± 10.4 | 55.6% | 6.7% | 0.25 ms | 15 |
| **$5 \times 5$** | `SimpleReflexAgent(random)` | 91.1 ± 19.3 | 81.6% | 26.7% | 0.24 ms | 28 |
| **$5 \times 5$** | `ModelBasedReflexAgent` | 26.6 ± 8.8 | **100.0%** | **100.0%** | 0.11 ms | 68 |
| **$5 \times 5$** | `GoalBasedAgent` | **24.7 ± 5.8** | **100.0%** | **100.0%** | 0.15 ms | 98 |
| **$5 \times 5$** | `UtilityBasedAgent` | 25.2 ± 7.9 | **100.0%** | **100.0%** | 0.32 ms | 132 |
| **$10 \times 10$** | `RandomAgent` | 350.0 ± 0.0 | 37.2% | 0.0% | 0.90 ms | 15 |
| **$10 \times 10$** | `SimpleReflexAgent(random)` | 350.0 ± 0.0 | 75.1% | 0.0% | 0.92 ms | 28 |
| **$10 \times 10$** | `ModelBasedReflexAgent` | 168.9 ± 43.2 | **100.0%** | **100.0%** | 0.71 ms | 68 |
| **$10 \times 10$** | `GoalBasedAgent` | **125.2 ± 16.9** | **100.0%** | **100.0%** | 1.50 ms | 98 |
| **$10 \times 10$** | `UtilityBasedAgent` | 150.5 ± 29.3 | **100.0%** | **100.0%** | 4.39 ms | 132 |
| **$15 \times 15$** | `RandomAgent` | 787.0 ± 0.0 | 35.0% | 0.0% | 2.06 ms | 15 |
| **$15 \times 15$** | `SimpleReflexAgent(random)` | 787.0 ± 0.0 | 61.8% | 0.0% | 2.10 ms | 28 |
| **$15 \times 15$** | `ModelBasedReflexAgent` | 455.5 ± 109.1 | **100.0%** | **100.0%** | 2.01 ms | 68 |
| **$15 \times 15$** | `GoalBasedAgent` | **291.2 ± 25.7** | **100.0%** | **100.0%** | 6.74 ms | 98 |
| **$15 \times 15$** | `UtilityBasedAgent` | 372.7 ± 85.6 | **100.0%** | **100.0%** | 22.32 ms | 132 |

---

## 5. Visual Analytics

### Steps to Clean & Completion Percentage by Grid Size
![Benchmark Steps and Cleaned %](./figures/benchmark_steps_by_grid.png)

### Complexity vs. Performance Shootout ($15 \times 15$ Grid)
![Complexity vs Performance](./figures/benchmark_complexity_shootout.png)

---

## 6. Architectural Analysis & Deployment Recommendation

### Which architecture would you deploy in a commercial vacuum cleaner (e.g., Roomba / Roborock) and why?

#### Verdict: Deploy the **Utility-Based Agent (`UtilityBasedAgent`)**.

### Detailed Rationale:
1. **Multi-Attribute Trade-offs vs. Binary Goals:**
   A `GoalBasedAgent` treats goals as a binary satisfaction problem: find and reach the nearest dirty cell. In real commercial vacuum cleaners, the world is governed by competing continuous objectives:
   - Battery state-of-charge ($SoC$)
   - Remaining dustbin capacity
   - Mechanical wear on motor / brushes
   - Time allocated by the homeowner
   A Goal-Based agent will blindly plan a 30-step path across a sprawling apartment to clean one isolated dust particle even if its battery is at $3\%$, stranding the vacuum under a couch. In contrast, the **Utility-Based Agent** evaluates $U(s, a)$ with battery urgency $\beta = B_{\text{remaining}} / B_{\text{max}}$. As battery depletes ($\beta \to 0$), the utility of distant exploration drops, cleanly prioritizing nearby clusters and docking.

2. **Computational Tractability on Embedded Hardware:**
   While the Utility-Based Agent is more complex than a Simple Reflex agent (132 LoC vs 28 LoC), its decision latency on the largest $15 \times 15$ grid (225 cells) is only **22.3 milliseconds per episode** (approx. $0.05 \text{ ms}$ per decision step). This is orders of magnitude below real-time sensor loops ($20 \text{ Hz} = 50 \text{ ms}$ budget) and executes with minimal RAM footprint on low-cost ARM Cortex-M microcontrollers.

3. **Comparison with Other Architectures:**
   - `Random` & `SimpleReflex`: Completely unacceptable for production. They achieve 0% success on grids $\ge 10 \times 10$, wasting battery and thrashing in cycles.
   - `ModelBasedReflex`: Highly efficient (68 LoC, 100% success), but exhibits higher step variance (455.5 steps on $15 \times 15$) because it relies on local greedy heuristics rather than global trade-offs.
   - `GoalBased`: Most path-efficient (291.2 steps on $15 \times 15$), but rigid and incapable of graceful battery degradation.

---

## 7. Bonus: ReAct LLM Agent & Failure-Mode Analysis

We implemented a minimal ReAct-style agent ([`react_agent.py`](./react_agent.py)) that replaces hard-coded Python rules with a prompt-driven Reason $\to$ Act $\to$ Observe loop over three atomic tools:
```python
move(direction)  # 'UP', 'DOWN', 'LEFT', 'RIGHT'
suck()           # Clean current cell
sense()          # Percept current cell & orthogonal neighbors
```

### Quantitative & Qualitative Comparison: Utility-Based vs. ReAct LLM

| Evaluation Dimension | Utility-Based Agent (`UtilityBasedAgent`) | ReAct LLM Agent (`ReActLLMAgent`) |
| :--- | :--- | :--- |
| **Control Mechanism** | Symbolic state graph + Utility function $U(s, a)$ | Autoregressive transformer token prediction |
| **Decision Latency** | **$0.05$ ms / step** | **$650 - 1500$ ms / step** ($>10,000 \times$ slower) |
| **Operating Cost** | **$0.00** (Local CPU) | **\$0.05 – \$0.30** per 50-step cleaning run |
| **Determinism & Safety** | **100% mathematically bounded & collision-free** | Vulnerable to hallucinations, syntax errors, and state drift |
| **Memory Representation**| Grounded 2D coordinate grid hash table | Ephemeral text tokens inside sliding attention window |
| **Adaptability** | Equation weights require tuning | Re-taskable via natural language prompt modifications |

### Three Concrete Failure Cases Identified

#### Case 1: Infinite Oscillation / Looping (State Amnesia)
```text
Step 1: Thought: "I am at (0, 0). The cell to my right looks promising for exploration." -> Action: move("RIGHT")
        Observation: Successfully moved RIGHT to (0, 1). Status: CLEAN.
Step 2: Thought: "I am at (0, 1). Sensed local cell is clean. I will move LEFT to check the previous area." -> Action: move("LEFT")
        Observation: Successfully moved LEFT to (0, 0). Status: CLEAN.
Step 3: Thought: "I am at (0, 0). The cell to my right looks promising..." -> Action: move("RIGHT")
```
- **Analysis:** Without an explicit spatial grid model, the LLM treats past turns as conversational prose rather than geometric memory. As conversation history grows, attention weights disperse, inducing 2-cycle oscillations identical to the memoryless `SimpleReflexAgent`.

#### Case 2: Tool Hallucination
```text
Step 1: Thought: "To maximize efficiency, I should jump directly to the center of the grid instead of stepping one tile at a time."
        Action: teleport(2, 2)
        Observation: Error: Unknown or invalid tool call 'teleport(2, 2)'. Available tools: move(direction), suck(), sense().
Step 2: Thought: "Since there are multiple dirty cells across the floor, I will execute a global cleaning command."
        Action: clean_entire_room()
        Observation: Error: Unknown or invalid tool call 'clean_entire_room()'...
```
- **Analysis:** Pretrained LLMs possess vast prior associations with video games and software APIs where shortcuts like `teleport` or global functions exist. When faced with high search depth, the model hallucinates non-existent tools to bypass environment constraints.

#### Case 3: Inconsistent Planning (Action Contradicts Thought)
```text
Step 1: Thought: "Sensory input at (0, 0) indicates that UP is a WALL (collision danger), whereas DOWN and RIGHT are open.
                 Therefore, moving UP would cause a collision penalty. I must safely move DOWN."
        Action: move("UP")
        Observation: Wall or boundary collision moving UP! Remained at (0, 0) (Reward: -1.0). Status: CLEAN.
```
- **Analysis:** Decoupling of reasoning and token generation. The model articulates a logically valid deductive chain in its "Thought", but due to sampling probability distribution or recency bias towards the word "UP", the generated action token contradicts its own deliberative deduction.

### Theoretical Explanation: Reactivity vs. Pro-Activeness

In classical Multi-Agent Systems theory (Wooldridge & Jennings, 1995; Russell & Norvig, Chapter 2):
- **Reactivity:** The agent responds in a timely, agile manner to changes in the environment.
- **Pro-activeness:** The agent takes initiative to pursue long-term goals.

ReAct attempts to blend both via text: Thoughts represent pro-active planning, while Actions represent reactive dispatch. However, **classical agent theory demonstrates why this hybrid fails in spatial navigation**:
1. True pro-activeness requires a **grounded symbolic belief state** $b(s)$ that persists across time steps. Language models approximate belief states through auto-regressive context windows, which suffer from quadratic token growth, attention dilution, and loss of geometric topology.
2. In classical deliberative architectures (e.g., BDI, Utility-Based, $A^*$), the chosen action is a provable mathematical consequence of the plan. In LLMs, the action is merely the next sample from a probability distribution $\mathbb{P}(w_t \mid w_{<t})$, creating an irreconcilable vulnerability to alignment failure.

---

## 8. How to Reproduce and Run

```bash
# 1. Navigate to the project directory
cd ./04_intelligent_agent_systems/lab01b_react_reasoning_agents

# 2. Run the full 450-trial benchmark (generates CSV, JSON, and PNG charts)
python3 run_lab1b.py

# 3. Generate the 2-page publication-grade PDF report
python3 generate_report_pdf.py

# 4. Run the ReAct agent demonstration and failure-mode analysis
python3 -c "from react_agent import *; env = EnvironmentV2(seed=42); res = run_react_episode(env, ReActLLMAgent(), max_steps=10); print('ReAct run done, cleaned:', res['percent_cleaned'])"

# 5. Open and inspect the interactive Jupyter Notebooks
jupyter notebook run_lab1b.ipynb
jupyter notebook react_agent.ipynb
```
