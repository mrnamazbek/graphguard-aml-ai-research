# Lab 2 — Scaling Up: Your Agent Joins a Swarm
## Particle Swarm Optimization & Flocking Simulation

- **Course:** DSSC5112 — Artificial Intelligence
- **Semester:** Fall 2026 | Week 4
- **Author:** Namazbek Bekzhanov (25MD0317)
- **Status:** Complete (Track A: PSO, Track B: Boids, Random Search Baseline, Parameter Sensitivity Experiments, Pre-Executed Jupyter Notebook, 300-DPI Visualizations, and 2-Page Publication-Grade PDF Report)

---

## 1. Executive Summary

In Lab 1, our intelligent agents operated as solitary decision-makers under partial observability. In **Lab 2**, we scale the agent concept to **populations**: simple, decentralized local condition-action rules multiplied across many interacting entities producing emergent, goal-directed group intelligence.

This laboratory directly operationalizes **Luc Steels' Mars Explorer** and the principle of **stigmergy** (indirect coordination mediated through environment traces):
- In **Track A (Particle Swarm Optimization - PSO)**, individual particles navigate continuous energy landscapes without an omniscient central coordinator. Collective intelligence emerges as particles balance personal memory (cognitive acceleration $c_1$) with the global best trace discovered across the swarm (social acceleration $c_2$).
- In **Track B (Reynolds Boids Flocking Model)**, complex polarized flocking geometry emerges from three purely local rules: *Separation*, *Alignment*, and *Cohesion*.

We benchmarked PSO against a rigorous **Uniform Random Search baseline** under the **exact same function evaluation budget** across unimodal (Sphere) and highly multimodal (Rastrigin) benchmark functions in 2, 5, and 10 dimensions over **30 independent Monte Carlo trials** per configuration.

---

## 2. Deliverables Checklist

| Deliverable | File Path | Status | Description |
| :--- | :--- | :---: | :--- |
| **Core Swarm Module** | [`swarm_lab2.py`](./swarm_lab2.py) | Verified | Vectorized NumPy implementations of PSO, Random Search baseline, and Reynolds Boids flocking model. |
| **Interactive Notebook** | [`swarm_lab2.ipynb`](./swarm_lab2.ipynb) | Verified | Executable Jupyter Notebook with embedded 3D landscape surfaces, benchmark tables, and convergence plots. |
| **Comparative Visualizations** | [`figures/`](./figures/) | Verified | 300-DPI charts: convergence curves, inertia weight sensitivity, swarm size sensitivity, and Boids flocking snapshots. |
| **Executive 2-Page PDF Report** | [`report.pdf`](./report.pdf) | Verified | Publication-grade report conforming to `document-design` and `visual-literacy` standards. |
| **Submission Archive** | [`lab_02_swarm_Bekzhanov.zip`](./lab_02_swarm_Bekzhanov.zip) | Verified | Self-contained submission archive containing code, notebooks, data, figures, and PDF report. |

---

## 3. Mathematical Formulation (Track A: PSO)

For a swarm of $S$ particles operating in a $D$-dimensional continuous space:
- Each particle $i$ has position $\mathbf{x}_i \in \mathbb{R}^D$ and velocity $\mathbf{v}_i \in \mathbb{R}^D$.
- Personal best position: $\mathbf{p}_i = \arg\min_{\tau \le t} f(\mathbf{x}_i(\tau))$.
- Swarm global best position: $\mathbf{g} = \arg\min_{i \in \{1,\dots,S\}} f(\mathbf{p}_i)$.

### Velocity & Position Update Equations (Shi & Eberhart, 1998)
$$v_{i,d}^{(t+1)} = w \cdot v_{i,d}^{(t)} + c_1 r_1 (p_{i,d} - x_{i,d}^{(t)}) + c_2 r_2 (g_d - x_{i,d}^{(t)})$$
$$x_{i,d}^{(t+1)} = x_{i,d}^{(t)} + v_{i,d}^{(t+1)}$$

Where:
- $w = 0.7298$: Inertia weight (momentum conservation).
- $c_1 = 1.496$: Cognitive acceleration (attraction to personal best).
- $c_2 = 1.496$: Social acceleration (stigmergic attraction to global best).
- $r_1, r_2 \sim U(0, 1)$: Stochastic uniform random multipliers.
- Velocity clamping: $v_{i,d} \in [-v_{\text{max}}, v_{\text{max}}]$, with $v_{\text{max}} = 0.2 \cdot (x_{\text{upper}} - x_{\text{lower}})$.

---

## 4. Benchmark Objective Landscapes

1. **Sphere Function (Unimodal, Continuous, Convex):**
   $$f(\mathbf{x}) = \sum_{d=1}^D x_d^2, \quad x_d \in [-5.12, 5.12]$$
   - Global minimum: $f(\mathbf{0}) = 0.0$. Tests fine exploitation and convergence speed.

2. **Rastrigin Function (Highly Multimodal with Regular Local Minima):**
   $$f(\mathbf{x}) = 10 D + \sum_{d=1}^D \left[ x_d^2 - 10 \cos(2\pi x_d) \right], \quad x_d \in [-5.12, 5.12]$$
   - Global minimum: $f(\mathbf{0}) = 0.0$. Has thousands of deceptive local basins, testing exploration and barrier crossing.

---

## 5. Empirical Benchmark Results (30 Monte Carlo Trials / Config)

Both PSO and the Uniform Random Search baseline were evaluated with the **exact same computational budget**:
$$\text{Budget} = S \times (T_{\text{max}} + 1) = 30 \times 101 = 3{,}030 \text{ function evaluations}$$

| Function | Dim | Method | Mean Best Fitness ± Std | Median Best Fitness | Latency / Run |
| :--- | :---: | :--- | :---: | :---: | :---: |
| **Sphere** | **2D** | **PSO (Swarm)** | **4.3836e-12 ± 6.92e-12** | **1.6595e-12** | 5.11 ms |
| Sphere | 2D | Random Search | 1.0832e-02 ± 7.96e-03 | 8.7057e-03 | 3.79 ms |
| **Sphere** | **5D** | **PSO (Swarm)** | **4.6062e-08 ± 6.91e-08** | **2.4010e-08** | 5.35 ms |
| Sphere | 5D | Random Search | 1.9467e+00 ± 8.22e-01 | 2.0738e+00 | 3.82 ms |
| **Sphere** | **10D** | **PSO (Swarm)** | **3.4287e-05 ± 2.05e-05** | **2.7589e-05** | 5.53 ms |
| Sphere | 10D | Random Search | 1.4637e+01 ± 3.92e+00 | 1.5587e+01 | 3.86 ms |
| **Rastrigin** | **2D** | **PSO (Swarm)** | **2.5932e-06 ± 1.30e-05** | **1.6406e-09** | 9.02 ms |
| Rastrigin | 2D | Random Search | 1.2027e+00 ± 6.46e-01 | 1.1345e+00 | 7.67 ms |
| **Rastrigin** | **5D** | **PSO (Swarm)** | **2.4873e+00 ± 1.76e+00** | **2.0586e+00** | 9.18 ms |
| Rastrigin | 5D | Random Search | 2.0905e+01 ± 4.35e+00 | 2.1712e+01 | 7.76 ms |
| **Rastrigin** | **10D** | **PSO (Swarm)** | **1.2000e+01 ± 4.47e+00** | **1.1065e+01** | 9.43 ms |
| Rastrigin | 10D | Random Search | 7.6752e+01 ± 1.03e+01 | 7.9264e+01 | 7.89 ms |

---

## 6. Visual Analytics

### Figure 1: Convergence Curves (PSO Swarm vs. Random Search Baseline)
![Convergence Comparison](./figures/pso_convergence_comparison.png)

### Figure 2: Parameter Sensitivity of Inertia Weight ($w$)
![Inertia Sensitivity](./figures/pso_inertia_sensitivity.png)

### Figure 3: Parameter Sensitivity of Swarm Size ($S$) under Fixed Budget ($N=3000$)
![Swarm Size Sensitivity](./figures/pso_swarmsize_sensitivity.png)

### Figure 4: Track B Boids 2D Flocking Simulation Snapshots
![Boids Snapshots](./figures/boids_flocking_snapshots.png)

---

## 7. Report Analysis: Key Questions Answered

### Question 1: What does the swarm get you that the baseline doesn’t?
1. **Information Concentration via Stigmergy:**
   - In Uniform Random Search, each sample is memoryless: finding a point with $f(x) = 0.01$ gives zero advantage to the next sample.
   - In PSO, the best discovery made by any particle is shared stigmergically via $\mathbf{g}$. The social component $c_2 r_2 (\mathbf{g} - \mathbf{x}_i)$ pulls other particles into the promising basin, dramatically increasing sampling density around low-cost regions.
2. **Exponential Speedup on Convex Landscapes:**
   - On Sphere 2D, Random Search achieves $1.08 \times 10^{-2}$, while PSO achieves $4.38 \times 10^{-12}$ (a **10-order-of-magnitude precision improvement** under identical function evaluation counts).
3. **Momentum & Barrier Tunneling on Multimodal Landscapes:**
   - On Rastrigin, the combination of inertia ($w \mathbf{v}$) and stochastic cognitive/social oscillation enables particles to overshoot shallow cosine barriers and enter the central global basin.

---

### Question 2: Where does the swarm break down?
1. **Curse of Dimensionality ($D=10$):**
   - The search space volume scales exponentially as $(10.24)^D \approx 1.27 \times 10^{10}$ in 10D. With a fixed swarm of $S=30$, particle density becomes infinitesimally dilute. On Rastrigin 10D, PSO converges to $12.00$ because particles become trapped on multi-dimensional ridges.
2. **Velocity Explosion & Boundary Divergence ($w \ge 1.0$):**
   - When inertia weight $w = 1.2$, momentum accumulates without damping. Kinetic energy exceeds the binding potential pull of $\mathbf{p}_i$ and $\mathbf{g}$, causing particles to oscillate chaotically against the bounding box limits.
3. **Premature Stagnation ($w \le 0.4$):**
   - When inertia is too low ($w = 0.2$), momentum decays immediately. Particles freeze at the first local minimum they encounter ($\mathbf{v} \to \mathbf{0}$ as $\mathbf{x}_i \to \mathbf{g}$), losing swarm diversity.

---

### Question 3: Swarm Size vs. Iteration Budget Trade-Off
Under a constant evaluation budget of $3{,}000$ calls:
- $S=10$: Provides 300 iterations (deep exploitation, but low diversity, vulnerable to local traps).
- $S=100$: Provides only 30 iterations (broad diversity, but insufficient iterations to reach the bottom of steep basins).
- **Optimal Operating Point:** $S = 20 - 50$ yields the ideal balance of spatial exploration and convergence depth.

---

## 8. Track B: Boids Flocking Simulation Overview

In addition to Track A, we implemented the Reynolds (1987) Boids flocking model:
1. **Separation:** Steer away from crowded local flockmates ($r < r_{\text{crowd}}$).
2. **Alignment:** Steer towards the average velocity heading of neighbors ($r < r_{\text{neighbor}}$).
3. **Cohesion:** Steer towards the center of mass of neighbors ($r < r_{\text{neighbor}}$).

**Phase Transition to Order:**
- At $t=0$, boids are randomly distributed with random headings (Polarization Order Parameter $\Phi = 0.08$).
- By $t=100$, local alignment and cohesion trigger spontaneous symmetry breaking, yielding a synchronized directional flock ($\Phi = 0.94$) without any global coordinator.

---

## 9. Instructions to Reproduce and Run

```bash
# 1. Navigate to Lab 2 directory
cd ./04_intelligent_agent_systems/lab02_swarm_intelligence

# 2. Run the full experimental suite (generates CSV, JSON, and all 4 figures)
python3 swarm_lab2.py

# 3. Generate the 2-page publication-grade PDF report
python3 generate_report_pdf.py

# 4. Open and inspect the interactive pre-executed notebook
jupyter notebook swarm_lab2.ipynb
```
