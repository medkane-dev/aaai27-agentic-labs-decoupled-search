# Sharing Evidence Without Synchronizing Search: Decoupling Observation Sharing from Decision Coupling in Simulated Agentic Laboratories

**Status:** Private Research Repository (AAAI-27 Workshop Submission — Keep Private During Double-Blind Review)

## Overview
Autonomous multi-agent laboratories must coordinate parallel physical experiments under finite assay budgets. We show that organizational science's intuition that limiting communication preserves exploration conflates two separable architectural layers: **(1) shared experimental records with deduplicated scheduling** and **(2) decision coupling** (synchronizing agents' search incumbents or surrogate inductive biases).

## Key Quantitative Findings

### 1. Five-Architecture Combinatorial NK Benchmark (`N = 20`, `K ∈ {0, 2, 4, 8, 12}`, `50` Matched Seeds, `B = 320` Assays)
- **Incumbent Decoupling Advantage:** Holding global shared history and deduplicated scheduling constant (`B` vs. `C`), decoupled search maintains far higher candidate diversity (`≈ 0.500` vs. `0.003` normalized Hamming distance) and significantly outperforms synchronized search on rugged landscapes:
  - `K = 4`: `+0.0088 ± 0.0082` (`p_Holm = 0.0197`)
  - `K = 8`: `+0.0104 ± 0.0081` (`p_Holm = 0.0197`)
  - `K = 12`: `+0.0149 ± 0.0083` (`p_Holm = 0.0030`)
- **Eliminating Duplicate Assay Waste (`K = 8`, `τ ∈ {4, 8, 16, ∞}`):** Private-DB modular migration (`D`) wastes `4.2% → 40.5%` of assays on duplicates, whereas Global-DB + Deduplicated Queue (`E`) holds duplicates strictly at `0.0%` and improves final yield at `τ = 4` (`p = 0.021`) and `τ = 8` (`p = 0.002`).

![NK Decoupling Gain and Duplicate Waste](charts/01_nk_decoupling_and_waste.png)

### 2. Nine-Architecture Synthetic 4D Catalytic Reactor ODE Benchmark (`50` Reactors, `B = 120` Assays)
- **Surrogate Heterogeneity:** `Hetero. Shared-DB` achieves `Mean AUC = 0.4459 ± 0.0223` and `Final Yield = 0.5009 ± 0.0258`, outperforming the 4-kernel homogeneous average on AUC (`p_Holm = 1.4 × 10⁻⁵`) and `Private Modular` on both AUC (`+0.0285`, `p_Holm = 8.1 × 10⁻⁵`) and Final Yield (`+0.0405`, `p_Holm = 1.0 × 10⁻⁴`).

![Synthetic Catalytic ODE Surrogate Pareto](charts/02_ode_surrogate_pareto.png)

## Reproducing All Experiments
Run the self-contained reproduction script included in this repository:
```bash
python3 reproduce_all.py
```
