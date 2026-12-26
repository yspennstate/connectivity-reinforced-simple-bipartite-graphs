# Connectivity of reinforced simple bipartite graphs

Zenodo: [doi:10.5281/zenodo.24712784](https://doi.org/10.5281/zenodo.24712784) (all versions).

**Author:** Yitzchak Shmalo (Einstein Institute of Mathematics and the Rachel and Selim Benin School of Computer Science and Engineering, The Hebrew University of Jerusalem)

## Overview

Fix degree offsets $\alpha, \beta > 1$ and consider a simple bipartite graph process on two vertex parts of sizes $L, R \to \infty$ with $R/L \to \gamma \in (0,\infty)$, where at each step $s < LR$ one missing cross-edge $uv$ is added with probability proportional to $(d_u(s)+\alpha)(d_v(s)+\beta)$.

This paper resolves Conjecture 1.4 of Maitra (`arXiv:2509.23943`) directly for the sequential simple process:
1. **Connectivity threshold:** $\tau_N = (L+R)^{1 + 1/\min(\alpha,\beta)}$.
2. **Critical Poisson limit:** at $t \sim x \tau_N$ ($x > 0$), isolated vertices converge to $\operatorname{Poisson}(\mu(x))$, all nonisolated vertices lie in a single component with probability tending to $1$, and $\mathbb{P}(G_t \text{ is connected}) \to \exp(-\mu(x))$.
3. **Quantitative upper bound:** valid through all dense times up to completion $t = LR$.

## Repository contents

- `main.tex`, [`main.pdf`](main.pdf) — manuscript source and compiled PDF.
- `figures/` — vector PDF figures (`fig1_critical_poisson_connectivity.pdf`, `fig2_reinforcement_phase_curve.pdf`, `fig3_verification_audit_summary.pdf`).
- `scripts/` — independent exact-arithmetic verification script (`independent_audit.py`), figure script (`make_figures.py`), and saved execution output (`independent_audit.out`).
- `SHA256SUMS`, `LICENSE` — integrity hashes and licenses (CC BY 4.0 for text/figures; MIT for scripts).
