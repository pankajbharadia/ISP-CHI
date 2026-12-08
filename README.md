# Incremental Strict-Projection Convex Hull Insertion (ISP-CHI)

**Author:** Pankaj Bharadia (Assisted by Gemini on 8 Dec 2026)  
**Contact:** pankajbharadia@gmail.com  

Reference implementations (Python & Rust), benchmark scripts, and arXiv LaTeX manuscript for **Incremental Strict-Projection Convex Hull Insertion (ISP-CHI)**—a fast geometric constructive heuristic for the Euclidean Travelling Salesman Problem (ETSP) paired with matrix-backed 2-Opt and Sweep Or-Opt refinement.

---

## Overview

Classical Convex Hull Insertion (CHI) builds high-quality global tours by expanding outward from the convex boundary, but incurs $\mathcal{O}(N^3)$ pairwise detour calculations. Naive orthogonal projection methods reduce candidate screening but suffer from infinite-line artifacts and short-edge bias.

**ISP-CHI** resolves both trade-offs via three mechanisms:
1. **Strict Segment Clamping ($0 \le t \le 1$):** Admits orthogonal projections strictly within active edge endpoints, eliminating cross-map infinite-line jumps.
2. **Top-2 Detour Resolution:** Identifies the two closest orthogonal segments per interior vertex in a single $\mathcal{O}(|E|)$ linear scan and selects the attachment minimizing exact triangle-inequality detour cost $\Delta(p, u, v) = d(u, p) + d(p, v) - d(u, v)$.
3. **Incremental Cache Invalidation:** Upon splitting winning edge $(u, v)$ into $(u, p^*)$ and $(p^*, v)$, evicts $(u, v)$ and updates orthogonal projections exclusively for the two new edges.

---

## Repository Structure

```text
isp-chi-tsp/
├── README.md                  # Project overview, benchmark tables, and usage instructions
├── isp_chi_solver.py          # Complete Python solver (ISP-CHI + Matrix 2-Opt + Sweep Or-Opt)
├── isp_chi_solver.rs          # Zero-dependency Rust implementation & benchmark runner
└── isp_chi_tsp_paper.tex      # arXiv-ready IEEE conference LaTeX manuscript
```

---

## Benchmark Highlights

### 1. Random Euclidean Instances ($N = 300$, $100 \times 100$ Grid, 3-Trial Mean)

| Construction Strategy | Initial Tour | 2-Opt Swaps | Or-Opt Moves | Cleanup Time | Final Tour |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Random Initialization | 16,030.49 | 1,195.3 | 28.0 | 1,350.0 ms | 1,407.08 |
| Nearest Neighbor | 1,583.95 | 77.3 | 26.3 | 3,269.0 ms | 1,364.26 |
| **ISP-CHI (Proposed)** | **1,634.03** | **82.0** | **16.0** | **222.0 ms** | **1,384.61** |

### 2. TSPLIB95 Validation (`EUC_2D` Integer Metric)

| Instance | $N$ | Proven Optimal | ISP-CHI Initial (Gap) | Final + 2-Opt + Or-Opt (Gap) | Runtime |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `eil51` | 51 | 426 | 447 (+4.93%) | **437 (+2.58%)** | 17.19 ms |
| `berlin52` | 52 | 7,542 | 8,269 (+9.64%) | **7,848 (+4.06%)** | 17.97 ms |
| `st70` | 70 | 675 | 770 (+14.07%) | **688 (+1.93%)** | 28.84 ms |
| **Mean** | — | — | **+9.55%** | **+2.86%** | **21.33 ms** |

---

## Quick Start

### Python (Python 3.10+, Standard Library Only)
```bash
python3 isp_chi_solver.py
```

### Rust (Zero External Crates)
```bash
rustc -O isp_chi_solver.rs -o isp_chi_solver
./isp_chi_solver
```

---

## Citation

If you use this algorithm or code in your research, please cite:

```bibtex
@misc{bharadia2026ispchi,
  author       = {Pankaj Bharadia},
  title        = {Incremental Strict-Projection Convex Hull Insertion for the Euclidean Travelling Salesman Problem},
  year         = {2026},
  note         = {Assisted by Gemini, 8 Dec 2026. Contact: pankajbharadia@gmail.com}
}
```
