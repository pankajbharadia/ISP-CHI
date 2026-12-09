# ISP-CHI: Incremental Strict-Projection Convex Hull Insertion for the Euclidean TSP

A geometric construction and local-search heuristic framework for the 2D **Euclidean Travelling Salesperson Problem (ETSP)**, featuring implementations in **Python** and **Rust**.

## Overview

Classical Convex Hull Insertion (CHI) builds globally structured tours by expanding outward from the convex hull $\mathcal{H}(V)$, but requires $\mathcal{O}(N^3)$ pairwise detour checks across all active edges. Conversely, naive perpendicular-projection heuristics suffer from infinite-line projection artifacts, short-edge bias, and coordinate-collision bugs on degenerate datasets.

**ISP-CHI-ETSP** resolves these issues through four core mechanisms:
1. **Collision-Free Vertex Indexing:** All distance matrices, convex hull sorting, candidate lists, and tour permutations operate strictly over integer vertex indices (`0..N-1`) with deterministic tie-breaking, supporting multiset/duplicate coordinates and collinear point clouds.
2. **Strict Segment Clamping ($0 \le t \le 1$):** Orthogonal projections onto active edges $(u, v)$ are admitted only when the scalar projection parameter $t$ lies strictly within $[0, 1]$, with full-edge fallback when no orthogonal projection exists.
3. **Top-2 Candidate Filtering & Global Min-Detour Selection:** Each unvisited vertex tracks up to two closest edges by perpendicular distance and evaluates the exact triangle-inequality insertion detour $\Delta(p, u, v) = d(u, p) + d(p, v) - d(u, v)$. The global minimum $(p^*, e^*)$ across all remaining vertices is inserted at each step.
4. **Incremental Cache Updates & Post-Construction Polishing:** Splitting edge $(u, v)$ into $(u, p^*)$ and $(p^*, v)$ invalidates only $(u, v)$ and recomputes projections solely for the two child segments. The constructed tour is then refined via candidate-accelerated **$2$-Opt** and **Full Or-Opt** ($k \in \{1, 2, 3\}$ with forward and reversed chain orientations).

---

## Repository Contents

* **`isp_chi_solver.py`** — Standalone Python implementation with full Or-Opt ($k \in \{1, 2, 3\}$), collision-free index validation, and global min-detour selection.
* **`isp_chi_solver.rs`** — Zero-dependency Rust implementation optimized for high-throughput execution.
* **`isp_chi_tsp_paper.tex`** — Publication-ready IEEE/arXiv LaTeX manuscript detailing the mathematical formulation, pseudocode, complexity analysis, and experimental results.

---

## Quick Start

### Python
Requires Python 3.10+ (standard library only):
```bash
python3 isp_chi_solver.py
```

### Rust
Requires `rustc` or `cargo` (standard library only):
```bash
rustc -O isp_chi_solver.rs -o isp_chi_solver
./isp_chi_solver
```

### Compiling the arXiv Paper
Requires a standard LaTeX distribution (`pdflatex` with `IEEEtran`, `algorithm`, `algpseudocode`, and `booktabs`):
```bash
pdflatex isp_chi_tsp_paper.tex
pdflatex isp_chi_tsp_paper.tex
```

---

## Benchmark Summary

### 300-Node Uniform Euclidean Instances ($100 \times 100$ Grid, 3-Trial Mean)
| Strategy | Initial Tour | 2-Opt Swaps | Or-Opt Moves | Final Tour |
| :--- | :---: | :---: | :---: | :---: |
| Random Start | 16,030.49 | 1,195.3 | 28.0 | 1,407.08 |
| Nearest Neighbor | 1,583.95 | 77.3 | 26.3 | 1,364.26 |
| **ISP-CHI** | **1,634.03** | **82.0** | **16.0** | **1,384.61** |

### Standard TSPLIB95 Benchmarks (`EUC_2D`)
| Instance | Optimal | ISP-CHI (Gap) | Polished (Gap) | Runtime |
| :--- | :---: | :---: | :---: | :---: |
| `eil51` | 426 | 447 (+4.93%) | **437 (+2.58%)** | 17.19 ms |
| `berlin52` | 7,542 | 8,269 (+9.64%) | **7,848 (+4.06%)** | 17.97 ms |
| `st70` | 675 | 770 (+14.07%) | **688 (+1.93%)** | 28.84 ms |
| **Mean** | — | **+9.55%** | **+2.86%** | **21.33 ms** |

---

## Author & Citation

* **Author:** Pankaj Bharadia (`pankajbharadia@gmail.com`)
* **Manuscript:** *Incremental Strict-Projection Convex Hull Insertion with Global Min-Detour Selection and Full Or-Opt Refinement for the Euclidean Travelling Salesperson Problem* (`isp_chi_tsp_paper.tex`)
