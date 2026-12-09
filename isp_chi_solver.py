import csv
from dataclasses import dataclass
from enum import Enum
import math
from pathlib import Path
import random
import statistics
import time
from typing import Sequence

EPS = 1e-9
TOL = 1e-7

Point = tuple[float, float]


class DistanceMetric(str, Enum):
    TSPLIB_EUC_2D = "TsplibEuc2d"
    EUCLIDEAN_FLOAT = "EuclideanFloat"


@dataclass(frozen=True)
class SearchConfig:
    candidate_k: int | None = 15
    enable_2opt: bool = True
    enable_or_opt: bool = True
    max_segment_len: int = 1
    allow_wrapping_or_opt: bool = False
    metric: DistanceMetric = DistanceMetric.TSPLIB_EUC_2D

    def __post_init__(self) -> None:
        if self.candidate_k is not None and self.candidate_k < 0:
            raise ValueError(f"candidate_k must be non-negative or None, got {self.candidate_k}.")
        if self.max_segment_len < 0:
            raise ValueError(
                f"max_segment_len must be non-negative, got {self.max_segment_len}."
            )

    @classmethod
    def fast(cls) -> "SearchConfig":
        return cls(
            candidate_k=15,
            enable_2opt=True,
            enable_or_opt=True,
            max_segment_len=1,
            allow_wrapping_or_opt=False,
            metric=DistanceMetric.TSPLIB_EUC_2D,
        )

    @classmethod
    def medium(cls) -> "SearchConfig":
        return cls(
            candidate_k=30,
            enable_2opt=True,
            enable_or_opt=True,
            max_segment_len=2,
            allow_wrapping_or_opt=False,
            metric=DistanceMetric.TSPLIB_EUC_2D,
        )

    @classmethod
    def strong(cls) -> "SearchConfig":
        return cls(
            candidate_k=30,
            enable_2opt=True,
            enable_or_opt=True,
            max_segment_len=3,
            allow_wrapping_or_opt=False,
            metric=DistanceMetric.TSPLIB_EUC_2D,
        )

    @classmethod
    def full_local(cls) -> "SearchConfig":
        return cls(
            candidate_k=None,
            enable_2opt=True,
            enable_or_opt=True,
            max_segment_len=3,
            allow_wrapping_or_opt=False,
            metric=DistanceMetric.TSPLIB_EUC_2D,
        )

    @classmethod
    def insertion_only(
        cls, metric: DistanceMetric = DistanceMetric.TSPLIB_EUC_2D
    ) -> "SearchConfig":
        return cls(
            candidate_k=None,
            enable_2opt=False,
            enable_or_opt=False,
            max_segment_len=0,
            allow_wrapping_or_opt=False,
            metric=metric,
        )

    @classmethod
    def two_opt_only(
        cls,
        candidate_k: int | None = None,
        metric: DistanceMetric = DistanceMetric.TSPLIB_EUC_2D,
    ) -> "SearchConfig":
        return cls(
            candidate_k=candidate_k,
            enable_2opt=True,
            enable_or_opt=False,
            max_segment_len=0,
            allow_wrapping_or_opt=False,
            metric=metric,
        )

    @classmethod
    def or_opt_only(
        cls,
        candidate_k: int | None = None,
        max_segment_len: int = 3,
        allow_wrapping_or_opt: bool = True,
        metric: DistanceMetric = DistanceMetric.TSPLIB_EUC_2D,
    ) -> "SearchConfig":
        return cls(
            candidate_k=candidate_k,
            enable_2opt=False,
            enable_or_opt=True,
            max_segment_len=max_segment_len,
            allow_wrapping_or_opt=allow_wrapping_or_opt,
            metric=metric,
        )

    @classmethod
    def combined_full(
        cls,
        max_segment_len: int = 3,
        allow_wrapping_or_opt: bool = True,
        metric: DistanceMetric = DistanceMetric.TSPLIB_EUC_2D,
    ) -> "SearchConfig":
        return cls(
            candidate_k=None,
            enable_2opt=True,
            enable_or_opt=True,
            max_segment_len=max_segment_len,
            allow_wrapping_or_opt=allow_wrapping_or_opt,
            metric=metric,
        )


@dataclass
class IspChiResult:
    route: list[Point]
    tour: list[int]
    len_init: float
    len_2opt: float
    len_final: float
    time_dist_ms: float
    time_init_ms: float
    time_cand_ms: float
    time_2opt_ms: float
    time_oropt_ms: float
    algorithm_runtime_ms: float
    total_runtime_ms: float
    swaps: int
    relocations: int
    two_opt_evaluations: int
    or_opt_evaluations: int


@dataclass
class BenchmarkRecord:
    """Per-run benchmark record; gap_percent is NaN when optimal_length <= 0."""

    instance: str
    algorithm: str
    dimension: int
    optimal_length: float
    initial_length: float
    final_length: float
    gap_percent: float
    algorithm_runtime_ms: float
    total_runtime_ms: float
    swaps: int
    relocations: int
    two_opt_evaluations: int
    or_opt_evaluations: int

    @classmethod
    def from_result(
        cls,
        instance: str,
        algorithm: str,
        optimal_length: float,
        res: IspChiResult,
    ) -> "BenchmarkRecord":
        gap_percent = (
            100.0 * (res.len_final - optimal_length) / optimal_length
            if optimal_length > 0.0
            else math.nan
        )
        return cls(
            instance=instance,
            algorithm=algorithm,
            dimension=len(res.tour),
            optimal_length=optimal_length,
            initial_length=res.len_init,
            final_length=res.len_final,
            gap_percent=gap_percent,
            algorithm_runtime_ms=res.algorithm_runtime_ms,
            total_runtime_ms=res.total_runtime_ms,
            swaps=res.swaps,
            relocations=res.relocations,
            two_opt_evaluations=res.two_opt_evaluations,
            or_opt_evaluations=res.or_opt_evaluations,
        )


@dataclass
class BenchmarkSummary:
    instance: str
    algorithm: str
    dimension: int
    runs: int
    optimal_length: float
    best_length: float
    mean_length: float
    std_dev_length: float
    best_gap_percent: float
    mean_gap_percent: float
    min_runtime_ms: float
    median_runtime_ms: float
    mean_runtime_ms: float
    std_dev_runtime_ms: float


@dataclass
class TsplibInstance:
    name: str
    tsp_type: str | None
    dimension: int
    edge_weight_type: str
    points: list[Point]
    optimal_length: float | None


def known_tsplib_optimum(name: str) -> float | None:
    return {
        "kroa100": 21282.0,
        "ch150": 6528.0,
        "pr76": 108159.0,
    }.get(name.strip().lower())


def load_optima_csv(path: str | Path) -> dict[str, float]:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Optima CSV not found: {p}")

    optima: dict[str, float] = {}
    with p.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.reader(fh)
        header_checked = False
        for line_idx, row in enumerate(reader, start=1):
            if not row or all(cell.strip() == "" for cell in row):
                continue
            first_cell = row[0].strip()
            if first_cell.startswith("#") or first_cell.startswith(";"):
                continue
            if not header_checked:
                header_checked = True
                if len(row) >= 2 and first_cell.lower() == "instance" and row[1].strip().lower() == "optimal_length":
                    continue
            if len(row) < 2:
                raise ValueError(f"Invalid optima CSV row {line_idx}: expected 2 columns.")
            inst = first_cell.lower()
            val = float(row[1].strip())
            if not math.isfinite(val) or val <= 0.0:
                raise ValueError(f"Invalid optimal value on row {line_idx}: {val}")
            optima[inst] = val
    return optima


def _split_tsplib_header(line: str) -> tuple[str, str] | None:
    if ":" in line:
        key, val = line.split(":", 1)
        return key.strip().upper(), val.strip()
    parts = line.split(None, 1)
    if len(parts) == 2:
        key_upper = parts[0].strip().upper()
        if key_upper in {"NAME", "TYPE", "COMMENT", "DIMENSION", "EDGE_WEIGHT_TYPE", "DISPLAY_DATA_TYPE"}:
            return key_upper, parts[1].strip()
    return None


def parse_tsplib_file(path: str | Path) -> TsplibInstance:
    p = Path(path)
    content = p.read_text(encoding="utf-8")

    name = p.stem
    tsp_type: str | None = None
    dimension: int | None = None
    edge_weight_type = ""
    coords: list[tuple[int, float, float]] = []
    in_coords = False

    for raw_line in content.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if line == "EOF":
            break
        if line == "NODE_COORD_SECTION":
            in_coords = True
            continue
        if in_coords:
            if line.endswith("SECTION"):
                break
            parts = line.split()
            if len(parts) != 3:
                raise ValueError(
                    f"Malformed coordinate line '{line}' in '{name}'; expected '<id> <x> <y>'."
                )
            node_id = int(parts[0])
            x = float(parts[1])
            y = float(parts[2])
            if not (math.isfinite(x) and math.isfinite(y)):
                raise ValueError(f"Non-finite coordinate for node {node_id} in '{name}'.")
            coords.append((node_id, x, y))
            continue

        parsed_hdr = _split_tsplib_header(line)
        if parsed_hdr is not None:
            k, v = parsed_hdr
            if k == "NAME":
                name = v
            elif k == "TYPE":
                tsp_type = v.upper()
            elif k == "DIMENSION":
                dimension = int(v)
            elif k == "EDGE_WEIGHT_TYPE":
                edge_weight_type = v.upper()

    if tsp_type is not None and tsp_type != "TSP":
        raise ValueError(f"Unsupported TSPLIB TYPE '{tsp_type}' for '{name}'; expected TSP.")

    if edge_weight_type != "EUC_2D":
        raise ValueError(
            f"Unsupported EDGE_WEIGHT_TYPE '{edge_weight_type}' for '{name}'; expected EUC_2D."
        )

    if not coords:
        raise ValueError(f"No coordinates found in TSPLIB file '{name}'.")

    if dimension is None:
        raise ValueError(f"Missing DIMENSION in TSPLIB file '{name}'.")
    if dimension < 3:
        raise ValueError(f"Invalid DIMENSION {dimension} (< 3) in '{name}'.")
    if len(coords) != dimension:
        raise ValueError(
            f"NODE_COORD_SECTION count ({len(coords)}) != DIMENSION ({dimension}) in '{name}'."
        )

    coords.sort(key=lambda item: item[0])
    seen_ids = [False] * (dimension + 1)
    points: list[Point] = []
    for node_id, x, y in coords:
        if node_id <= 0 or node_id > dimension:
            raise ValueError(
                f"Out-of-range node ID {node_id} in '{name}' (expected 1..={dimension})."
            )
        if seen_ids[node_id]:
            raise ValueError(f"Duplicate node ID {node_id} in '{name}'.")
        seen_ids[node_id] = True
        points.append((x, y))

    if not all(seen_ids[1:]):
        raise ValueError(f"Missing one or more node IDs in 1..={dimension} for '{name}'.")

    return TsplibInstance(
        name=name,
        tsp_type=tsp_type,
        dimension=dimension,
        edge_weight_type=edge_weight_type,
        points=points,
        optimal_length=known_tsplib_optimum(name),
    )


def edge_weight(a: Point, b: Point, metric: DistanceMetric) -> float:
    d = math.hypot(a[0] - b[0], a[1] - b[1])
    if metric == DistanceMetric.TSPLIB_EUC_2D:
        return math.floor(d + 0.5)
    return d


def build_distance_matrix(
    points: Sequence[Point], metric: DistanceMetric = DistanceMetric.TSPLIB_EUC_2D
) -> list[list[float]]:
    n = len(points)
    mat = [[0.0] * n for _ in range(n)]
    for i in range(n):
        row_i = mat[i]
        pi = points[i]
        for j in range(i + 1, n):
            w = edge_weight(pi, points[j], metric)
            row_i[j] = w
            mat[j][i] = w
    return mat


def validate_distance_matrix(dist: Sequence[Sequence[float]], n: int) -> None:
    if len(dist) != n:
        raise ValueError(f"Distance matrix row count {len(dist)} != {n}.")
    for i in range(n):
        if len(dist[i]) != n:
            raise ValueError(f"Distance matrix row {i} length {len(dist[i])} != {n}.")
        for j in range(n):
            d_ij = dist[i][j]
            d_ji = dist[j][i]
            if not (math.isfinite(d_ij) and math.isfinite(d_ji)):
                raise ValueError(f"Non-finite distance entry at ({i}, {j}).")
            if abs(d_ij - d_ji) > TOL:
                raise ValueError(
                    f"Asymmetric distance matrix at ({i}, {j}): {d_ij} vs {d_ji}."
                )


def _validate_tour_permutation(tour: Sequence[int], n: int) -> None:
    if len(tour) != n:
        raise ValueError(f"Tour length {len(tour)} != expected {n}.")
    seen = [False] * n
    for node in tour:
        if node < 0 or node >= n:
            raise ValueError(f"Out-of-range vertex index {node} in tour (expected 0..{n - 1}).")
        if seen[node]:
            raise ValueError(f"Duplicate vertex index {node} in tour.")
        seen[node] = True


def strict_segment_perp(p: Point, a: Point, b: Point) -> float | None:
    dx = b[0] - a[0]
    dy = b[1] - a[1]
    len_sq = dx * dx + dy * dy

    if len_sq <= EPS * EPS:
        return math.hypot(p[0] - a[0], p[1] - a[1])

    t = ((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / len_sq
    if t < 0.0 or t > 1.0:
        return None

    proj_x = a[0] + t * dx
    proj_y = a[1] + t * dy
    return math.hypot(p[0] - proj_x, p[1] - proj_y)


def convex_hull_indices(points: Sequence[Point]) -> list[int]:
    n = len(points)
    if n == 0:
        return []
    if n <= 2:
        return list(range(n))
    if all(pt == points[0] for pt in points):
        return [0]

    indexed = sorted(range(n), key=lambda idx: (points[idx][0], points[idx][1], idx))

    def cross(o: int, a: int, b: int) -> float:
        return (points[a][0] - points[o][0]) * (points[b][1] - points[o][1]) - (
            points[a][1] - points[o][1]
        ) * (points[b][0] - points[o][0])

    lower: list[int] = []
    for idx in indexed:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], idx) <= 0.0:
            lower.pop()
        lower.append(idx)

    upper: list[int] = []
    for idx in reversed(indexed):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], idx) <= 0.0:
            upper.pop()
        upper.append(idx)

    hull = lower[:-1] + upper[:-1]
    return hull if hull else [indexed[0]]


def _top_two_edges(edge_perp_pairs: list[tuple[int, float]]) -> tuple[int | None, int | None]:
    first_id: int | None = None
    second_id: int | None = None
    first_dist = math.inf
    second_dist = math.inf

    for edge_id, distance in edge_perp_pairs:
        if distance < first_dist - EPS or (
            abs(distance - first_dist) <= EPS
            and edge_id < (first_id if first_id is not None else math.inf)
        ):
            second_id = first_id
            second_dist = first_dist
            first_id = edge_id
            first_dist = distance
        elif distance < second_dist - EPS or (
            abs(distance - second_dist) <= EPS
            and edge_id < (second_id if second_id is not None else math.inf)
        ):
            second_id = edge_id
            second_dist = distance

    return first_id, second_id


def _is_better_candidate(
    detour: float,
    p: int,
    edge_id: int,
    best_cost: float,
    best_point: int | None,
    best_edge_id: int,
) -> bool:
    if detour < best_cost - EPS:
        return True
    if abs(detour - best_cost) <= EPS:
        best_p = best_point if best_point is not None else math.inf
        return (p, edge_id) < (best_p, best_edge_id)
    return False


def isp_chi_insertion(
    points: Sequence[Point],
    dist: Sequence[Sequence[float]],
    hull: Sequence[int],
) -> list[int]:
    n = len(points)
    if n == 0:
        return []

    in_hull = [False] * n
    for h in hull:
        in_hull[h] = True
    remaining = [i for i in range(n) if not in_hull[i]]

    edges: list[tuple[int, int] | None] = []
    active_edge_ids: list[int] = []
    active_edge_pos: list[int | None] = []

    def push_active_edge(u: int, v: int) -> int:
        edge_id = len(edges)
        edges.append((u, v))
        pos = len(active_edge_ids)
        active_edge_ids.append(edge_id)
        active_edge_pos.append(pos)
        return edge_id

    def remove_active_edge(edge_id: int) -> tuple[int, int]:
        edge_pair = edges[edge_id]
        pos = active_edge_pos[edge_id]
        if edge_pair is None or pos is None:
            raise RuntimeError(f"Edge {edge_id} is not active.")
        edges[edge_id] = None
        active_edge_pos[edge_id] = None

        last_id = active_edge_ids.pop()
        if pos < len(active_edge_ids):
            active_edge_ids[pos] = last_id
            active_edge_pos[last_id] = pos
        return edge_pair

    m = len(hull)
    for i in range(m):
        push_active_edge(hull[i], hull[(i + 1) % m])

    edge_candidates: list[list[tuple[int, float]]] = [[] for _ in range(n)]
    for edge_id in active_edge_ids:
        edge_pair = edges[edge_id]
        if edge_pair is not None:
            u, v = edge_pair
            a, b = points[u], points[v]
            for p in remaining:
                perp = strict_segment_perp(points[p], a, b)
                if perp is not None:
                    edge_candidates[p].append((edge_id, perp))

    while remaining:
        best_point: int | None = None
        best_rem_pos = 0
        best_edge_id = 10**18
        best_cost = math.inf

        for rem_pos, p in enumerate(remaining):
            candidates = edge_candidates[p]
            row_p = dist[p]

            if not candidates:
                eval_edges = active_edge_ids
            else:
                e1, e2 = _top_two_edges(candidates)
                eval_edges = sorted({e for e in (e1, e2) if e is not None})

            for edge_id in eval_edges:
                edge_pair = edges[edge_id]
                if edge_pair is None:
                    continue
                u, v = edge_pair
                detour = row_p[u] + row_p[v] - dist[u][v]
                if _is_better_candidate(
                    detour, p, edge_id, best_cost, best_point, best_edge_id
                ):
                    best_cost = detour
                    best_point = p
                    best_rem_pos = rem_pos
                    best_edge_id = edge_id

        if best_point is None:
            raise RuntimeError("No valid insertion candidate found.")

        u, v = remove_active_edge(best_edge_id)
        upper_id = push_active_edge(u, best_point)
        lower_id = push_active_edge(best_point, v)

        last_rem = remaining.pop()
        if best_rem_pos < len(remaining):
            remaining[best_rem_pos] = last_rem
        edge_candidates[best_point].clear()

        p_u = points[u]
        p_best = points[best_point]
        p_v = points[v]

        for p in remaining:
            cand = edge_candidates[p]
            cand[:] = [item for item in cand if item[0] != best_edge_id]

            perp_upper = strict_segment_perp(points[p], p_u, p_best)
            if perp_upper is not None:
                cand.append((upper_id, perp_upper))

            perp_lower = strict_segment_perp(points[p], p_best, p_v)
            if perp_lower is not None:
                cand.append((lower_id, perp_lower))

    successor = [0] * n
    for edge_pair in edges:
        if edge_pair is not None:
            successor[edge_pair[0]] = edge_pair[1]

    start = hull[0]
    tour = [start]
    curr = successor[start]
    while curr != start:
        tour.append(curr)
        curr = successor[curr]

    return tour


def tour_length(tour: Sequence[int], dist: Sequence[Sequence[float]]) -> float:
    n = len(tour)
    if n == 0:
        return 0.0
    return sum(dist[tour[i]][tour[(i + 1) % n]] for i in range(n))


def route_length(
    route: Sequence[Point], metric: DistanceMetric = DistanceMetric.TSPLIB_EUC_2D
) -> float:
    if len(route) < 2:
        return 0.0
    return sum(edge_weight(route[i], route[i + 1], metric) for i in range(len(route) - 1))


def build_neighbor_candidates(
    n: int, dist: Sequence[Sequence[float]], k: int
) -> list[list[int]]:
    if k <= 0 or n <= 1:
        return [[] for _ in range(n)]
    candidates: list[list[int]] = []
    for i in range(n):
        row = dist[i]
        neighbors = sorted((j for j in range(n) if j != i), key=lambda j: (row[j], j))
        candidates.append(neighbors[:k])
    return candidates


def two_opt(
    tour: list[int],
    dist: Sequence[Sequence[float]],
    neighbor_candidates: Sequence[Sequence[int]] | None = None,
    *,
    validate_matrix: bool = True,
) -> tuple[int, int]:
    n = len(tour)
    if n < 4:
        return 0, 0
    _validate_tour_permutation(tour, n)
    if validate_matrix:
        validate_distance_matrix(dist, n)

    swaps = 0
    evaluations = 0
    improved = True

    position = [0] * n
    for idx, node in enumerate(tour):
        position[node] = idx

    while improved:
        improved = False
        for i in range(n - 1):
            a = tour[i]
            b = tour[(i + 1) % n]
            removed_ab = dist[a][b]

            if neighbor_candidates is not None:
                cands = neighbor_candidates[a]
                cand_idx = 0
                while cand_idx < len(cands):
                    c = cands[cand_idx]
                    j = position[c]
                    if c == b or j <= i + 1 or (i == 0 and j == n - 1):
                        cand_idx += 1
                        continue

                    evaluations += 1
                    d = tour[(j + 1) % n]
                    delta = dist[a][c] + dist[b][d] - removed_ab - dist[c][d]
                    if delta < -EPS:
                        tour[i + 1 : j + 1] = reversed(tour[i + 1 : j + 1])
                        swaps += 1
                        improved = True
                        for idx in range(i + 1, j + 1):
                            position[tour[idx]] = idx
                        b = tour[i + 1]
                        removed_ab = dist[a][b]
                        # Restart candidate scan for updated edge (a, b)
                        cand_idx = 0
                    else:
                        cand_idx += 1
            else:
                j = i + 2
                while j < n:
                    if i == 0 and j == n - 1:
                        j += 1
                        continue
                    c = tour[j]
                    evaluations += 1
                    d = tour[(j + 1) % n]
                    delta = dist[a][c] + dist[b][d] - removed_ab - dist[c][d]
                    if delta < -EPS:
                        tour[i + 1 : j + 1] = reversed(tour[i + 1 : j + 1])
                        swaps += 1
                        improved = True
                        for idx in range(i + 1, j + 1):
                            position[tour[idx]] = idx
                        b = tour[i + 1]
                        removed_ab = dist[a][b]
                        j = i + 2
                    else:
                        j += 1

    return swaps, evaluations


def _or_opt_non_wrapping_pass(
    tour: list[int],
    dist: Sequence[Sequence[float]],
    neighbor_candidates: Sequence[Sequence[int]] | None,
    max_segment_len: int,
) -> tuple[int, int]:
    n = len(tour)
    if n < 4 or max_segment_len <= 0:
        return 0, 0

    relocations = 0
    evaluations = 0
    improved = True

    position = [0] * n
    for idx, node in enumerate(tour):
        position[node] = idx

    max_k = min(max_segment_len, n - 2)
    in_segment = [False] * n
    target_seen = [False] * n
    target_nodes: list[int] = []
    remaining_tour: list[int] = []

    while improved:
        improved = False

        for seg_len in range(1, max_k + 1):
            i = 0
            while i + seg_len <= n:
                for idx in range(i, i + seg_len):
                    in_segment[idx] = True

                seg_nodes = tour[i : i + seg_len]
                prev_idx = (i + n - 1) % n
                next_idx = (i + seg_len) % n
                prev_node = tour[prev_idx]
                next_node = tour[next_idx]

                first_node = seg_nodes[0]
                last_node = seg_nodes[-1]

                removal_gain = (
                    dist[prev_node][first_node]
                    + dist[last_node][next_node]
                    - dist[prev_node][next_node]
                )

                best_delta = -EPS
                best_target_after: int | None = None
                best_reverse = False

                target_seen = [False] * n
                target_nodes.clear()

                def consider_target(a: int) -> None:
                    j = position[a]
                    next_after_j = (j + 1) % n
                    if in_segment[j] or j == prev_idx or in_segment[next_after_j]:
                        return
                    if not target_seen[a]:
                        target_seen[a] = True
                        target_nodes.append(a)

                if neighbor_candidates is not None:
                    for endpoint in (first_node, last_node):
                        for nbr in neighbor_candidates[endpoint]:
                            consider_target(nbr)
                else:
                    for node in tour:
                        consider_target(node)

                for a in target_nodes:
                    j = position[a]
                    b = tour[(j + 1) % n]
                    removed_ab = dist[a][b]

                    evaluations += 1
                    ins_fwd = dist[a][first_node] + dist[last_node][b] - removed_ab
                    delta_fwd = ins_fwd - removal_gain
                    if delta_fwd < best_delta:
                        best_delta = delta_fwd
                        best_target_after = a
                        best_reverse = False

                    if seg_len >= 2:
                        evaluations += 1
                        ins_rev = dist[a][last_node] + dist[first_node][b] - removed_ab
                        delta_rev = ins_rev - removal_gain
                        if delta_rev < best_delta:
                            best_delta = delta_rev
                            best_target_after = a
                            best_reverse = True

                for idx in range(i, i + seg_len):
                    in_segment[idx] = False

                if best_target_after is not None:
                    chain = list(reversed(seg_nodes)) if best_reverse else list(seg_nodes)
                    remaining_tour.clear()
                    remaining_tour.extend(tour[:i])
                    remaining_tour.extend(tour[i + seg_len :])

                    rem_pos = {node: idx for idx, node in enumerate(remaining_tour)}
                    insert_pos = rem_pos[best_target_after] + 1
                    remaining_tour[insert_pos:insert_pos] = chain
                    tour[:] = remaining_tour

                    for idx, node in enumerate(tour):
                        position[node] = idx

                    relocations += 1
                    improved = True
                else:
                    i += 1

    return relocations, evaluations


def full_or_opt(
    tour: list[int],
    dist: Sequence[Sequence[float]],
    neighbor_candidates: Sequence[Sequence[int]] | None = None,
    max_segment_len: int = 3,
    allow_wrapping: bool = False,
    *,
    validate_matrix: bool = True,
) -> tuple[int, int]:
    if max_segment_len < 0:
        raise ValueError(f"max_segment_len must be non-negative, got {max_segment_len}.")
    n = len(tour)
    if n < 4 or max_segment_len == 0:
        return 0, 0
    _validate_tour_permutation(tour, n)
    if validate_matrix:
        validate_distance_matrix(dist, n)

    if not allow_wrapping:
        return _or_opt_non_wrapping_pass(tour, dist, neighbor_candidates, max_segment_len)

    total_relocations = 0
    total_evaluations = 0

    while True:
        pass_moves = 0
        for shift in range(n):
            if shift > 0:
                first = tour.pop(0)
                tour.append(first)
            moves, evals = _or_opt_non_wrapping_pass(
                tour, dist, neighbor_candidates, max_segment_len
            )
            pass_moves += moves
            total_evaluations += evals
        total_relocations += pass_moves
        if pass_moves == 0:
            break

    return total_relocations, total_evaluations


def validate_input(points: Sequence[Point], allow_duplicates: bool = True) -> None:
    if len(points) < 3:
        raise ValueError("ISP-CHI requires at least three points.")
    for idx, pt in enumerate(points):
        if len(pt) != 2 or not (math.isfinite(pt[0]) and math.isfinite(pt[1])):
            raise ValueError(f"Point {idx} has invalid or non-finite coordinates.")
    if not allow_duplicates and len(set(points)) != len(points):
        raise ValueError("Duplicate coordinates detected while allow_duplicates=False.")


def solve_isp_chi_with_config(
    points: Sequence[Point],
    allow_duplicates: bool = True,
    config: SearchConfig | None = None,
) -> IspChiResult:
    cfg = config if config is not None else SearchConfig.fast()
    t_start = time.perf_counter()
    validate_input(points, allow_duplicates=allow_duplicates)

    n = len(points)
    dist = build_distance_matrix(points, cfg.metric)
    validate_distance_matrix(dist, n)
    t_dist = time.perf_counter()

    hull = convex_hull_indices(points)
    tour = isp_chi_insertion(points, dist, hull)
    t_init = time.perf_counter()
    len_init = tour_length(tour, dist)

    candidates = (
        build_neighbor_candidates(n, dist, min(cfg.candidate_k, n - 1))
        if (cfg.enable_2opt or cfg.enable_or_opt) and cfg.candidate_k is not None
        else None
    )
    t_cand = time.perf_counter()

    if cfg.enable_2opt:
        swaps, two_opt_evaluations = two_opt(
            tour, dist, candidates, validate_matrix=False
        )
    else:
        swaps, two_opt_evaluations = 0, 0
    t_2opt = time.perf_counter()
    len_2opt = tour_length(tour, dist)

    if cfg.enable_or_opt:
        relocations, or_opt_evaluations = full_or_opt(
            tour,
            dist,
            candidates,
            max_segment_len=cfg.max_segment_len,
            allow_wrapping=cfg.allow_wrapping_or_opt,
            validate_matrix=False,
        )
    else:
        relocations, or_opt_evaluations = 0, 0
    t_final = time.perf_counter()
    len_final = tour_length(tour, dist)

    algorithm_runtime_ms = (t_final - t_start) * 1000.0

    _validate_tour_permutation(tour, n)

    if len_2opt > len_init + TOL or len_final > len_2opt + TOL:
        raise ValueError("Local search increased tour length beyond numerical tolerance.")

    route: list[Point] = [points[idx] for idx in tour]
    route.append(points[tour[0]])

    if len(route) != n + 1 or route[0] != route[-1]:
        raise ValueError("Route must have n+1 points and start/end at the same coordinate.")

    verified_route_len = route_length(route, cfg.metric)
    if abs(verified_route_len - len_final) > TOL:
        raise ValueError(
            f"Route length mismatch: route_length={verified_route_len} vs len_final={len_final}"
        )

    total_runtime_ms = (time.perf_counter() - t_start) * 1000.0

    return IspChiResult(
        route=route,
        tour=tour,
        len_init=len_init,
        len_2opt=len_2opt,
        len_final=len_final,
        time_dist_ms=(t_dist - t_start) * 1000.0,
        time_init_ms=(t_init - t_dist) * 1000.0,
        time_cand_ms=(t_cand - t_init) * 1000.0,
        time_2opt_ms=(t_2opt - t_cand) * 1000.0,
        time_oropt_ms=(t_final - t_2opt) * 1000.0,
        algorithm_runtime_ms=algorithm_runtime_ms,
        total_runtime_ms=total_runtime_ms,
        swaps=swaps,
        relocations=relocations,
        two_opt_evaluations=two_opt_evaluations,
        or_opt_evaluations=or_opt_evaluations,
    )


def solve_isp_chi(points: Sequence[Point], allow_duplicates: bool = True) -> IspChiResult:
    return solve_isp_chi_with_config(
        points, allow_duplicates=allow_duplicates, config=SearchConfig.fast()
    )


def run_benchmark_series(
    instance: TsplibInstance,
    algorithm_name: str,
    config: SearchConfig,
    runs: int,
) -> tuple[list[BenchmarkRecord], BenchmarkSummary]:
    run_count = max(1, runs)
    optimal_length = instance.optimal_length if instance.optimal_length is not None else 0.0
    records: list[BenchmarkRecord] = []

    for _ in range(run_count):
        res = solve_isp_chi_with_config(instance.points, allow_duplicates=False, config=config)
        records.append(
            BenchmarkRecord.from_result(instance.name, algorithm_name, optimal_length, res)
        )

    finals = [r.final_length for r in records]
    best_length = min(finals)
    mean_length = statistics.fmean(finals)
    std_dev_length = statistics.pstdev(finals)

    best_gap_percent = (
        100.0 * (best_length - optimal_length) / optimal_length if optimal_length > 0.0 else math.nan
    )
    mean_gap_percent = (
        100.0 * (mean_length - optimal_length) / optimal_length if optimal_length > 0.0 else math.nan
    )

    runtimes = sorted(r.algorithm_runtime_ms for r in records)
    min_runtime_ms = runtimes[0]
    median_runtime_ms = statistics.median(runtimes)
    mean_runtime_ms = statistics.fmean(runtimes)
    std_dev_runtime_ms = statistics.pstdev(runtimes)

    summary = BenchmarkSummary(
        instance=instance.name,
        algorithm=algorithm_name,
        dimension=len(instance.points),
        runs=run_count,
        optimal_length=optimal_length,
        best_length=best_length,
        mean_length=mean_length,
        std_dev_length=std_dev_length,
        best_gap_percent=best_gap_percent,
        mean_gap_percent=mean_gap_percent,
        min_runtime_ms=min_runtime_ms,
        median_runtime_ms=median_runtime_ms,
        mean_runtime_ms=mean_runtime_ms,
        std_dev_runtime_ms=std_dev_runtime_ms,
    )
    return records, summary


def write_records_csv(path: str | Path, records: Sequence[BenchmarkRecord]) -> None:
    """Write benchmark records to CSV; gap_percent is serialized as 'nan' when optimum is unknown."""
    p = Path(path)
    fieldnames = [
        "instance",
        "algorithm",
        "dimension",
        "optimal_length",
        "initial_length",
        "final_length",
        "gap_percent",
        "algorithm_runtime_ms",
        "total_runtime_ms",
        "swaps",
        "relocations",
        "two_opt_evaluations",
        "or_opt_evaluations",
    ]
    with p.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for r in records:
            writer.writerow(
                {
                    "instance": r.instance,
                    "algorithm": r.algorithm,
                    "dimension": r.dimension,
                    "optimal_length": f"{r.optimal_length:.2f}",
                    "initial_length": f"{r.initial_length:.2f}",
                    "final_length": f"{r.final_length:.2f}",
                    "gap_percent": "nan" if math.isnan(r.gap_percent) else f"{r.gap_percent:.4f}",
                    "algorithm_runtime_ms": f"{r.algorithm_runtime_ms:.4f}",
                    "total_runtime_ms": f"{r.total_runtime_ms:.4f}",
                    "swaps": r.swaps,
                    "relocations": r.relocations,
                    "two_opt_evaluations": r.two_opt_evaluations,
                    "or_opt_evaluations": r.or_opt_evaluations,
                }
            )


if __name__ == "__main__":
    rng = random.Random(42)
    pts: list[Point] = [(rng.uniform(0.0, 100.0), rng.uniform(0.0, 100.0)) for _ in range(300)]
    pts.append(pts[0])

    res = solve_isp_chi(pts, allow_duplicates=True)
    print(
        f"1. ISP-CHI Initial: {res.len_init:.2f} "
        f"(dist: {res.time_dist_ms:.2f} ms, init: {res.time_init_ms:.2f} ms)"
    )
    print(
        f"2. After 2-Opt:     {res.len_2opt:.2f} "
        f"(cand: {res.time_cand_ms:.2f} ms, 2opt: {res.time_2opt_ms:.2f} ms, "
        f"{res.swaps} swaps, {res.two_opt_evaluations} evals)"
    )
    print(
        f"3. After Or-Opt:    {res.len_final:.2f} "
        f"(oropt: {res.time_oropt_ms:.2f} ms, {res.relocations} relocations, "
        f"{res.or_opt_evaluations} evals)"
    )
