import math
import random
import time
from typing import Sequence

Point = tuple[float, float]
EPS = 1e-9
TOL = 1e-7


def build_distance_matrix(points: Sequence[Point]) -> list[list[float]]:
    """Precompute all pairwise Euclidean distances in O(n^2) using vertex indices."""
    n = len(points)
    mat = [[0.0] * n for _ in range(n)]

    for i in range(n):
        row_i = mat[i]
        pi = points[i]
        for j in range(i + 1, n):
            d = math.dist(pi, points[j])
            row_i[j] = d
            mat[j][i] = d

    return mat


def strict_segment_perp(p: Point, a: Point, b: Point) -> float | None:
    """
    Perpendicular distance from point p to segment AB, returning None if the
    orthogonal projection falls strictly outside [0, 1].
    """
    ax, ay = a
    bx, by = b
    px, py = p

    dx = bx - ax
    dy = by - ay
    length_sq = dx * dx + dy * dy

    if length_sq <= EPS * EPS:
        return math.dist(p, a)

    t = ((px - ax) * dx + (py - ay) * dy) / length_sq
    if t < 0.0 or t > 1.0:
        return None

    proj_x = ax + t * dx
    proj_y = ay + t * dy
    return math.hypot(px - proj_x, py - proj_y)


def convex_hull_indices(points: Sequence[Point]) -> list[int]:
    """
    Return counter-clockwise convex hull vertex indices using Monotone Chain.
    Tie-breaking by vertex index ensures deterministic, collision-free behavior
    even if duplicate coordinates exist.
    """
    n = len(points)
    if n <= 2:
        return list(range(n))

    indexed = sorted(
        range(n),
        key=lambda idx: (points[idx][0], points[idx][1], idx),
    )

    def cross(o_idx: int, a_idx: int, b_idx: int) -> float:
        ox, oy = points[o_idx]
        ax, ay = points[a_idx]
        bx, by = points[b_idx]
        return (ax - ox) * (by - oy) - (ay - oy) * (bx - ox)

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

    # Fallback for collinear point sets where hull has < 3 vertices
    if len(hull) < 3:
        hull_set = set(hull)
        for idx in indexed:
            if idx not in hull_set:
                hull.append(idx)
                hull_set.add(idx)
            if len(hull) == 3:
                break

    return hull


def top_two_edges(edge_distances: dict[int, float]) -> tuple[int, int]:
    """Return the two edge IDs with the smallest perpendicular distances."""
    first_id = -1
    second_id = -1
    first_dist = math.inf
    second_dist = math.inf

    for edge_id, distance in edge_distances.items():
        if distance < first_dist:
            second_id = first_id
            second_dist = first_dist
            first_id = edge_id
            first_dist = distance
        elif distance < second_dist:
            second_id = edge_id
            second_dist = distance

    return first_id, second_id


def build_initial_edges(hull: list[int]) -> tuple[dict[int, tuple[int, int]], int]:
    """Create directed edges around the initial convex hull."""
    edges: dict[int, tuple[int, int]] = {}
    m = len(hull)
    for edge_id in range(m):
        u = hull[edge_id]
        v = hull[(edge_id + 1) % m]
        edges[edge_id] = (u, v)
    return edges, m


def isp_chi_insertion(
    points: Sequence[Point],
    dist: list[list[float]],
    hull: list[int],
) -> list[int]:
    """
    ISP-CHI Insertion with Global Min-Detour Selection:
    At each iteration, evaluate the top-2 perpendicular-projection candidate
    edges (or all edges if no orthogonal projection exists) for every remaining
    vertex, and globally select the (point, edge) pair minimizing the exact
    insertion detour: d(u, p) + d(p, v) - d(u, v).
    """
    hull_set = set(hull)
    remaining = [i for i in range(len(points)) if i not in hull_set]

    edges, next_edge_id = build_initial_edges(hull)
    edge_candidates: dict[int, dict[int, float]] = {p: {} for p in remaining}

    for edge_id, (u, v) in edges.items():
        a = points[u]
        b = points[v]
        for p in remaining:
            perp = strict_segment_perp(points[p], a, b)
            if perp is not None:
                edge_candidates[p][edge_id] = perp

    while remaining:
        best_point = -1
        best_edge_id = -1
        best_cost = math.inf

        for p in remaining:
            candidates = edge_candidates[p]
            if not candidates:
                candidate_edge_ids = list(edges.keys())
            else:
                e1, e2 = top_two_edges(candidates)
                candidate_edge_ids = [e for e in (e1, e2) if e != -1]

            row_p = dist[p]
            for edge_id in candidate_edge_ids:
                u, v = edges[edge_id]
                detour = row_p[u] + row_p[v] - dist[u][v]
                if detour < best_cost:
                    best_cost = detour
                    best_point = p
                    best_edge_id = edge_id

        if best_point == -1:
            raise RuntimeError("No valid insertion candidate found.")

        u, v = edges.pop(best_edge_id)
        upper_id = next_edge_id
        lower_id = next_edge_id + 1
        next_edge_id += 2

        edges[upper_id] = (u, best_point)
        edges[lower_id] = (best_point, v)

        remaining.remove(best_point)
        edge_candidates.pop(best_point, None)

        p_u = points[u]
        p_best = points[best_point]
        p_v = points[v]

        for p in remaining:
            candidates = edge_candidates[p]
            candidates.pop(best_edge_id, None)

            perp_upper = strict_segment_perp(points[p], p_u, p_best)
            if perp_upper is not None:
                candidates[upper_id] = perp_upper

            perp_lower = strict_segment_perp(points[p], p_best, p_v)
            if perp_lower is not None:
                candidates[lower_id] = perp_lower

    successor = {u: v for u, v in edges.values()}
    start = hull[0]
    tour = [start]
    curr = successor[start]
    while curr != start:
        tour.append(curr)
        curr = successor[curr]

    return tour


def tour_length(tour: list[int], dist: list[list[float]]) -> float:
    """Compute total closed tour length."""
    n = len(tour)
    return sum(dist[tour[i]][tour[(i + 1) % n]] for i in range(n))


def build_neighbor_candidates(
    n: int,
    dist: list[list[float]],
    k: int = 15,
) -> list[list[int]]:
    """Precompute k nearest neighbor indices for each vertex index."""
    candidates: list[list[int]] = []
    for i in range(n):
        row = dist[i]
        neighbors = sorted(
            (j for j in range(n) if j != i),
            key=lambda j: (row[j], j),
        )
        candidates.append(neighbors[:k])
    return candidates


def two_opt(
    tour: list[int],
    dist: list[list[float]],
    neighbor_candidates: list[list[int]] | None = None,
) -> tuple[list[int], int]:
    """Index-based 2-Opt local search with candidate-list acceleration."""
    n = len(tour)
    swaps = 0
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

            if neighbor_candidates is None:
                js = range(i + 2, n)
            else:
                js = sorted(
                    position[c]
                    for c in neighbor_candidates[a]
                    if c != b and position[c] > i + 1
                )

            for j in js:
                if i == 0 and j == n - 1:
                    continue
                c = tour[j]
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

    return tour, swaps


def full_or_opt(
    tour: list[int],
    dist: list[list[float]],
    neighbor_candidates: list[list[int]] | None = None,
    max_segment_len: int = 3,
) -> tuple[list[int], int]:
    """
    Full Or-Opt local search relocating chains of length k in {1, 2, ..., max_segment_len}.
    Evaluates both forward and reversed chain orientations for k >= 2.
    """
    n = len(tour)
    if n < 4:
        return tour, 0

    relocations = 0
    improved = True
    position = [0] * n
    for idx, node in enumerate(tour):
        position[node] = idx

    while improved:
        improved = False

        for seg_len in range(1, min(max_segment_len, n - 2) + 1):
            i = 0
            while i < n:
                # Extract cyclic segment indices [i, i+1, ..., i+seg_len-1]
                seg_indices = [(i + offset) % n for offset in range(seg_len)]
                seg_nodes = [tour[idx] for idx in seg_indices]
                seg_set = set(seg_indices)

                prev_idx = (i - 1) % n
                next_idx = (i + seg_len) % n
                prev_node = tour[prev_idx]
                next_node = tour[next_idx]

                first_node = seg_nodes[0]
                last_node = seg_nodes[-1]

                # Internal chain cost cancels out when forward; track endpoints
                removal_gain = (
                    dist[prev_node][first_node]
                    + dist[last_node][next_node]
                    - dist[prev_node][next_node]
                )

                best_delta = -EPS
                best_target_after_node = -1
                best_reverse = False

                if neighbor_candidates is None:
                    target_nodes = [
                        tour[j] for j in range(n) if j not in seg_set and j != prev_idx
                    ]
                else:
                    cand_set = set()
                    for endpoint in (first_node, last_node):
                        for nbr in neighbor_candidates[endpoint]:
                            nbr_pos = position[nbr]
                            if nbr_pos not in seg_set and nbr_pos != prev_idx:
                                cand_set.add(nbr)
                    target_nodes = list(cand_set)

                for a in target_nodes:
                    j = position[a]
                    b = tour[(j + 1) % n]
                    removed_ab = dist[a][b]

                    # 1. Forward orientation: a -> first_node ... last_node -> b
                    ins_fwd = dist[a][first_node] + dist[last_node][b] - removed_ab
                    delta_fwd = ins_fwd - removal_gain
                    if delta_fwd < best_delta:
                        best_delta = delta_fwd
                        best_target_after_node = a
                        best_reverse = False

                    # 2. Reversed orientation (for seg_len >= 2): a -> last_node ... first_node -> b
                    if seg_len >= 2:
                        ins_rev = dist[a][last_node] + dist[first_node][b] - removed_ab
                        delta_rev = ins_rev - removal_gain
                        if delta_rev < best_delta:
                            best_delta = delta_rev
                            best_target_after_node = a
                            best_reverse = True

                if best_target_after_node != -1:
                    # Remove segment nodes cleanly by index
                    remaining_tour = [
                        tour[idx] for idx in range(n) if idx not in seg_set
                    ]
                    insert_pos = remaining_tour.index(best_target_after_node) + 1
                    moved_chain = list(reversed(seg_nodes)) if best_reverse else seg_nodes
                    tour[:] = (
                        remaining_tour[:insert_pos]
                        + moved_chain
                        + remaining_tour[insert_pos:]
                    )

                    for idx, node in enumerate(tour):
                        position[node] = idx

                    relocations += 1
                    improved = True
                else:
                    i += 1

    return tour, relocations


def validate_input(points: Sequence[Point], allow_duplicates: bool = True) -> None:
    """Validate coordinate dimensions and finiteness."""
    if len(points) < 3:
        raise ValueError("ISP-CHI requires at least three points.")

    for index, point in enumerate(points):
        if len(point) != 2:
            raise ValueError(f"Point {index} must have exactly two coordinates.")
        if not all(math.isfinite(value) for value in point):
            raise ValueError(f"Point {index} contains a non-finite coordinate.")

    if not allow_duplicates and len(set(points)) != len(points):
        raise ValueError("Duplicate coordinates detected while allow_duplicates=False.")


def validate_solution(
    points: Sequence[Point],
    result: dict,
    dist: list[list[float]],
    tour: list[int],
) -> bool:
    """Validate tour permutation integrity and monotonic improvement strictly via indices."""
    n = len(points)
    route = result["route"]

    if len(route) != n + 1:
        raise AssertionError(f"Route has {len(route)} entries; expected {n + 1}.")
    if route[0] != route[-1]:
        raise AssertionError("Route must begin and end at the same point.")
    if len(tour) != n or set(tour) != set(range(n)):
        raise AssertionError("Tour must be a valid permutation of 0..n-1.")

    actual_length = tour_length(tour, dist)
    if not math.isclose(actual_length, result["len_final"], rel_tol=1e-9, abs_tol=TOL):
        raise AssertionError(
            f"Reported final length {result['len_final']} != actual {actual_length}."
        )
    if result["len_2opt"] > result["len_init"] + TOL:
        raise AssertionError("2-Opt increased tour length.")
    if result["len_final"] > result["len_2opt"] + TOL:
        raise AssertionError("Full Or-Opt increased tour length.")

    return True


def solve_isp_chi(points: Sequence[Point], allow_duplicates: bool = True) -> dict:
    """
    Run ISP-CHI v5:
    1. Collision-free Monotone Chain Convex Hull
    2. Global Min-Detour Perpendicular-Filtered Insertion
    3. Candidate-accelerated 2-Opt
    4. Full Or-Opt (k in {1, 2, 3} with chain reversal)
    """
    start_time = time.perf_counter()
    validate_input(points, allow_duplicates=allow_duplicates)

    n = len(points)
    dist = build_distance_matrix(points)
    hull = convex_hull_indices(points)
    tour = isp_chi_insertion(points, dist, hull)

    t_init = time.perf_counter()
    len_init = tour_length(tour, dist)

    candidates = build_neighbor_candidates(n, dist, k=min(15, n - 1))

    tour, swaps = two_opt(tour, dist, candidates)
    t_2opt = time.perf_counter()
    len_2opt = tour_length(tour, dist)

    tour, relocations = full_or_opt(tour, dist, candidates, max_segment_len=3)
    t_final = time.perf_counter()
    len_final = tour_length(tour, dist)

    result = {
        "route": [points[idx] for idx in tour] + [points[tour[0]]],
        "tour": tour,
        "len_init": len_init,
        "len_2opt": len_2opt,
        "len_final": len_final,
        "time_init_ms": (t_init - start_time) * 1000.0,
        "time_2opt_ms": (t_2opt - t_init) * 1000.0,
        "time_oropt_ms": (t_final - t_2opt) * 1000.0,
        "swaps": swaps,
        "relocations": relocations,
    }

    validate_solution(points, result, dist, tour)
    return result


if __name__ == "__main__":
    random.seed(42)
    pts = [(random.uniform(0.0, 100.0), random.uniform(0.0, 100.0)) for _ in range(300)]
    # Inject a deliberate duplicate coordinate to verify collision-free execution
    pts.append(pts[0])

    res = solve_isp_chi(pts, allow_duplicates=True)
    print(f"1. ISP-CHI Initial: {res['len_init']:.2f} ({res['time_init_ms']:.1f} ms)")
    print(f"2. After 2-Opt:     {res['len_2opt']:.2f} ({res['time_2opt_ms']:.1f} ms, {res['swaps']} swaps)")
    print(f"3. After Or-Opt:    {res['len_final']:.2f} ({res['time_oropt_ms']:.1f} ms, {res['relocations']} relocations)")
