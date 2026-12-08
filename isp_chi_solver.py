import math
import random
import sys
import time

sys.setrecursionlimit(10000)
Point = tuple[float, float]


def build_distance_matrix(points: list[Point]) -> list[list[float]]:
    """Pre-computes all pairwise Euclidean distances in O(N^2) once."""
    n = len(points)
    mat = [[0.0] * n for _ in range(n)]
    for i in range(n):
        xi, yi = points[i]
        row_i = mat[i]
        for j in range(i + 1, n):
            xj, yj = points[j]
            d = math.hypot(xj - xi, yj - yi)
            row_i[j] = d
            mat[j][i] = d
    return mat


def strict_segment_perp(p: Point, a: Point, b: Point) -> float | None:
    """Returns perpendicular distance ONLY if projection lands strictly on segment AB (0 <= t <= 1)."""
    dx, dy = b[0] - a[0], b[1] - a[1]
    len_sq = dx * dx + dy * dy
    if len_sq == 0.0:
        return math.hypot(p[0] - a[0], p[1] - a[1])

    t = ((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / len_sq
    if t < 0.0 or t > 1.0:
        return None

    return math.hypot(p[0] - (a[0] + t * dx), p[1] - (a[1] + t * dy))


def convex_hull_indices(points: list[Point]) -> list[int]:
    """Returns vertex indices of the outer Convex Hull in counter-clockwise order."""
    indexed_pts = sorted(enumerate(points), key=lambda item: (item[1][0], item[1][1]))
    if len(indexed_pts) <= 2:
        return [idx for idx, _ in indexed_pts]

    def cross(o: Point, a: Point, b: Point) -> float:
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower: list[tuple[int, Point]] = []
    for idx, p in indexed_pts:
        while len(lower) >= 2 and cross(lower[-2][1], lower[-1][1], p) <= 0:
            lower.pop()
        lower.append((idx, p))

    upper: list[tuple[int, Point]] = []
    for idx, p in reversed(indexed_pts):
        while len(upper) >= 2 and cross(upper[-2][1], upper[-1][1], p) <= 0:
            upper.pop()
        upper.append((idx, p))

    return [idx for idx, _ in lower[:-1] + upper[:-1]]


def get_top_2_edges(edge_dict: dict[int, float]) -> tuple[int, int]:
    """O(K) single-pass linear scan to find the 2 closest segment IDs."""
    min1_d = float("inf")
    min2_d = float("inf")
    id1 = -1
    id2 = -1

    for eid, d in edge_dict.items():
        if d < min1_d:
            min2_d = min1_d
            id2 = id1
            min1_d = d
            id1 = eid
        elif d < min2_d:
            min2_d = d
            id2 = eid

    return id1, id2


def solve_isp_chi(points: list[Point]) -> dict:
    t_start = time.perf_counter()
    dist_mat = build_distance_matrix(points)

    hull = convex_hull_indices(points)
    hull_set = set(hull)
    inner_dots = [i for i in range(len(points)) if i not in hull_set]

    active_edges: dict[int, tuple[int, int]] = {}
    perp_cache: dict[int, dict[int, float]] = {i: {} for i in inner_dots}

    next_edge_id = 0
    for k in range(len(hull)):
        u, v = hull[k], hull[(k + 1) % len(hull)]
        active_edges[next_edge_id] = (u, v)
        pu, pv = points[u], points[v]
        for p_idx in inner_dots:
            d = strict_segment_perp(points[p_idx], pu, pv)
            if d is not None:
                perp_cache[p_idx][next_edge_id] = d
        next_edge_id += 1

    def recursive_insert(remaining: list[int], edge_counter: int) -> None:
        if not remaining:
            return

        best_dot = -1
        best_edge_id = -1
        best_cost = float("inf")

        for p_idx in remaining:
            dot_edges = perp_cache[p_idx]
            if not dot_edges:
                continue

            row_p = dist_mat[p_idx]
            id1, id2 = get_top_2_edges(dot_edges)

            for eid in (id1, id2):
                if eid != -1:
                    u, v = active_edges[eid]
                    cost = row_p[u] + row_p[v] - dist_mat[u][v]
                    if cost < best_cost:
                        best_cost = cost
                        best_dot = p_idx
                        best_edge_id = eid

        if best_dot == -1:
            for p_idx in remaining:
                row_p = dist_mat[p_idx]
                for eid, (u, v) in active_edges.items():
                    cost = row_p[u] + row_p[v] - dist_mat[u][v]
                    if cost < best_cost:
                        best_cost = cost
                        best_dot = p_idx
                        best_edge_id = eid

        u, v = active_edges.pop(best_edge_id)
        id_up = edge_counter
        id_pv = edge_counter + 1
        active_edges[id_up] = (u, best_dot)
        active_edges[id_pv] = (best_dot, v)

        next_remaining = [idx for idx in remaining if idx != best_dot]
        del perp_cache[best_dot]

        pu, p_win, pv = points[u], points[best_dot], points[v]
        for p_idx in next_remaining:
            perp_cache[p_idx].pop(best_edge_id, None)
            pt = points[p_idx]
            d1 = strict_segment_perp(pt, pu, p_win)
            if d1 is not None:
                perp_cache[p_idx][id_up] = d1
            d2 = strict_segment_perp(pt, p_win, pv)
            if d2 is not None:
                perp_cache[p_idx][id_pv] = d2

        recursive_insert(next_remaining, edge_counter + 2)

    recursive_insert(inner_dots, next_edge_id)

    adj = {u: v for u, v in active_edges.values()}
    tour = [hull[0]]
    curr = adj[hull[0]]
    while curr != hull[0]:
        tour.append(curr)
        curr = adj[curr]

    t_init = time.perf_counter()
    n = len(tour)
    len_init = sum(dist_mat[tour[i]][tour[(i + 1) % n]] for i in range(n))

    # Matrix-Backed 2-Opt
    swaps = 0
    improved = True
    while improved:
        improved = False
        for i in range(n - 1):
            a = tour[i]
            b = tour[i + 1]
            dab = dist_mat[a][b]
            row_a = dist_mat[a]
            row_b = dist_mat[b]
            for j in range(i + 2, n):
                if i == 0 and j == n - 1:
                    continue
                c = tour[j]
                d = tour[(j + 1) % n]
                if row_a[c] + row_b[d] < dab + dist_mat[c][d] - 1e-9:
                    tour[i + 1 : j + 1] = reversed(tour[i + 1 : j + 1])
                    b = tour[i + 1]
                    dab = dist_mat[a][b]
                    row_b = dist_mat[b]
                    improved = True
                    swaps += 1

    t_2opt = time.perf_counter()
    len_2opt = sum(dist_mat[tour[i]][tour[(i + 1) % n]] for i in range(n))

    # Sweep Or-Opt (1-Point Relocation)
    relocs = 0
    improved = True
    while improved:
        improved = False
        i = 0
        while i < n:
            prev_idx = tour[(i - 1) % n]
            curr_idx = tour[i]
            next_idx = tour[(i + 1) % n]

            row_curr = dist_mat[curr_idx]
            removal_gain = row_curr[prev_idx] + row_curr[next_idx] - dist_mat[prev_idx][next_idx]

            best_delta = -1e-9
            best_j = -1

            for j in range(n):
                if j == i or (j + 1) % n == i:
                    continue
                e1 = tour[j]
                e2 = tour[(j + 1) % n]
                delta = (row_curr[e1] + row_curr[e2] - dist_mat[e1][e2]) - removal_gain
                if delta < best_delta:
                    best_delta = delta
                    best_j = j

            if best_j != -1:
                pt_idx = tour.pop(i)
                insert_idx = best_j if best_j < i else best_j - 1
                tour.insert(insert_idx + 1, pt_idx)
                improved = True
                relocs += 1
            else:
                i += 1

    t_oropt = time.perf_counter()
    len_final = sum(dist_mat[tour[i]][tour[(i + 1) % n]] for i in range(n))

    return {
        "route": [points[idx] for idx in tour] + [points[tour[0]]],
        "len_init": len_init,
        "len_2opt": len_2opt,
        "len_final": len_final,
        "time_init_ms": (t_init - t_start) * 1000,
        "time_2opt_ms": (t_2opt - t_init) * 1000,
        "time_oropt_ms": (t_oropt - t_2opt) * 1000,
        "swaps": swaps,
        "relocations": relocs,
    }


if __name__ == "__main__":
    random.seed(42)
    pts = [(random.uniform(0, 100), random.uniform(0, 100)) for _ in range(300)]
    res = solve_isp_chi(pts)
    print(f"1. ISP-CHI Initial: {res['len_init']:.2f} ({res['time_init_ms']:.1f} ms)")
    print(f"2. After 2-Opt:     {res['len_2opt']:.2f} ({res['time_2opt_ms']:.1f} ms, {res['swaps']} swaps)")
    print(f"3. After Or-Opt:    {res['len_final']:.2f} ({res['time_oropt_ms']:.1f} ms, {res['relocations']} relocs)")
