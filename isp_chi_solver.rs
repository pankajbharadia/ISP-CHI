use std::time::Instant;

const EPS: f64 = 1e-9;
const TOL: f64 = 1e-7;

pub type Point = (f64, f64);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DistanceMetric {
    /// Official TSPLIB EUC_2D rounded integer edge weight: floor(sqrt(dx^2 + dy^2) + 0.5)
    TsplibEuc2d,
    /// Continuous floating-point Euclidean distance
    EuclideanFloat,
}

#[derive(Debug, Clone, Copy)]
pub struct SearchConfig {
    /// Some(15) for ISP-CHI-Fast, Some(30) for ISP-CHI-Medium, None for ISP-CHI-Exact-Local
    pub candidate_k: Option<usize>,
    pub max_segment_len: usize,
    pub metric: DistanceMetric,
}

impl Default for SearchConfig {
    fn default() -> Self {
        Self {
            candidate_k: Some(15),
            max_segment_len: 3,
            metric: DistanceMetric::TsplibEuc2d,
        }
    }
}

#[derive(Debug, Clone)]
pub struct IspChiResult {
    pub route: Vec<Point>,
    pub tour: Vec<usize>,
    pub len_init: f64,
    pub len_2opt: f64,
    pub len_final: f64,
    pub time_dist_ms: f64,
    pub time_init_ms: f64,
    pub time_cand_ms: f64,
    pub time_2opt_ms: f64,
    pub time_oropt_ms: f64,
    pub swaps: usize,
    pub relocations: usize,
}

#[inline]
pub fn edge_weight(a: Point, b: Point, metric: DistanceMetric) -> f64 {
    let dx = a.0 - b.0;
    let dy = a.1 - b.1;
    let d = dx.hypot(dy);
    match metric {
        DistanceMetric::TsplibEuc2d => (d + 0.5).floor(),
        DistanceMetric::EuclideanFloat => d,
    }
}

/// Precompute pairwise distances in O(n^2) using vertex indices.
pub fn build_distance_matrix(points: &[Point], metric: DistanceMetric) -> Vec<Vec<f64>> {
    let n = points.len();
    let mut mat = vec![vec![0.0; n]; n];
    for i in 0..n {
        for j in (i + 1)..n {
            let w = edge_weight(points[i], points[j], metric);
            mat[i][j] = w;
            mat[j][i] = w;
        }
    }
    mat
}

/// Perpendicular distance from p to segment AB in floating point, returning None
/// if the orthogonal projection falls outside [0, 1].
#[inline]
pub fn strict_segment_perp(p: Point, a: Point, b: Point) -> Option<f64> {
    let dx = b.0 - a.0;
    let dy = b.1 - a.1;
    let len_sq = dx * dx + dy * dy;

    if len_sq <= EPS * EPS {
        return Some((p.0 - a.0).hypot(p.1 - a.1));
    }

    let t = ((p.0 - a.0) * dx + (p.1 - a.1) * dy) / len_sq;
    if !(0.0..=1.0).contains(&t) {
        return None;
    }

    let proj_x = a.0 + t * dx;
    let proj_y = a.1 + t * dy;
    Some((p.0 - proj_x).hypot(p.1 - proj_y))
}

/// Counter-clockwise convex hull indices via Monotone Chain.
/// Breaks ties by vertex index to prevent coordinate-collision issues.
/// Leaves collinear sets with their exact 2 hull vertices without artificial padding.
pub fn convex_hull_indices(points: &[Point]) -> Vec<usize> {
    let n = points.len();
    if n <= 2 {
        return (0..n).collect();
    }

    let mut indexed: Vec<usize> = (0..n).collect();
    indexed.sort_by(|&i, &j| {
        points[i]
            .0
            .total_cmp(&points[j].0)
            .then_with(|| points[i].1.total_cmp(&points[j].1))
            .then_with(|| i.cmp(&j))
    });

    let cross = |o: usize, a: usize, b: usize| -> f64 {
        (points[a].0 - points[o].0) * (points[b].1 - points[o].1)
            - (points[a].1 - points[o].1) * (points[b].0 - points[o].0)
    };

    let mut lower: Vec<usize> = Vec::with_capacity(n);
    for &idx in &indexed {
        while lower.len() >= 2 && cross(lower[lower.len() - 2], lower[lower.len() - 1], idx) <= 0.0 {
            lower.pop();
        }
        lower.push(idx);
    }

    let mut upper: Vec<usize> = Vec::with_capacity(n);
    for &idx in indexed.iter().rev() {
        while upper.len() >= 2 && cross(upper[upper.len() - 2], upper[upper.len() - 1], idx) <= 0.0 {
            upper.pop();
        }
        upper.push(idx);
    }

    lower.pop();
    upper.pop();
    lower.extend(upper);
    lower
}

#[inline]
fn top_two_edges(edge_perp_pairs: &[(usize, f64)]) -> (Option<usize>, Option<usize>) {
    let mut first_id = None;
    let mut second_id = None;
    let mut first_dist = f64::INFINITY;
    let mut second_dist = f64::INFINITY;

    for &(edge_id, distance) in edge_perp_pairs {
        if distance < first_dist - EPS
            || ((distance - first_dist).abs() <= EPS
                && edge_id < first_id.unwrap_or(usize::MAX))
        {
            second_id = first_id;
            second_dist = first_dist;
            first_id = Some(edge_id);
            first_dist = distance;
        } else if distance < second_dist - EPS
            || ((distance - second_dist).abs() <= EPS
                && edge_id < second_id.unwrap_or(usize::MAX))
        {
            second_id = Some(edge_id);
            second_dist = distance;
        }
    }

    (first_id, second_id)
}

#[inline]
fn is_better_candidate(
    detour: f64,
    p: usize,
    edge_id: usize,
    best_cost: f64,
    best_point: Option<usize>,
    best_edge_id: usize,
) -> bool {
    detour < best_cost - EPS
        || ((detour - best_cost).abs() <= EPS
            && (p, edge_id) < (best_point.unwrap_or(usize::MAX), best_edge_id))
}

/// ISP-CHI Insertion with deterministic Global Min-Detour Selection across all remaining vertices.
pub fn isp_chi_insertion(points: &[Point], dist: &[Vec<f64>], hull: &[usize]) -> Vec<usize> {
    let n = points.len();
    let mut in_hull = vec![false; n];
    for &h in hull {
        in_hull[h] = true;
    }
    let mut remaining: Vec<usize> = (0..n).filter(|&i| !in_hull[i]).collect();

    // Indexed edge table: edges[edge_id] = Some((u, v)) when active
    let mut edges: Vec<Option<(usize, usize)>> = Vec::with_capacity(2 * n);
    let m = hull.len();
    for i in 0..m {
        edges.push(Some((hull[i], hull[(i + 1) % m])));
    }

    let mut edge_candidates: Vec<Vec<(usize, f64)>> = vec![Vec::new(); n];
    for (edge_id, edge_opt) in edges.iter().enumerate() {
        if let Some((u, v)) = *edge_opt {
            let a = points[u];
            let b = points[v];
            for &p in &remaining {
                if let Some(perp) = strict_segment_perp(points[p], a, b) {
                    edge_candidates[p].push((edge_id, perp));
                }
            }
        }
    }

    while !remaining.is_empty() {
        let mut active_edge_ids: Vec<usize> = edges
            .iter()
            .enumerate()
            .filter_map(|(id, e)| e.map(|_| id))
            .collect();
        active_edge_ids.sort_unstable();

        let mut best_point: Option<usize> = None;
        let mut best_rem_pos: usize = 0;
        let mut best_edge_id: usize = usize::MAX;
        let mut best_cost = f64::INFINITY;

        for (rem_pos, &p) in remaining.iter().enumerate() {
            let candidates = &edge_candidates[p];
            let row_p = &dist[p];

            if candidates.is_empty() {
                for &edge_id in &active_edge_ids {
                    if let Some((u, v)) = edges[edge_id] {
                        let detour = row_p[u] + row_p[v] - dist[u][v];
                        if is_better_candidate(
                            detour,
                            p,
                            edge_id,
                            best_cost,
                            best_point,
                            best_edge_id,
                        ) {
                            best_cost = detour;
                            best_point = Some(p);
                            best_rem_pos = rem_pos;
                            best_edge_id = edge_id;
                        }
                    }
                }
            } else {
                let (e1, e2) = top_two_edges(candidates);
                let mut eval_edges: Vec<usize> = [e1, e2].into_iter().flatten().collect();
                eval_edges.sort_unstable();
                eval_edges.dedup();

                for edge_id in eval_edges {
                    if let Some((u, v)) = edges[edge_id] {
                        let detour = row_p[u] + row_p[v] - dist[u][v];
                        if is_better_candidate(
                            detour,
                            p,
                            edge_id,
                            best_cost,
                            best_point,
                            best_edge_id,
                        ) {
                            best_cost = detour;
                            best_point = Some(p);
                            best_rem_pos = rem_pos;
                            best_edge_id = edge_id;
                        }
                    }
                }
            }
        }

        let p_star = best_point.expect("No valid insertion candidate found");
        let (u, v) = edges[best_edge_id].take().expect("Edge ID missing");

        let upper_id = edges.len();
        edges.push(Some((u, p_star)));
        let lower_id = edges.len();
        edges.push(Some((p_star, v)));

        remaining.swap_remove(best_rem_pos);
        edge_candidates[p_star].clear();

        let p_u = points[u];
        let p_best = points[p_star];
        let p_v = points[v];

        for &p in &remaining {
            let cand = &mut edge_candidates[p];
            cand.retain(|&(eid, _)| eid != best_edge_id);

            if let Some(perp_upper) = strict_segment_perp(points[p], p_u, p_best) {
                cand.push((upper_id, perp_upper));
            }
            if let Some(perp_lower) = strict_segment_perp(points[p], p_best, p_v) {
                cand.push((lower_id, perp_lower));
            }
        }
    }

    let mut successor = vec![0usize; n];
    for edge in edges.into_iter().flatten() {
        successor[edge.0] = edge.1;
    }

    let start = hull[0];
    let mut tour = Vec::with_capacity(n);
    tour.push(start);
    let mut curr = successor[start];
    while curr != start {
        tour.push(curr);
        curr = successor[curr];
    }

    tour
}

#[inline]
pub fn tour_length(tour: &[usize], dist: &[Vec<f64>]) -> f64 {
    let n = tour.len();
    (0..n).map(|i| dist[tour[i]][tour[(i + 1) % n]]).sum()
}

/// Independently computes closed route length directly from coordinates and edge metric.
pub fn route_length(route: &[Point], metric: DistanceMetric) -> f64 {
    if route.len() < 2 {
        return 0.0;
    }
    (0..(route.len() - 1))
        .map(|i| edge_weight(route[i], route[i + 1], metric))
        .sum()
}

pub fn build_neighbor_candidates(n: usize, dist: &[Vec<f64>], k: usize) -> Vec<Vec<usize>> {
    let mut candidates = Vec::with_capacity(n);
    for i in 0..n {
        let mut neighbors: Vec<usize> = (0..n).filter(|&j| j != i).collect();
        neighbors.sort_by(|&a, &b| dist[i][a].total_cmp(&dist[i][b]).then_with(|| a.cmp(&b)));
        neighbors.truncate(k);
        candidates.push(neighbors);
    }
    candidates
}

/// 2-Opt local search storing candidate vertex IDs and looking up live positions after swaps.
pub fn two_opt(
    tour: &mut [usize],
    dist: &[Vec<f64>],
    neighbor_candidates: Option<&[Vec<usize>]>,
) -> usize {
    let n = tour.len();
    if n < 4 {
        return 0;
    }

    let mut swaps = 0;
    let mut improved = true;

    let mut position = vec![0usize; n];
    for (idx, &node) in tour.iter().enumerate() {
        position[node] = idx;
    }

    while improved {
        improved = false;
        for i in 0..(n - 1) {
            let a = tour[i];
            let mut b = tour[(i + 1) % n];
            let mut removed_ab = dist[a][b];

            let candidate_nodes: Vec<usize> = match neighbor_candidates {
                Some(cands) => cands[a].clone(),
                None => tour[(i + 2)..n].to_vec(),
            };

            for c in candidate_nodes {
                let j = position[c];
                if c == b || j <= i + 1 {
                    continue;
                }
                if i == 0 && j == n - 1 {
                    continue;
                }

                let d = tour[(j + 1) % n];
                let delta = dist[a][c] + dist[b][d] - removed_ab - dist[c][d];
                if delta < -EPS {
                    tour[(i + 1)..=j].reverse();
                    swaps += 1;
                    improved = true;
                    for idx in (i + 1)..=j {
                        position[tour[idx]] = idx;
                    }
                    b = tour[i + 1];
                    removed_ab = dist[a][b];
                }
            }
        }
    }

    swaps
}

/// Full Or-Opt relocating non-wrapping chains of length k in 1..=max_segment_len
/// with forward and reversed orientations. Excludes target edges adjacent to or
/// reconnecting the segment to its original position.
pub fn full_or_opt(
    tour: &mut Vec<usize>,
    dist: &[Vec<f64>],
    neighbor_candidates: Option<&[Vec<usize>]>,
    max_segment_len: usize,
) -> usize {
    let n = tour.len();
    if n < 4 {
        return 0;
    }

    let mut relocations = 0;
    let mut improved = true;

    let mut position = vec![0usize; n];
    for (idx, &node) in tour.iter().enumerate() {
        position[node] = idx;
    }

    let max_k = max_segment_len.min(n - 2);
    let mut in_segment = vec![false; n];
    let mut target_seen = vec![false; n];

    while improved {
        improved = false;

        for seg_len in 1..=max_k {
            let mut i = 0;
            while i + seg_len <= n {
                in_segment.fill(false);
                for idx in i..(i + seg_len) {
                    in_segment[idx] = true;
                }

                let seg_nodes = &tour[i..(i + seg_len)];
                let prev_idx = (i + n - 1) % n;
                let next_idx = (i + seg_len) % n;
                let prev_node = tour[prev_idx];
                let next_node = tour[next_idx];

                let first_node = seg_nodes[0];
                let last_node = seg_nodes[seg_len - 1];

                let removal_gain = dist[prev_node][first_node]
                    + dist[last_node][next_node]
                    - dist[prev_node][next_node];

                let mut best_delta = -EPS;
                let mut best_target_after: Option<usize> = None;
                let mut best_reverse = false;

                target_seen.fill(false);
                let mut target_nodes: Vec<usize> = Vec::new();

                let consider_target = |a: usize,
                                       target_seen: &mut [bool],
                                       target_nodes: &mut Vec<usize>| {
                    let j = position[a];
                    let next_after_j = (j + 1) % n;
                    // Reject targets inside segment, at prev_idx (no-op / reattaches to prev_node),
                    // or where inserting right after a (before next_after_j) is adjacent to segment.
                    if in_segment[j] || j == prev_idx || in_segment[next_after_j] {
                        return;
                    }
                    if !target_seen[a] {
                        target_seen[a] = true;
                        target_nodes.push(a);
                    }
                };

                match neighbor_candidates {
                    Some(cands) => {
                        for &endpoint in &[first_node, last_node] {
                            for &nbr in &cands[endpoint] {
                                consider_target(nbr, &mut target_seen, &mut target_nodes);
                            }
                        }
                    }
                    None => {
                        for &node in tour.iter() {
                            consider_target(node, &mut target_seen, &mut target_nodes);
                        }
                    }
                }

                for a in target_nodes {
                    let j = position[a];
                    let b = tour[(j + 1) % n];
                    let removed_ab = dist[a][b];

                    // Forward orientation: a -> first_node ... last_node -> b
                    let ins_fwd = dist[a][first_node] + dist[last_node][b] - removed_ab;
                    let delta_fwd = ins_fwd - removal_gain;
                    if delta_fwd < best_delta {
                        best_delta = delta_fwd;
                        best_target_after = Some(a);
                        best_reverse = false;
                    }

                    // Reversed orientation (seg_len >= 2): a -> last_node ... first_node -> b
                    if seg_len >= 2 {
                        let ins_rev = dist[a][last_node] + dist[first_node][b] - removed_ab;
                        let delta_rev = ins_rev - removal_gain;
                        if delta_rev < best_delta {
                            best_delta = delta_rev;
                            best_target_after = Some(a);
                            best_reverse = true;
                        }
                    }
                }

                if let Some(target_node) = best_target_after {
                    let mut chain: Vec<usize> = seg_nodes.to_vec();
                    if best_reverse {
                        chain.reverse();
                    }

                    // Remove non-wrapping slice i..(i + seg_len)
                    let mut remaining_tour: Vec<usize> = Vec::with_capacity(n);
                    remaining_tour.extend_from_slice(&tour[..i]);
                    remaining_tour.extend_from_slice(&tour[(i + seg_len)..]);

                    let insert_pos = remaining_tour
                        .iter()
                        .position(|&x| x == target_node)
                        .expect("Target node missing")
                        + 1;

                    remaining_tour.splice(insert_pos..insert_pos, chain);
                    *tour = remaining_tour;

                    for (idx, &node) in tour.iter().enumerate() {
                        position[node] = idx;
                    }

                    relocations += 1;
                    improved = true;
                } else {
                    i += 1;
                }
            }
        }
    }

    relocations
}

pub fn validate_input(points: &[Point], allow_duplicates: bool) -> Result<(), String> {
    if points.len() < 3 {
        return Err("ISP-CHI requires at least three points.".into());
    }
    for (idx, &(x, y)) in points.iter().enumerate() {
        if !x.is_finite() || !y.is_finite() {
            return Err(format!("Point {} contains a non-finite coordinate.", idx));
        }
    }
    if !allow_duplicates {
        for i in 0..points.len() {
            for j in (i + 1)..points.len() {
                if points[i] == points[j] {
                    return Err("Duplicate coordinates detected while allow_duplicates=false.".into());
                }
            }
        }
    }
    Ok(())
}

pub fn solve_isp_chi_with_config(
    points: &[Point],
    allow_duplicates: bool,
    config: SearchConfig,
) -> Result<IspChiResult, String> {
    let t_start = Instant::now();
    validate_input(points, allow_duplicates)?;

    let n = points.len();
    let dist = build_distance_matrix(points, config.metric);
    let t_dist = Instant::now();

    let hull = convex_hull_indices(points);
    let mut tour = isp_chi_insertion(points, &dist, &hull);
    let t_init = Instant::now();
    let len_init = tour_length(&tour, &dist);

    let candidate_storage = config
        .candidate_k
        .map(|k| build_neighbor_candidates(n, &dist, k.min(n - 1)));
    let candidate_slice = candidate_storage.as_deref();
    let t_cand = Instant::now();

    let swaps = two_opt(&mut tour, &dist, candidate_slice);
    let t_2opt = Instant::now();
    let len_2opt = tour_length(&tour, &dist);

    let relocations = full_or_opt(&mut tour, &dist, candidate_slice, config.max_segment_len);
    let t_final = Instant::now();
    let len_final = tour_length(&tour, &dist);

    let mut visited = vec![false; n];
    for &v in &tour {
        if v >= n || visited[v] {
            return Err("Tour is not a valid permutation of 0..n-1.".into());
        }
        visited[v] = true;
    }
    if len_2opt > len_init + TOL || len_final > len_2opt + TOL {
        return Err("Local search increased tour length beyond numerical tolerance.".into());
    }

    let mut route = Vec::with_capacity(n + 1);
    for &idx in &tour {
        route.push(points[idx]);
    }
    route.push(points[tour[0]]);

    let verified_route_len = route_length(&route, config.metric);
    if (verified_route_len - len_final).abs() > TOL {
        return Err(format!(
            "Route length mismatch: route_length={verified_route_len} vs len_final={len_final}"
        ));
    }

    Ok(IspChiResult {
        route,
        tour,
        len_init,
        len_2opt,
        len_final,
        time_dist_ms: (t_dist - t_start).as_secs_f64() * 1000.0,
        time_init_ms: (t_init - t_dist).as_secs_f64() * 1000.0,
        time_cand_ms: (t_cand - t_init).as_secs_f64() * 1000.0,
        time_2opt_ms: (t_2opt - t_cand).as_secs_f64() * 1000.0,
        time_oropt_ms: (t_final - t_2opt).as_secs_f64() * 1000.0,
        swaps,
        relocations,
    })
}

pub fn solve_isp_chi(points: &[Point], allow_duplicates: bool) -> Result<IspChiResult, String> {
    solve_isp_chi_with_config(points, allow_duplicates, SearchConfig::default())
}

fn main() {
    let mut seed: u64 = 42;
    let mut next_f64 = || -> f64 {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        ((seed >> 11) as f64) / ((1u64 << 53) as f64) * 100.0
    };

    let mut points: Vec<Point> = (0..300).map(|_| (next_f64(), next_f64())).collect();
    points.push(points[0]);

    let res = solve_isp_chi(&points, true).expect("ISP-CHI solver failed");
    println!(
        "1. ISP-CHI Initial: {:.2} (dist: {:.2} ms, init: {:.2} ms)",
        res.len_init, res.time_dist_ms, res.time_init_ms
    );
    println!(
        "2. After 2-Opt:     {:.2} (cand: {:.2} ms, 2opt: {:.2} ms, {} swaps)",
        res.len_2opt, res.time_cand_ms, res.time_2opt_ms, res.swaps
    );
    println!(
        "3. After Or-Opt:    {:.2} (oropt: {:.2} ms, {} relocations)",
        res.len_final, res.time_oropt_ms, res.relocations
    );
}
