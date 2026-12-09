use std::collections::{HashMap, HashSet};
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
    /// Some(15) for V5-F, Some(30) for V5-M, None for V5-X (all vertices)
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
    pub time_init_ms: f64,
    pub time_2opt_ms: f64,
    pub time_oropt_ms: f64,
    pub swaps: usize,
    pub relocations: usize,
}

#[inline]
fn edge_weight(a: Point, b: Point, metric: DistanceMetric) -> f64 {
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
fn top_two_edges(edge_distances: &HashMap<usize, f64>) -> (Option<usize>, Option<usize>) {
    let mut first_id = None;
    let mut second_id = None;
    let mut first_dist = f64::INFINITY;
    let mut second_dist = f64::INFINITY;

    for (&edge_id, &distance) in edge_distances {
        if distance < first_dist {
            second_id = first_id;
            second_dist = first_dist;
            first_id = Some(edge_id);
            first_dist = distance;
        } else if distance < second_dist {
            second_id = Some(edge_id);
            second_dist = distance;
        }
    }

    (first_id, second_id)
}

/// ISP-CHI Insertion with Global Min-Detour Selection across all remaining vertices.
pub fn isp_chi_insertion(points: &[Point], dist: &[Vec<f64>], hull: &[usize]) -> Vec<usize> {
    let n = points.len();
    let hull_set: HashSet<usize> = hull.iter().copied().collect();
    let mut remaining: Vec<usize> = (0..n).filter(|i| !hull_set.contains(i)).collect();

    let mut edges: HashMap<usize, (usize, usize)> = HashMap::with_capacity(2 * n);
    let m = hull.len();
    for i in 0..m {
        edges.insert(i, (hull[i], hull[(i + 1) % m]));
    }
    let mut next_edge_id = m;

    let mut edge_candidates: Vec<HashMap<usize, f64>> = vec![HashMap::new(); n];
    for (&edge_id, &(u, v)) in &edges {
        let a = points[u];
        let b = points[v];
        for &p in &remaining {
            if let Some(perp) = strict_segment_perp(points[p], a, b) {
                edge_candidates[p].insert(edge_id, perp);
            }
        }
    }

    while !remaining.is_empty() {
        let mut best_point: Option<usize> = None;
        let mut best_rem_pos: usize = 0;
        let mut best_edge_id: usize = 0;
        let mut best_cost = f64::INFINITY;

        for (rem_pos, &p) in remaining.iter().enumerate() {
            let candidates = &edge_candidates[p];
            let row_p = &dist[p];

            if candidates.is_empty() {
                for (&edge_id, &(u, v)) in &edges {
                    let detour = row_p[u] + row_p[v] - dist[u][v];
                    if detour < best_cost {
                        best_cost = detour;
                        best_point = Some(p);
                        best_rem_pos = rem_pos;
                        best_edge_id = edge_id;
                    }
                }
            } else {
                let (e1, e2) = top_two_edges(candidates);
                for edge_opt in [e1, e2] {
                    if let Some(edge_id) = edge_opt {
                        let (u, v) = edges[&edge_id];
                        let detour = row_p[u] + row_p[v] - dist[u][v];
                        if detour < best_cost {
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
        let (u, v) = edges.remove(&best_edge_id).expect("Edge ID missing");

        let upper_id = next_edge_id;
        let lower_id = next_edge_id + 1;
        next_edge_id += 2;

        edges.insert(upper_id, (u, p_star));
        edges.insert(lower_id, (p_star, v));

        remaining.swap_remove(best_rem_pos);
        edge_candidates[p_star].clear();

        let p_u = points[u];
        let p_best = points[p_star];
        let p_v = points[v];

        for &p in &remaining {
            let cand = &mut edge_candidates[p];
            cand.remove(&best_edge_id);

            if let Some(perp_upper) = strict_segment_perp(points[p], p_u, p_best) {
                cand.insert(upper_id, perp_upper);
            }
            if let Some(perp_lower) = strict_segment_perp(points[p], p_best, p_v) {
                cand.insert(lower_id, perp_lower);
            }
        }
    }

    let mut successor = vec![0usize; n];
    for &(u, v) in edges.values() {
        successor[u] = v;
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

/// 2-Opt local search. When `neighbor_candidates` is `None`, tests all non-adjacent edges.
pub fn two_opt(
    tour: &mut [usize],
    dist: &[Vec<f64>],
    neighbor_candidates: Option<&[Vec<usize>]>,
) -> usize {
    let n = tour.len();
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

            let mut js: Vec<usize> = match neighbor_candidates {
                Some(cands) => cands[a]
                    .iter()
                    .filter_map(|&c| {
                        let pos = position[c];
                        if c != b && pos > i + 1 {
                            Some(pos)
                        } else {
                            None
                        }
                    })
                    .collect(),
                None => ((i + 2)..n).collect(),
            };
            js.sort_unstable();

            for j in js {
                if i == 0 && j == n - 1 {
                    continue;
                }
                let c = tour[j];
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

/// Full Or-Opt relocating chains of length k in 1..=max_segment_len with forward and reversed
/// orientations. When `neighbor_candidates` is `None`, evaluates all valid target edges.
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

    while improved {
        improved = false;

        for seg_len in 1..=max_k {
            let mut i = 0;
            while i < n {
                in_segment.fill(false);
                let mut seg_nodes = Vec::with_capacity(seg_len);
                for offset in 0..seg_len {
                    let idx = (i + offset) % n;
                    in_segment[idx] = true;
                    seg_nodes.push(tour[idx]);
                }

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

                let mut target_nodes: Vec<usize> = Vec::new();
                let mut seen_targets = HashSet::new();

                match neighbor_candidates {
                    Some(cands) => {
                        for &endpoint in &[first_node, last_node] {
                            for &nbr in &cands[endpoint] {
                                let nbr_pos = position[nbr];
                                if !in_segment[nbr_pos]
                                    && nbr_pos != prev_idx
                                    && seen_targets.insert(nbr)
                                {
                                    target_nodes.push(nbr);
                                }
                            }
                        }
                    }
                    None => {
                        for (pos, &node) in tour.iter().enumerate() {
                            if !in_segment[pos] && pos != prev_idx {
                                target_nodes.push(node);
                            }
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
                    let mut remaining_tour = Vec::with_capacity(n);
                    for (idx, &node) in tour.iter().enumerate() {
                        if !in_segment[idx] {
                            remaining_tour.push(node);
                        }
                    }

                    let insert_pos = remaining_tour
                        .iter()
                        .position(|&x| x == target_node)
                        .expect("Target node missing")
                        + 1;

                    if best_reverse {
                        seg_nodes.reverse();
                    }

                    remaining_tour.splice(insert_pos..insert_pos, seg_nodes);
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
    let start_time = Instant::now();
    validate_input(points, allow_duplicates)?;

    let n = points.len();
    let dist = build_distance_matrix(points, config.metric);
    let hull = convex_hull_indices(points);
    let mut tour = isp_chi_insertion(points, &dist, &hull);

    let t_init = Instant::now();
    let len_init = tour_length(&tour, &dist);

    let candidate_storage = config
        .candidate_k
        .map(|k| build_neighbor_candidates(n, &dist, k.min(n - 1)));
    let candidate_slice = candidate_storage.as_deref();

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

    Ok(IspChiResult {
        route,
        tour,
        len_init,
        len_2opt,
        len_final,
        time_init_ms: (t_init - start_time).as_secs_f64() * 1000.0,
        time_2opt_ms: (t_2opt - t_init).as_secs_f64() * 1000.0,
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
        "1. ISP-CHI Initial: {:.2} ({:.2} ms)",
        res.len_init, res.time_init_ms
    );
    println!(
        "2. After 2-Opt:     {:.2} ({:.2} ms, {} swaps)",
        res.len_2opt, res.time_2opt_ms, res.swaps
    );
    println!(
        "3. After Or-Opt:    {:.2} ({:.2} ms, {} relocations)",
        res.len_final, res.time_oropt_ms, res.relocations
    );
}
