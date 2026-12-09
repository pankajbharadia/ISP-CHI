use std::collections::HashMap;
use std::fs;
use std::path::Path;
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
    /// Some(15) for Fast, Some(30) for Medium/Strong, None for Full-Local
    pub candidate_k: Option<usize>,
    pub enable_2opt: bool,
    pub enable_or_opt: bool,
    /// Maximum Or-Opt segment length (0 skips Or-Opt)
    pub max_segment_len: usize,
    /// If false, evaluates non-wrapping segments tour[i..(i+seg_len)];
    /// if true, rotates through all n starting offsets so all cyclic segments are tested.
    pub allow_wrapping_or_opt: bool,
    pub metric: DistanceMetric,
}

impl Default for SearchConfig {
    fn default() -> Self {
        Self::fast()
    }
}

impl SearchConfig {
    pub fn fast() -> Self {
        Self {
            candidate_k: Some(15),
            enable_2opt: true,
            enable_or_opt: true,
            max_segment_len: 1,
            allow_wrapping_or_opt: false,
            metric: DistanceMetric::TsplibEuc2d,
        }
    }

    pub fn medium() -> Self {
        Self {
            candidate_k: Some(30),
            enable_2opt: true,
            enable_or_opt: true,
            max_segment_len: 2,
            allow_wrapping_or_opt: false,
            metric: DistanceMetric::TsplibEuc2d,
        }
    }

    pub fn strong() -> Self {
        Self {
            candidate_k: Some(30),
            enable_2opt: true,
            enable_or_opt: true,
            max_segment_len: 3,
            allow_wrapping_or_opt: false,
            metric: DistanceMetric::TsplibEuc2d,
        }
    }

    pub fn full_local() -> Self {
        Self {
            candidate_k: None,
            enable_2opt: true,
            enable_or_opt: true,
            max_segment_len: 3,
            allow_wrapping_or_opt: false,
            metric: DistanceMetric::TsplibEuc2d,
        }
    }

    pub fn insertion_only(metric: DistanceMetric) -> Self {
        Self {
            candidate_k: None,
            enable_2opt: false,
            enable_or_opt: false,
            max_segment_len: 0,
            allow_wrapping_or_opt: false,
            metric,
        }
    }

    pub fn two_opt_only(candidate_k: Option<usize>, metric: DistanceMetric) -> Self {
        Self {
            candidate_k,
            enable_2opt: true,
            enable_or_opt: false,
            max_segment_len: 0,
            allow_wrapping_or_opt: false,
            metric,
        }
    }

    pub fn or_opt_only(
        candidate_k: Option<usize>,
        max_segment_len: usize,
        allow_wrapping_or_opt: bool,
        metric: DistanceMetric,
    ) -> Self {
        Self {
            candidate_k,
            enable_2opt: false,
            enable_or_opt: true,
            max_segment_len,
            allow_wrapping_or_opt,
            metric,
        }
    }

    pub fn combined_full(max_segment_len: usize, allow_wrapping_or_opt: bool, metric: DistanceMetric) -> Self {
        Self {
            candidate_k: None,
            enable_2opt: true,
            enable_or_opt: true,
            max_segment_len,
            allow_wrapping_or_opt,
            metric,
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
    pub algorithm_runtime_ms: f64,
    pub total_runtime_ms: f64,
    pub swaps: usize,
    pub relocations: usize,
    pub two_opt_evaluations: usize,
    pub or_opt_evaluations: usize,
}

#[derive(Debug, Clone)]
pub struct BenchmarkRecord {
    pub instance: String,
    pub algorithm: String,
    pub dimension: usize,
    pub optimal_length: f64,
    pub initial_length: f64,
    pub final_length: f64,
    pub gap_percent: f64,
    pub algorithm_runtime_ms: f64,
    pub total_runtime_ms: f64,
    pub swaps: usize,
    pub relocations: usize,
    pub two_opt_evaluations: usize,
    pub or_opt_evaluations: usize,
}

impl BenchmarkRecord {
    pub fn from_result(
        instance: impl Into<String>,
        algorithm: impl Into<String>,
        optimal_length: f64,
        res: &IspChiResult,
    ) -> Self {
        let dimension = res.tour.len();
        let gap_percent = if optimal_length > 0.0 {
            100.0 * (res.len_final - optimal_length) / optimal_length
        } else {
            f64::NAN
        };

        Self {
            instance: instance.into(),
            algorithm: algorithm.into(),
            dimension,
            optimal_length,
            initial_length: res.len_init,
            final_length: res.len_final,
            gap_percent,
            algorithm_runtime_ms: res.algorithm_runtime_ms,
            total_runtime_ms: res.total_runtime_ms,
            swaps: res.swaps,
            relocations: res.relocations,
            two_opt_evaluations: res.two_opt_evaluations,
            or_opt_evaluations: res.or_opt_evaluations,
        }
    }
}

#[derive(Debug, Clone)]
pub struct BenchmarkSummary {
    pub instance: String,
    pub algorithm: String,
    pub dimension: usize,
    pub runs: usize,
    pub optimal_length: f64,
    pub best_length: f64,
    pub mean_length: f64,
    pub std_dev_length: f64,
    pub best_gap_percent: f64,
    pub mean_gap_percent: f64,
    pub min_runtime_ms: f64,
    pub median_runtime_ms: f64,
    pub mean_runtime_ms: f64,
    pub std_dev_runtime_ms: f64,
}

#[derive(Debug, Clone)]
pub struct TsplibInstance {
    pub name: String,
    pub tsp_type: Option<String>,
    pub dimension: usize,
    pub edge_weight_type: String,
    pub points: Vec<Point>,
    pub optimal_length: Option<f64>,
}

/// Load reference optima from a CSV file with headers `instance,optimal_length`.
pub fn load_optima_csv(path: impl AsRef<Path>) -> Result<HashMap<String, f64>, String> {
    let content = fs::read_to_string(path.as_ref())
        .map_err(|e| format!("Failed to read optima CSV {}: {e}", path.as_ref().display()))?;
    let mut map = HashMap::new();
    for (line_idx, raw) in content.lines().enumerate() {
        let line = raw.trim();
        if line.is_empty() {
            continue;
        }
        if line_idx == 0 && line.to_ascii_lowercase().starts_with("instance,") {
            continue;
        }
        let (inst, val_str) = line
            .split_once(',')
            .ok_or_else(|| format!("Invalid optima CSV line {}: '{line}'", line_idx + 1))?;
        let opt = val_str
            .trim()
            .parse::<f64>()
            .map_err(|e| format!("Invalid optimal value on line {}: {e}", line_idx + 1))?;
        if !opt.is_finite() || opt <= 0.0 {
            return Err(format!("Non-positive/non-finite optimum on line {}", line_idx + 1));
        }
        map.insert(inst.trim().to_ascii_lowercase(), opt);
    }
    Ok(map)
}

pub fn known_tsplib_optimum(name: &str) -> Option<f64> {
    match name.to_ascii_lowercase().as_str() {
        "kroa100" => Some(21282.0),
        "ch150" => Some(6528.0),
        "pr76" => Some(108159.0),
        _ => None,
    }
}

/// Parse and strictly validate a TSPLIB95 file (supports EUC_2D).
pub fn parse_tsplib_file(path: impl AsRef<Path>) -> Result<TsplibInstance, String> {
    let path = path.as_ref();
    let content = fs::read_to_string(path)
        .map_err(|e| format!("Failed to read TSPLIB file {}: {e}", path.display()))?;

    let mut name = path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("unknown")
        .to_string();
    let mut tsp_type: Option<String> = None;
    let mut dimension: Option<usize> = None;
    let mut edge_weight_type = String::new();
    let mut coords: Vec<(usize, f64, f64)> = Vec::new();
    let mut in_coords = false;
    let mut saw_eof = false;

    for raw_line in content.lines() {
        let line = raw_line.trim();
        if line.is_empty() {
            continue;
        }
        if line == "EOF" {
            saw_eof = true;
            break;
        }
        if line == "NODE_COORD_SECTION" {
            in_coords = true;
            continue;
        }
        if in_coords {
            if line.ends_with("SECTION") {
                break;
            }
            let parts: Vec<&str> = line.split_whitespace().collect();
            if parts.len() != 3 {
                return Err(format!(
                    "Malformed coordinate line '{}' in '{}'; expected '<id> <x> <y>'.",
                    line, name
                ));
            }
            let id = parts[0]
                .parse::<usize>()
                .map_err(|e| format!("Invalid node ID '{}': {e}", parts[0]))?;
            let x = parts[1]
                .parse::<f64>()
                .map_err(|e| format!("Invalid X coord '{}': {e}", parts[1]))?;
            let y = parts[2]
                .parse::<f64>()
                .map_err(|e| format!("Invalid Y coord '{}': {e}", parts[2]))?;
            if !x.is_finite() || !y.is_finite() {
                return Err(format!("Non-finite coordinate for node {} in '{}'.", id, name));
            }
            coords.push((id, x, y));
            continue;
        }

        if let Some((key, val)) = line.split_once(':') {
            let k = key.trim().to_ascii_uppercase();
            let v = val.trim().to_string();
            match k.as_str() {
                "NAME" => name = v,
                "TYPE" => tsp_type = Some(v.to_ascii_uppercase()),
                "DIMENSION" => {
                    let dim = v
                        .parse::<usize>()
                        .map_err(|e| format!("Invalid DIMENSION '{}': {e}", v))?;
                    dimension = Some(dim);
                }
                "EDGE_WEIGHT_TYPE" => edge_weight_type = v.to_ascii_uppercase(),
                _ => {}
            }
        }
    }

    if let Some(ref t) = tsp_type {
        if t != "TSP" {
            return Err(format!(
                "Unsupported TSPLIB TYPE '{}' for '{}'; expected TSP.",
                t, name
            ));
        }
    }

    if edge_weight_type != "EUC_2D" {
        return Err(format!(
            "Unsupported EDGE_WEIGHT_TYPE '{}' for instance '{}'; expected EUC_2D.",
            edge_weight_type, name
        ));
    }

    if coords.is_empty() {
        return Err(format!("No coordinates found in TSPLIB file '{}'.", name));
    }

    let dim = dimension.ok_or_else(|| format!("Missing DIMENSION in TSPLIB file '{}'.", name))?;
    if dim < 3 {
        return Err(format!("Invalid DIMENSION {} (< 3) in '{}'.", dim, name));
    }
    if coords.len() != dim {
        return Err(format!(
            "NODE_COORD_SECTION count ({}) does not match DIMENSION ({}) in '{}'.",
            coords.len(),
            dim,
            name
        ));
    }

    coords.sort_by_key(|c| c.0);
    let mut seen_ids = vec![false; dim + 1];
    let mut points = Vec::with_capacity(dim);
    for (id, x, y) in coords {
        if id == 0 || id > dim {
            return Err(format!(
                "Out-of-range node ID {} in '{}' (expected 1..={}).",
                id, name, dim
            ));
        }
        if seen_ids[id] {
            return Err(format!("Duplicate node ID {} in '{}'.", id, name));
        }
        seen_ids[id] = true;
        points.push((x, y));
    }

    let _ = saw_eof;
    let optimal_length = known_tsplib_optimum(&name);

    Ok(TsplibInstance {
        name,
        tsp_type,
        dimension: dim,
        edge_weight_type,
        points,
        optimal_length,
    })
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

pub fn validate_distance_matrix(dist: &[Vec<f64>], n: usize) -> Result<(), String> {
    if dist.len() != n {
        return Err(format!("Distance matrix row count {} != {}", dist.len(), n));
    }
    for i in 0..n {
        if dist[i].len() != n {
            return Err(format!("Distance matrix row {} length {} != {}", i, dist[i].len(), n));
        }
        for j in 0..n {
            let d_ij = dist[i][j];
            let d_ji = dist[j][i];
            if !d_ij.is_finite() || !d_ji.is_finite() {
                return Err(format!("Non-finite distance entry at ({i}, {j})."));
            }
            if (d_ij - d_ji).abs() > TOL {
                return Err(format!("Asymmetric distance matrix at ({i}, {j}): {d_ij} vs {d_ji}"));
            }
        }
    }
    Ok(())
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
/// Returns a single vertex index when all points coincide.
pub fn convex_hull_indices(points: &[Point]) -> Vec<usize> {
    let n = points.len();
    if n == 0 {
        return Vec::new();
    }
    if n <= 2 {
        return (0..n).collect();
    }

    if points.iter().all(|&p| p == points[0]) {
        return vec![0];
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
        while lower.len() >= 2 && cross(lower[lower.len() - 2], lower[lower.len() - 1], idx) <= 0.0
        {
            lower.pop();
        }
        lower.push(idx);
    }

    let mut upper: Vec<usize> = Vec::with_capacity(n);
    for &idx in indexed.iter().rev() {
        while upper.len() >= 2 && cross(upper[upper.len() - 2], upper[upper.len() - 1], idx) <= 0.0
        {
            upper.pop();
        }
        upper.push(idx);
    }

    lower.pop();
    upper.pop();
    lower.extend(upper);

    if lower.is_empty() {
        return vec![indexed[0]];
    }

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
            || ((distance - first_dist).abs() <= EPS && edge_id < first_id.unwrap_or(usize::MAX))
        {
            second_id = first_id;
            second_dist = first_dist;
            first_id = Some(edge_id);
            first_dist = distance;
        } else if distance < second_dist - EPS
            || ((distance - second_dist).abs() <= EPS && edge_id < second_id.unwrap_or(usize::MAX))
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

/// Deterministic minimum-detour insertion over a restricted geometric candidate set
/// (top-2 perpendicular projection edges per remaining point, or all active edges if none project).
pub fn isp_chi_insertion(points: &[Point], dist: &[Vec<f64>], hull: &[usize]) -> Vec<usize> {
    let n = points.len();
    if n == 0 {
        return Vec::new();
    }

    let mut in_hull = vec![false; n];
    for &h in hull {
        in_hull[h] = true;
    }
    let mut remaining: Vec<usize> = (0..n).filter(|&i| !in_hull[i]).collect();

    let mut edges: Vec<Option<(usize, usize)>> = Vec::with_capacity(2 * n);
    let mut active_edge_ids: Vec<usize> = Vec::with_capacity(2 * n);
    let mut active_edge_pos: Vec<Option<usize>> = Vec::with_capacity(2 * n);

    let push_active_edge = |u: usize,
                            v: usize,
                            edges: &mut Vec<Option<(usize, usize)>>,
                            active_edge_ids: &mut Vec<usize>,
                            active_edge_pos: &mut Vec<Option<usize>>|
     -> usize {
        let edge_id = edges.len();
        edges.push(Some((u, v)));
        let pos = active_edge_ids.len();
        active_edge_ids.push(edge_id);
        active_edge_pos.push(Some(pos));
        edge_id
    };

    let remove_active_edge = |edge_id: usize,
                              edges: &mut [Option<(usize, usize)>],
                              active_edge_ids: &mut Vec<usize>,
                              active_edge_pos: &mut [Option<usize>]|
     -> (usize, usize) {
        let edge_pair = edges[edge_id].take().expect("Edge ID missing");
        let pos = active_edge_pos[edge_id]
            .take()
            .expect("Active edge position missing");
        active_edge_ids.swap_remove(pos);
        if pos < active_edge_ids.len() {
            let moved_edge_id = active_edge_ids[pos];
            active_edge_pos[moved_edge_id] = Some(pos);
        }
        edge_pair
    };

    let m = hull.len();
    for i in 0..m {
        let u = hull[i];
        let v = hull[(i + 1) % m];
        push_active_edge(u, v, &mut edges, &mut active_edge_ids, &mut active_edge_pos);
    }

    let mut edge_candidates: Vec<Vec<(usize, f64)>> = vec![Vec::new(); n];
    for &edge_id in &active_edge_ids {
        if let Some((u, v)) = edges[edge_id] {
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
        let (u, v) = remove_active_edge(
            best_edge_id,
            &mut edges,
            &mut active_edge_ids,
            &mut active_edge_pos,
        );

        let upper_id = push_active_edge(
            u,
            p_star,
            &mut edges,
            &mut active_edge_ids,
            &mut active_edge_pos,
        );
        let lower_id = push_active_edge(
            p_star,
            v,
            &mut edges,
            &mut active_edge_ids,
            &mut active_edge_pos,
        );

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
    if n == 0 {
        return 0.0;
    }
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
    if k == 0 || n <= 1 {
        return vec![Vec::new(); n];
    }
    for i in 0..n {
        let mut neighbors: Vec<usize> = (0..n).filter(|&j| j != i).collect();
        neighbors.sort_by(|&a, &b| dist[i][a].total_cmp(&dist[i][b]).then_with(|| a.cmp(&b)));
        neighbors.truncate(k);
        candidates.push(neighbors);
    }
    candidates
}

/// Candidate-restricted (or full when `neighbor_candidates` is `None`) 2-Opt local search.
/// Returns `(swaps, evaluations)`.
pub fn two_opt(
    tour: &mut [usize],
    dist: &[Vec<f64>],
    neighbor_candidates: Option<&[Vec<usize>]>,
) -> (usize, usize) {
    let n = tour.len();
    if n < 4 {
        return (0, 0);
    }

    let mut swaps = 0;
    let mut evaluations = 0;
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

            match neighbor_candidates {
                Some(cands) => {
                    for &c in &cands[a] {
                        let j = position[c];
                        if c == b || j <= i + 1 {
                            continue;
                        }
                        if i == 0 && j == n - 1 {
                            continue;
                        }
                        evaluations += 1;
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
                None => {
                    for j in (i + 2)..n {
                        if i == 0 && j == n - 1 {
                            continue;
                        }
                        evaluations += 1;
                        let c = tour[j
