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
            max_segment_len: 1,
            allow_wrapping_or_opt: false,
            metric: DistanceMetric::TsplibEuc2d,
        }
    }

    pub fn medium() -> Self {
        Self {
            candidate_k: Some(30),
            max_segment_len: 2,
            allow_wrapping_or_opt: false,
            metric: DistanceMetric::TsplibEuc2d,
        }
    }

    pub fn strong() -> Self {
        Self {
            candidate_k: Some(30),
            max_segment_len: 3,
            allow_wrapping_or_opt: false,
            metric: DistanceMetric::TsplibEuc2d,
        }
    }

    pub fn full_local() -> Self {
        Self {
            candidate_k: None,
            max_segment_len: 3,
            allow_wrapping_or_opt: false,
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

#[derive(Debug, Clone)]
pub struct BenchmarkRecord {
    pub instance: String,
    pub algorithm: String,
    pub dimension: usize,
    pub optimal_length: f64,
    pub initial_length: f64,
    pub final_length: f64,
    pub gap_percent: f64,
    pub runtime_ms: f64,
    pub swaps: usize,
    pub relocations: usize,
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
        let runtime_ms = res.time_dist_ms
            + res.time_init_ms
            + res.time_cand_ms
            + res.time_2opt_ms
            + res.time_oropt_ms;

        Self {
            instance: instance.into(),
            algorithm: algorithm.into(),
            dimension,
            optimal_length,
            initial_length: res.len_init,
            final_length: res.len_final,
            gap_percent,
            runtime_ms,
            swaps: res.swaps,
            relocations: res.relocations,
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
    pub median_runtime_ms: f64,
    pub mean_runtime_ms: f64,
}

#[derive(Debug, Clone)]
pub struct TsplibInstance {
    pub name: String,
    pub edge_weight_type: String,
    pub points: Vec<Point>,
    pub optimal_length: Option<f64>,
}

pub fn known_tsplib_optimum(name: &str) -> Option<f64> {
    match name.to_ascii_lowercase().as_str() {
        "kroa100" => Some(21282.0),
        "ch150" => Some(6528.0),
        "pr76" => Some(108159.0),
        _ => None,
    }
}

/// Parse a TSPLIB95 file and verify EDGE_WEIGHT_TYPE (supports EUC_2D).
pub fn parse_tsplib_file(path: impl AsRef<Path>) -> Result<TsplibInstance, String> {
    let path = path.as_ref();
    let content = fs::read_to_string(path)
        .map_err(|e| format!("Failed to read TSPLIB file {}: {e}", path.display()))?;

    let mut name = path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("unknown")
        .to_string();
    let mut edge_weight_type = String::new();
    let mut coords: Vec<(usize, f64, f64)> = Vec::new();
    let mut in_coords = false;

    for raw_line in content.lines() {
        let line = raw_line.trim();
        if line.is_empty() || line == "EOF" {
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
            if parts.len() >= 3 {
                let id = parts[0]
                    .parse::<usize>()
                    .map_err(|e| format!("Invalid node ID '{}': {e}", parts[0]))?;
                let x = parts[1]
                    .parse::<f64>()
                    .map_err(|e| format!("Invalid X coord '{}': {e}", parts[1]))?;
                let y = parts[2]
                    .parse::<f64>()
                    .map_err(|e| format!("Invalid Y coord '{}': {e}", parts[2]))?;
                coords.push((id, x, y));
            }
            continue;
        }

        if let Some((key, val)) = line.split_once(':') {
            let k = key.trim().to_ascii_uppercase();
            let v = val.trim().to_string();
            match k.as_str() {
                "NAME" => name = v,
                "EDGE_WEIGHT_TYPE" => edge_weight_type = v.to_ascii_uppercase(),
                _ => {}
            }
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

    coords.sort_by_key(|c| c.0);
    let points: Vec<Point> = coords.into_iter().map(|(_, x, y)| (x, y)).collect();
    let optimal_length = known_tsplib_optimum(&name);

    Ok(TsplibInstance {
        name,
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

    let mut indexed: Vec<usize> = (0..n).collect();
    indexed.sort_by(|&i, &j| {
        points[i]
            .0
            .total_cmp(&points[j].0)
            .then_with(|| points[i].1.total_cmp(&points[j].1))
            .then_with(|| i.cmp(&j))
    });

    if points.iter().all(|&p| p == points[0]) {
        return vec![0];
    }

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

