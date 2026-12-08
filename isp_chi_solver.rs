use std::collections::HashMap;
use std::time::Instant;

#[derive(Debug, Clone, Copy, PartialEq)]
struct Point {
    x: f64,
    y: f64,
}

impl Point {
    fn new(x: f64, y: f64) -> Self {
        Self { x, y }
    }

    fn dist(&self, other: &Point) -> f64 {
        (other.x - self.x).hypot(other.y - self.y)
    }
}

fn strict_segment_perp(p: Point, a: Point, b: Point) -> Option<f64> {
    let dx = b.x - a.x;
    let dy = b.y - a.y;
    let len_sq = dx * dx + dy * dy;
    if len_sq == 0.0 {
        return Some(p.dist(&a));
    }

    let t = ((p.x - a.x) * dx + (p.y - a.y) * dy) / len_sq;
    if !(0.0..=1.0).contains(&t) {
        return None;
    }

    let proj_x = a.x + t * dx;
    let proj_y = a.y + t * dy;
    Some((p.x - proj_x).hypot(p.y - proj_y))
}

fn convex_hull(points: &[Point]) -> Vec<Point> {
    let mut pts = points.to_vec();
    pts.sort_by(|a, b| {
        a.x.partial_cmp(&b.x)
            .unwrap()
            .then_with(|| a.y.partial_cmp(&b.y).unwrap())
    });
    pts.dedup();

    if pts.len() <= 2 {
        return pts;
    }

    let cross = |o: Point, a: Point, b: Point| -> f64 {
        (a.x - o.x) * (b.y - o.y) - (a.y - o.y) * (b.x - o.x)
    };

    let mut lower = Vec::new();
    for &p in &pts {
        while lower.len() >= 2 && cross(lower[lower.len() - 2], lower[lower.len() - 1], p) <= 0.0 {
            lower.pop();
        }
        lower.push(p);
    }

    let mut upper = Vec::new();
    for &p in pts.iter().rev() {
        while upper.len() >= 2 && cross(upper[upper.len() - 2], upper[upper.len() - 1], p) <= 0.0 {
            upper.pop();
        }
        upper.push(p);
    }

    lower.pop();
    upper.pop();
    lower.extend(upper);
    lower
}

fn get_top_2_edges(edge_map: &HashMap<usize, f64>) -> (Option<usize>, Option<usize>) {
    let mut min1 = f64::INFINITY;
    let mut min2 = f64::INFINITY;
    let mut id1 = None;
    let mut id2 = None;

    for (&eid, &d) in edge_map {
        if d < min1 {
            min2 = min1;
            id2 = id1;
            min1 = d;
            id1 = Some(eid);
        } else if d < min2 {
            min2 = d;
            id2 = Some(eid);
        }
    }
    (id1, id2)
}

fn recursive_insert(
    active_edges: &mut HashMap<usize, (usize, usize)>,
    remaining: Vec<usize>,
    points: &[Point],
    dist_mat: &[Vec<f64>],
    perp_cache: &mut HashMap<usize, HashMap<usize, f64>>,
    edge_counter: usize,
) {
    if remaining.is_empty() {
        return;
    }

    let mut best_dot: Option<usize> = None;
    let mut best_edge_id = 0;
    let mut best_cost = f64::INFINITY;

    for &p_idx in &remaining {
        let dot_edges = &perp_cache[&p_idx];
        if dot_edges.is_empty() {
            continue;
        }
        let (id1, id2) = get_top_2_edges(dot_edges);
        for eid_opt in [id1, id2] {
            if let Some(eid) = eid_opt {
                let (u, v) = active_edges[&eid];
                let cost = dist_mat[p_idx][u] + dist_mat[p_idx][v] - dist_mat[u][v];
                if cost < best_cost {
                    best_cost = cost;
                    best_dot = Some(p_idx);
                    best_edge_id = eid;
                }
            }
        }
    }

    if best_dot.is_none() {
        for &p_idx in &remaining {
            for (&eid, &(u, v)) in active_edges.iter() {
                let cost = dist_mat[p_idx][u] + dist_mat[p_idx][v] - dist_mat[u][v];
                if cost < best_cost {
                    best_cost = cost;
                    best_dot = Some(p_idx);
                    best_edge_id = eid;
                }
            }
        }
    }

    let win_idx = best_dot.unwrap();
    let (u, v) = active_edges.remove(&best_edge_id).unwrap();
    let id_up = edge_counter;
    let id_pv = edge_counter + 1;
    active_edges.insert(id_up, (u, win_idx));
    active_edges.insert(id_pv, (win_idx, v));

    perp_cache.remove(&win_idx);
    let next_remaining: Vec<usize> = remaining.into_iter().filter(|&i| i != win_idx).collect();

    let (pu, p_win, pv) = (points[u], points[win_idx], points[v]);
    for &p_idx in &next_remaining {
        let cache = perp_cache.get_mut(&p_idx).unwrap();
        cache.remove(&best_edge_id);
        let pt = points[p_idx];
        if let Some(d1) = strict_segment_perp(pt, pu, p_win) {
            cache.insert(id_up, d1);
        }
        if let Some(d2) = strict_segment_perp(pt, p_win, pv) {
            cache.insert(id_pv, d2);
        }
    }

    recursive_insert(
        active_edges,
        next_remaining,
        points,
        dist_mat,
        perp_cache,
        edge_counter + 2,
    );
}

fn solve_isp_chi(points: &[Point]) -> (Vec<usize>, f64, f64, f64) {
    let n = points.len();
    let mut dist_mat = vec![vec![0.0; n]; n];
    for i in 0..n {
        for j in (i + 1)..n {
            let d = points[i].dist(&points[j]);
            dist_mat[i][j] = d;
            dist_mat[j][i] = d;
        }
    }

    let hull_pts = convex_hull(points);
    let hull: Vec<usize> = hull_pts
        .iter()
        .map(|hp| points.iter().position(|p| p == hp).unwrap())
        .collect();

    let inner: Vec<usize> = (0..n).filter(|i| !hull.contains(i)).collect();
    let mut active_edges = HashMap::new();
    let mut perp_cache: HashMap<usize, HashMap<usize, f64>> = HashMap::new();
    for &i in &inner {
        perp_cache.insert(i, HashMap::new());
    }

    let mut next_edge_id = 0;
    for k in 0..hull.len() {
        let u = hull[k];
        let v = hull[(k + 1) % hull.len()];
        active_edges.insert(next_edge_id, (u, v));
        for &p_idx in &inner {
            if let Some(d) = strict_segment_perp(points[p_idx], points[u], points[v]) {
                perp_cache.get_mut(&p_idx).unwrap().insert(next_edge_id, d);
            }
        }
        next_edge_id += 1;
    }

    recursive_insert(
        &mut active_edges,
        inner,
        points,
        &dist_mat,
        &mut perp_cache,
        next_edge_id,
    );

    let adj: HashMap<usize, usize> = active_edges.values().copied().collect();
    let mut tour = vec![hull[0]];
    let mut curr = adj[&hull[0]];
    while curr != hull[0] {
        tour.push(curr);
        curr = adj[&curr];
    }

    let tour_len = |t: &[usize]| -> f64 {
        (0..n).map(|i| dist_mat[t[i]][t[(i + 1) % n]]).sum()
    };

    let len_init = tour_len(&tour);

    // 2-Opt
    let mut improved = true;
    while improved {
        improved = false;
        for i in 0..(n - 1) {
            for j in (i + 2)..n {
                if i == 0 && j == n - 1 {
                    continue;
                }
                let (a, b, c, d) = (tour[i], tour[i + 1], tour[j], tour[(j + 1) % n]);
                if dist_mat[a][c] + dist_mat[b][d] < dist_mat[a][b] + dist_mat[c][d] - 1e-9 {
                    tour[(i + 1)..=j].reverse();
                    improved = true;
                }
            }
        }
    }
    let len_2opt = tour_len(&tour);

    // Sweep Or-Opt
    improved = true;
    while improved {
        improved = false;
        let mut i = 0;
        while i < n {
            let prev_idx = tour[(i + n - 1) % n];
            let curr_idx = tour[i];
            let next_idx = tour[(i + 1) % n];
            let rem_gain =
                dist_mat[curr_idx][prev_idx] + dist_mat[curr_idx][next_idx] - dist_mat[prev_idx][next_idx];

            let mut best_delta = -1e-9;
            let mut best_j = None;

            for j in 0..n {
                if j == i || (j + 1) % n == i {
                    continue;
                }
                let (e1, e2) = (tour[j], tour[(j + 1) % n]);
                let delta = (dist_mat[curr_idx][e1] + dist_mat[curr_idx][e2] - dist_mat[e1][e2]) - rem_gain;
                if delta < best_delta {
                    best_delta = delta;
                    best_j = Some(j);
                }
            }

            if let Some(bj) = best_j {
                let pt = tour.remove(i);
                let ins = if bj < i { bj } else { bj - 1 };
                tour.insert(ins + 1, pt);
                improved = true;
            } else {
                i += 1;
            }
        }
    }
    let len_final = tour_len(&tour);

    (tour, len_init, len_2opt, len_final)
}

fn generate_random_points(count: usize, mut seed: u64) -> Vec<Point> {
    (0..count)
        .map(|_| {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            let x = ((seed >> 33) as f64 / (u32::MAX as f64)) * 100.0;
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            let y = ((seed >> 33) as f64 / (u32::MAX as f64)) * 100.0;
            Point::new(x, y)
        })
        .collect()
}

fn main() {
    let pts = generate_random_points(300, 42);
    let t0 = Instant::now();
    let (_tour, len_init, len_2opt, len_final) = solve_isp_chi(&pts);
    let elapsed = t0.elapsed();

    println!("1. ISP-CHI Initial: {:.2}", len_init);
    println!("2. After 2-Opt:     {:.2}", len_2opt);
    println!("3. After Or-Opt:    {:.2} (Total time: {:?})", len_final, elapsed);
}
