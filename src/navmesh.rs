//! Navmesh (Step 6): polygon mesh, A* over polygon adjacency, funnel
//! (string-pulling) path smoothing, point-in-polygon + nearest queries.
//! 2D in XZ ground plane (Vec2 x = world x, y = world z); heights ride on
//! polygon vertices' owning level geometry in the full engine.

use crate::math3::Vec2;
use std::cmp::Ordering;
use std::collections::BinaryHeap;

#[derive(Clone, Debug)]
pub struct NavPolygon {
    pub verts: Vec<Vec2>, // CCW, convex (cook guarantees convexity)
    pub neighbors: Vec<usize>,
}
impl NavPolygon {
    pub fn centroid(&self) -> Vec2 {
        let s = self.verts.iter().fold(Vec2::ZERO, |a, v| a + *v);
        s * (1.0 / self.verts.len().max(1) as f32)
    }
    pub fn contains(&self, p: Vec2) -> bool { point_in_polygon(p, &self.verts) }
    /// Distance from p to this polygon (0 if inside) and closest point.
    pub fn closest(&self, p: Vec2) -> (f32, Vec2) {
        if self.contains(p) { return (0.0, p); }
        let mut best = (f32::MAX, self.verts[0]);
        for i in 0..self.verts.len() {
            let a = self.verts[i]; let b = self.verts[(i + 1) % self.verts.len()];
            let c = closest_on_segment(p, a, b);
            let d = p.distance(c);
            if d < best.0 { best = (d, c); }
        }
        best
    }
}

pub fn closest_on_segment(p: Vec2, a: Vec2, b: Vec2) -> Vec2 {
    let ab = b - a;
    let t = if ab.length_sq() < 1e-10 { 0.0 } else { ((p - a).dot(ab) / ab.length_sq()).clamp(0.0, 1.0) };
    a + ab * t
}

/// Ray-casting point-in-polygon (works for concave too).
pub fn point_in_polygon(p: Vec2, verts: &[Vec2]) -> bool {
    let mut inside = false;
    let n = verts.len();
    if n < 3 { return false; }
    let mut j = n - 1;
    for i in 0..n {
        let (a, b) = (verts[i], verts[j]);
        if (a.y > p.y) != (b.y > p.y) {
            let x = a.x + (p.y - a.y) / (b.y - a.y) * (b.x - a.x);
            if p.x < x { inside = !inside; }
        }
        j = i;
    }
    inside
}

#[derive(Clone, Debug, Default)]
pub struct NavMesh { pub polys: Vec<NavPolygon> }
impl NavMesh {
    /// Build from polygons, deriving adjacency from shared edges (two
    /// polygons sharing exactly an edge's two endpoints are neighbors).
    pub fn from_polygons(polys: Vec<Vec<Vec2>>) -> Self {
        let n = polys.len();
        let mut neighbors: Vec<Vec<usize>> = vec![Vec::new(); n];
        for i in 0..n {
            for j in (i + 1)..n {
                if shared_edge(&polys[i], &polys[j]).is_some() {
                    neighbors[i].push(j);
                    neighbors[j].push(i);
                }
            }
        }
        Self { polys: polys.into_iter().zip(neighbors)
            .map(|(verts, neighbors)| NavPolygon { verts, neighbors }).collect() }
    }
    pub fn find_polygon(&self, p: Vec2) -> Option<usize> {
        self.polys.iter().position(|poly| poly.contains(p))
    }
    /// Nearest polygon + closest point on it (snap-to-navmesh query).
    pub fn nearest_polygon(&self, p: Vec2) -> Option<(usize, Vec2, f32)> {
        self.polys.iter().enumerate()
            .map(|(i, poly)| { let (d, c) = poly.closest(p); (i, c, d) })
            .min_by(|a, b| a.2.partial_cmp(&b.2).unwrap())
    }

    /// A* over polygon adjacency. Cost = centroid-to-centroid distance
    /// (standard approximation; funnel smoothing removes centroid bias from
    /// the final path). Returns polygon index path start..=goal.
    pub fn find_path_polys(&self, start: usize, goal: usize) -> Option<Vec<usize>> {
        if start >= self.polys.len() || goal >= self.polys.len() { return None; }
        if start == goal { return Some(vec![start]); }
        let goal_c = self.polys[goal].centroid();
        let mut g = vec![f32::INFINITY; self.polys.len()];
        let mut came: Vec<Option<usize>> = vec![None; self.polys.len()];
        #[derive(PartialEq)]
        struct Node { f: f32, idx: usize }
        impl Eq for Node {}
        impl PartialOrd for Node { fn partial_cmp(&self, o: &Self) -> Option<Ordering> { Some(self.cmp(o)) } }
        impl Ord for Node { // min-heap by f
            fn cmp(&self, o: &Self) -> Ordering { o.f.partial_cmp(&self.f).unwrap_or(Ordering::Equal) }
        }
        let mut open = BinaryHeap::new();
        g[start] = 0.0;
        open.push(Node { f: self.polys[start].centroid().distance(goal_c), idx: start });
        while let Some(Node { idx: cur, .. }) = open.pop() {
            if cur == goal {
                let mut path = vec![cur];
                let mut c = cur;
                while let Some(prev) = came[c] { path.push(prev); c = prev; }
                path.reverse();
                return Some(path);
            }
            for &nb in &self.polys[cur].neighbors {
                let cost = g[cur] + self.polys[cur].centroid().distance(self.polys[nb].centroid());
                if cost < g[nb] - 1e-6 {
                    g[nb] = cost;
                    came[nb] = Some(cur);
                    open.push(Node { f: cost + self.polys[nb].centroid().distance(goal_c), idx: nb });
                }
            }
        }
        None
    }

    /// Full query: snap start/goal, A*, then funnel-smooth into waypoints.
    pub fn find_path(&self, start: Vec2, goal: Vec2) -> Option<Vec<Vec2>> {
        let (sp, s_snap, _) = self.nearest_polygon(start)?;
        let (gp, g_snap, _) = self.nearest_polygon(goal)?;
        let poly_path = self.find_path_polys(sp, gp)?;
        Some(funnel_smooth(self, &poly_path, s_snap, g_snap))
    }

    /// Portal (shared edge) between adjacent polygons, oriented left/right
    /// relative to travel from `from` centroid to `to` centroid.
    pub fn portal(&self, from: usize, to: usize) -> Option<(Vec2, Vec2)> {
        let (a, b) = shared_edge(&self.polys[from].verts, &self.polys[to].verts)?;
        let dir = self.polys[to].centroid() - self.polys[from].centroid();
        let mid = (a + b) * 0.5;
        // Left = CCW side of travel direction.
        if dir.cross(a - mid) > 0.0 { Some((a, b)) } else { Some((b, a)) }
    }
}

fn shared_edge(a: &[Vec2], b: &[Vec2]) -> Option<(Vec2, Vec2)> {
    let common: Vec<Vec2> = a.iter().copied()
        .filter(|v| b.iter().any(|w| v.distance(*w) < 1e-5)).collect();
    if common.len() >= 2 { Some((common[0], common[1])) } else { None }
}

/// Funnel / string-pulling: shortest path through the portal corridor.
/// Maintains a wedge (right boundary clockwise, left CCW) from the apex;
/// when a portal vertex falls outside the opposite boundary, that boundary
/// vertex becomes the new apex (a path corner) and the scan restarts there.
#[allow(unused_assignments)] // final apex_idx assignment ends the scan
pub fn funnel_smooth(mesh: &NavMesh, poly_path: &[usize], start: Vec2, goal: Vec2) -> Vec<Vec2> {
    if poly_path.len() <= 1 { return vec![start, goal]; }
    let mut portals: Vec<(Vec2, Vec2)> = vec![(start, start)]; // (left, right)
    for w in poly_path.windows(2) {
        if let Some(p) = mesh.portal(w[0], w[1]) { portals.push(p); }
    }
    portals.push((goal, goal));

    let mut path = vec![start];
    let mut apex = start;
    let mut left = start;
    let mut right = start;
    let mut apex_idx = 0usize;
    let mut left_idx = 0usize;
    let mut right_idx = 0usize;
    let mut i = 1usize;
    while i < portals.len() {
        let (lp, rp) = portals[i];
        // --- right vertex ---
        if rp.distance(right) > 1e-6 {
            if left.distance(apex) > 1e-6 && (left - apex).cross(rp - apex) > 1e-9 {
                // rp is beyond the left boundary: left corner is on the path.
                path.push(left);
                apex = left; apex_idx = left_idx;
                left = apex; right = apex; left_idx = apex_idx; right_idx = apex_idx;
                i = apex_idx + 1;
                continue;
            }
            if right.distance(apex) < 1e-6 || (right - apex).cross(rp - apex) > 1e-9 {
                right = rp; right_idx = i;
            }
        }
        // --- left vertex ---
        if lp.distance(left) > 1e-6 {
            if right.distance(apex) > 1e-6 && (right - apex).cross(lp - apex) < -1e-9 {
                path.push(right);
                apex = right; apex_idx = right_idx;
                left = apex; right = apex; left_idx = apex_idx; right_idx = apex_idx;
                i = apex_idx + 1;
                continue;
            }
            if left.distance(apex) < 1e-6 || (left - apex).cross(lp - apex) < -1e-9 {
                left = lp; left_idx = i;
            }
        }
        i += 1;
    }
    if path.last().map(|p| p.distance(goal) > 1e-6).unwrap_or(true) { path.push(goal); }
    path
}

#[cfg(test)]
mod tests {
    use super::*;
    fn square(x: f32, y: f32) -> Vec<Vec2> {
        vec![Vec2::new(x, y), Vec2::new(x + 1., y), Vec2::new(x + 1., y + 1.), Vec2::new(x, y + 1.)]
    }
    #[test] fn point_in_polygon_and_nearest() {
        let mesh = NavMesh::from_polygons(vec![square(0., 0.), square(1., 0.)]);
        assert_eq!(mesh.find_polygon(Vec2::new(0.5, 0.5)), Some(0));
        assert_eq!(mesh.find_polygon(Vec2::new(5., 5.)), None);
        let (idx, snap, d) = mesh.nearest_polygon(Vec2::new(3., 0.5)).unwrap();
        assert_eq!(idx, 1);
        assert!((snap.x - 2.0).abs() < 1e-6 && (d - 1.0).abs() < 1e-6);
        assert_eq!(mesh.polys[0].neighbors, vec![1]);
    }
    #[test] fn astar_straight_corridor_funnel_is_straight() {
        let mesh = NavMesh::from_polygons(vec![square(0., 0.), square(1., 0.), square(2., 0.)]);
        let path = mesh.find_path(Vec2::new(0.5, 0.5), Vec2::new(2.5, 0.5)).unwrap();
        assert_eq!(path.len(), 2, "no spurious corners: {path:?}");
    }
    #[test] fn astar_around_corner_funnel_cuts_corner() {
        // L shape: (0,0) -> (1,0) -> (1,1). Shortest path grazes inner corner (1,1)... 
        // squares: A=[0,1]x[0,1], B=[1,2]x[0,1], C=[1,2]x[1,2]; inner corner is (1,1).
        let mesh = NavMesh::from_polygons(vec![square(0., 0.), square(1., 0.), square(1., 1.)]);
        let polys = mesh.find_path_polys(0, 2).unwrap();
        assert_eq!(polys, vec![0, 1, 2]);
        // (0.2,0.2)->(1.8,1.8) would be a valid straight line through the
        // corner point itself; offset endpoints force a real corner waypoint.
        let path = mesh.find_path(Vec2::new(0.2, 0.5), Vec2::new(1.5, 1.8)).unwrap();
        assert!(path.len() >= 3, "{path:?}");
        // A corner waypoint near the inner corner (1,1) must appear.
        assert!(path.iter().any(|p| p.distance(Vec2::new(1., 1.)) < 0.01), "{path:?}");
        // Smoothed path is shorter than centroid path.
        let len: f32 = path.windows(2).map(|w| w[0].distance(w[1])).sum();
        assert!(len < 2.6, "len {len}");
    }
    #[test] fn unreachable_returns_none() {
        let mesh = NavMesh::from_polygons(vec![square(0., 0.), square(5., 5.)]);
        assert!(mesh.find_path_polys(0, 1).is_none());
        assert!(mesh.find_path(Vec2::new(0.5, 0.5), Vec2::new(5.5, 5.5)).is_none());
    }
    #[test] fn astar_prefers_shorter_route() {
        // 3x3 grid minus center: route around either side, length 4 polys... 
        // start (0,1) goal (2,1): must go via top or bottom row: 5 polys.
        let mut polys = Vec::new();
        for y in 0..3 { for x in 0..3 {
            if x == 1 && y == 1 { continue; }
            polys.push(square(x as f32, y as f32));
        }}
        let mesh = NavMesh::from_polygons(polys);
        let start = mesh.find_polygon(Vec2::new(0.5, 1.5)).unwrap();
        let goal = mesh.find_polygon(Vec2::new(2.5, 1.5)).unwrap();
        let path = mesh.find_path_polys(start, goal).unwrap();
        assert_eq!(path.len(), 5, "{path:?}");
    }
}
