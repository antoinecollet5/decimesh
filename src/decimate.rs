//! Error-bounded decimation of whole triangle meshes, by half-edge collapse.
//!
//! * **Half-edge collapse** `u -> v`: vertex `u` disappears, its triangles are re-attached to
//!   its neighbour `v`. Kept vertices are never moved, so the output vertices are a subset of
//!   the input ones, bit for bit.
//! * **Priority**: Garland-Heckbert quadric error (QEM), accumulated over the collapses.
//! * **Hard error bound**: every removed input vertex is "owned" by the output triangle
//!   closest to it. A collapse is accepted only if every vertex owned by the triangles it
//!   changes (and `u` itself) stays within `max_error` of the new triangles. So every input
//!   vertex ends up within `max_error` of the output surface.
//! * **Topology**: the link condition keeps the mesh manifold and closed; collapses that flip
//!   or fold a triangle, or create a sliver, are rejected. Vertices on open borders or
//!   non-manifold places are never removed.
//! * **Parallelism**: in rounds. Candidates are evaluated in parallel; a set of collapses whose
//!   closed one-rings are disjoint (so they cannot interfere) is picked by increasing cost and
//!   applied; only the neighbourhood of what changed is re-evaluated in the next round.

use crate::core::{cross, dot, norm, sub, Topo, NONE};
use rayon::prelude::*;

#[derive(Clone, Debug)]
pub struct DecimateParams {
    /// Max distance of any input vertex to the output surface (coordinate units).
    pub max_error: f64,
    /// Max change (degrees) of the normal of a triangle in one collapse.
    pub max_normal_change_deg: f64,
    /// Triangles of lower quality (0 = degenerate, 1 = equilateral) are not created,
    /// unless they replace a triangle that was already worse.
    pub min_quality: f64,
    /// Stop when the mesh has at most this many faces (0: no target).
    pub target_faces: usize,
    /// Safety limit on the number of rounds.
    pub max_rounds: usize,
}

impl Default for DecimateParams {
    fn default() -> Self {
        DecimateParams {
            max_error: 0.0,
            max_normal_change_deg: 60.0,
            min_quality: 0.1,
            target_faces: 0,
            max_rounds: 1000,
        }
    }
}

#[derive(Clone, Debug, Default)]
pub struct DecimateStats {
    pub vertices_in: usize,
    pub faces_in: usize,
    pub vertices_out: usize,
    pub faces_out: usize,
    pub collapses: usize,
    pub rounds: usize,
    pub fixed_vertices: usize,
}

pub struct DecimateOutput {
    pub points: Vec<[f64; 3]>,
    pub faces: Vec<[u32; 3]>,
    pub vertex_ids: Vec<u32>,
    pub face_ids: Vec<u32>,
    pub stats: DecimateStats,
}

// ---------------------------------------------------------------- geometry helpers
/// Quadric error Q(x) = x^T A x + 2 b.x + c, stored as [a00, a01, a02, b0, a11, a12, b1,
/// a22, b2, c]. A vertex keeps its quadric in single precision, in coordinates relative to
/// its own position (values stay small there, whatever the magnitude of the coordinates):
/// 40 bytes per vertex instead of 80. Combinations are done in double precision.
type Quad = [f32; 10];
type Quad64 = [f64; 10];

fn quad64(q: &Quad) -> Quad64 {
    q.map(f64::from)
}

fn quad32(q: &Quad64) -> Quad {
    q.map(|x| x as f32)
}

fn quad_add(a: &Quad64, b: &Quad64) -> Quad64 {
    let mut r = [0.0; 10];
    for i in 0..10 {
        r[i] = a[i] + b[i];
    }
    r
}

/// The same quadric, with the origin moved by `d`: with x = y + d,
/// Q = y^T A y + 2 (b + A d).y + (c + 2 b.d + d^T A d).
fn quad_shift(q: &Quad64, d: [f64; 3]) -> Quad64 {
    let [a00, a01, a02, b0, a11, a12, b1, a22, b2, c] = *q;
    let ad = [
        a00 * d[0] + a01 * d[1] + a02 * d[2],
        a01 * d[0] + a11 * d[1] + a12 * d[2],
        a02 * d[0] + a12 * d[1] + a22 * d[2],
    ];
    [
        a00,
        a01,
        a02,
        b0 + ad[0],
        a11,
        a12,
        b1 + ad[1],
        a22,
        b2 + ad[2],
        c + 2.0 * (b0 * d[0] + b1 * d[1] + b2 * d[2]) + dot(ad, d),
    ]
}

/// Area-weighted quadric of the plane of triangle abc, relative to `origin`.
fn quad_of_face(a: [f64; 3], b: [f64; 3], c: [f64; 3], origin: [f64; 3]) -> Quad64 {
    let n = cross(sub(b, a), sub(c, a));
    let l = norm(n);
    if l.is_nan() || l <= 0.0 {
        return [0.0; 10];
    }
    let w = 0.5 * l; // area weight
    let n = [n[0] / l, n[1] / l, n[2] / l];
    let d = -dot(n, sub(a, origin));
    [
        w * n[0] * n[0],
        w * n[0] * n[1],
        w * n[0] * n[2],
        w * n[0] * d,
        w * n[1] * n[1],
        w * n[1] * n[2],
        w * n[1] * d,
        w * n[2] * n[2],
        w * n[2] * d,
        w * d * d,
    ]
}

/// Squared distance from `p` to triangle `abc` (Ericson, Real-Time Collision Detection 5.1.5).
fn dist2_point_tri(p: [f64; 3], a: [f64; 3], b: [f64; 3], c: [f64; 3]) -> f64 {
    let d2 = |q: [f64; 3]| {
        let d = sub(p, q);
        dot(d, d)
    };
    let lerp = |x: [f64; 3], y: [f64; 3], t: f64| {
        [
            x[0] + (y[0] - x[0]) * t,
            x[1] + (y[1] - x[1]) * t,
            x[2] + (y[2] - x[2]) * t,
        ]
    };
    let ab = sub(b, a);
    let ac = sub(c, a);
    let ap = sub(p, a);
    let d1 = dot(ab, ap);
    let d2_ = dot(ac, ap);
    if d1 <= 0.0 && d2_ <= 0.0 {
        return d2(a);
    }
    let bp = sub(p, b);
    let d3 = dot(ab, bp);
    let d4 = dot(ac, bp);
    if d3 >= 0.0 && d4 <= d3 {
        return d2(b);
    }
    let vc = d1 * d4 - d3 * d2_;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        return d2(lerp(a, b, d1 / (d1 - d3)));
    }
    let cp = sub(p, c);
    let d5 = dot(ab, cp);
    let d6 = dot(ac, cp);
    if d6 >= 0.0 && d5 <= d6 {
        return d2(c);
    }
    let vb = d5 * d2_ - d1 * d6;
    if vb <= 0.0 && d2_ >= 0.0 && d6 <= 0.0 {
        return d2(lerp(a, c, d2_ / (d2_ - d6)));
    }
    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        return d2(lerp(b, c, (d4 - d3) / ((d4 - d3) + (d5 - d6))));
    }
    let den = va + vb + vc;
    if den.is_nan() || den == 0.0 {
        // degenerate triangle: distance to its edges
        let seg = |x: [f64; 3], y: [f64; 3]| {
            let e = sub(y, x);
            let l2 = dot(e, e);
            let t = if l2 > 0.0 {
                (dot(sub(p, x), e) / l2).clamp(0.0, 1.0)
            } else {
                0.0
            };
            d2(lerp(x, y, t))
        };
        return seg(a, b).min(seg(b, c)).min(seg(c, a));
    }
    let v = vb / den;
    let w = vc / den;
    d2([
        a[0] + ab[0] * v + ac[0] * w,
        a[1] + ab[1] * v + ac[1] * w,
        a[2] + ab[2] * v + ac[2] * w,
    ])
}

/// 4*sqrt(3)*area / (sum of squared edge lengths): 1 for equilateral, 0 for degenerate.
fn quality(a: [f64; 3], b: [f64; 3], c: [f64; 3]) -> f64 {
    let area2 = norm(cross(sub(b, a), sub(c, a)));
    let s = dot(sub(b, a), sub(b, a)) + dot(sub(c, b), sub(c, b)) + dot(sub(a, c), sub(a, c));
    if s > 0.0 {
        2.0 * 3f64.sqrt() * area2 / s
    } else {
        0.0
    }
}

// ---------------------------------------------------------------- mutable mesh
struct Mesh<'a> {
    pts: &'a [[f64; 3]],
    tris: Vec<[u32; 3]>,
    falive: Vec<bool>,
    /// Input index of each face (faces are compacted as the mesh shrinks).
    face_src: Vec<u32>,
    valive: Vec<bool>,
    kind: Vec<u8>,
    quad: Vec<Quad>,
    /// The removed input vertices owned by each face, as linked lists: `owned_head[f]` is
    /// the first one, `owned_next[p]` the next after `p` (NONE ends a list). A collapse
    /// moves whole lists, so they are updated in place instead of rebuilt every round.
    owned_head: Vec<u32>,
    owned_next: Vec<u32>,
    /// The input mesh, to measure distances to the input surface.
    input: Topo<'a>,
    // rebuilt every round
    vf_off: Vec<u32>,
    vf: Vec<u32>,
}

impl<'a> Mesh<'a> {
    /// Drop the dead faces once they are the majority, so that the work of every round
    /// follows the size of the shrinking mesh. Face indices change.
    fn compact(&mut self, alive: usize) {
        if alive * 2 > self.tris.len() {
            return;
        }
        let mut k = 0u32;
        for f in 0..self.tris.len() {
            if self.falive[f] {
                self.tris[k as usize] = self.tris[f];
                self.face_src[k as usize] = self.face_src[f];
                self.owned_head[k as usize] = self.owned_head[f];
                k += 1;
            }
        }
        self.tris.truncate(k as usize);
        self.face_src.truncate(k as usize);
        self.owned_head.truncate(k as usize);
        self.falive.clear();
        self.falive.resize(k as usize, true);
    }

    fn rebuild(&mut self) {
        let nv = self.pts.len();
        self.vf_off.clear();
        self.vf_off.resize(nv + 1, 0);
        for (t, &al) in self.tris.iter().zip(&self.falive) {
            if al {
                for &v in t {
                    self.vf_off[v as usize + 1] += 1;
                }
            }
        }
        for i in 0..nv {
            self.vf_off[i + 1] += self.vf_off[i];
        }
        self.vf.resize(self.vf_off[nv] as usize, 0);
        let mut cur: Vec<u32> = self.vf_off[..nv].to_vec();
        for (f, (t, &al)) in self.tris.iter().zip(&self.falive).enumerate() {
            if al {
                for &v in t {
                    let c = &mut cur[v as usize];
                    self.vf[*c as usize] = f as u32;
                    *c += 1;
                }
            }
        }
    }

    #[inline]
    fn faces_of(&self, v: u32) -> &[u32] {
        &self.vf[self.vf_off[v as usize] as usize..self.vf_off[v as usize + 1] as usize]
    }
    #[inline]
    fn owned(&self, f: u32) -> impl Iterator<Item = u32> + '_ {
        let mut p = self.owned_head[f as usize];
        std::iter::from_fn(move || {
            (p != NONE).then(|| {
                let q = p;
                p = self.owned_next[q as usize];
                q
            })
        })
    }
    #[inline]
    fn p(&self, v: u32) -> [f64; 3] {
        self.pts[v as usize]
    }

    fn ring(&self, v: u32, out: &mut Vec<u32>) {
        out.clear();
        for &f in self.faces_of(v) {
            for &w in &self.tris[f as usize] {
                if w != v && !out.contains(&w) {
                    out.push(w);
                }
            }
        }
    }

    /// Topological validity of the half-edge collapse u -> v (link condition).
    fn topo_ok(&self, u: u32, v: u32, ring_u: &[u32], ring_v: &mut Vec<u32>) -> bool {
        let mut opp = [NONE; 2];
        let mut n = 0;
        for &f in self.faces_of(u) {
            let t = self.tris[f as usize];
            if t.contains(&v) {
                if n == 2 {
                    return false;
                }
                opp[n] = t
                    .iter()
                    .copied()
                    .find(|&w| w != u && w != v)
                    .unwrap_or(NONE);
                n += 1;
            }
        }
        if n != 2 || opp[0] == opp[1] {
            return false;
        }
        self.ring(v, ring_v);
        if ring_u.len() == 3 && ring_v.len() == 3 {
            return false; // tetrahedron
        }
        let mut common = 0;
        for &w in ring_u {
            if w != v && ring_v.contains(&w) {
                if w != opp[0] && w != opp[1] {
                    return false;
                }
                common += 1;
            }
        }
        common == 2
    }

    /// No flipped, folded or (newly) degenerate triangle.
    fn geom_ok(&self, u: u32, v: u32, cos_max: f64, min_q: f64) -> bool {
        let pv = self.p(v);
        for &f in self.faces_of(u) {
            let t = self.tris[f as usize];
            if t.contains(&v) {
                continue;
            }
            let [a, b, c] = t.map(|w| self.p(w));
            let nt = t.map(|w| if w == u { pv } else { self.p(w) });
            let n_old = cross(sub(b, a), sub(c, a));
            let n_new = cross(sub(nt[1], nt[0]), sub(nt[2], nt[0]));
            let (lo, ln) = (norm(n_old), norm(n_new));
            if (ln.is_nan() || ln <= 0.0) || dot(n_old, n_new) < cos_max * lo * ln {
                return false;
            }
            let q_new = quality(nt[0], nt[1], nt[2]);
            if q_new < min_q && q_new < quality(a, b, c) {
                return false;
            }
        }
        true
    }

    /// Distance from `q` to the input surface, by a greedy walk over the input faces from
    /// `f`: at each step, move to the closest of the faces sharing a vertex with the
    /// current one (edge neighbours alone can stall on a plateau where the closest point
    /// is a vertex). An upper bound of the true distance: the walk may stop in a local
    /// minimum.
    fn walk(&self, q: [f64; 3], mut f: u32) -> (f64, u32) {
        let dist = |g: u32| {
            let [a, b, c] = self.input.tris[g as usize].map(|w| self.p(w));
            dist2_point_tri(q, a, b, c)
        };
        let mut d = dist(f);
        while d > 0.0 {
            let mut next = (d, f);
            for &g in &self.input.nbr[f as usize] {
                if g != NONE {
                    let dg = dist(g);
                    if dg < next.0 {
                        next = (dg, g);
                    }
                }
            }
            if next.1 == f {
                for &w in &self.input.tris[f as usize] {
                    for &g in self.input.faces_of(w) {
                        if g != f {
                            let dg = dist(g);
                            if dg < next.0 {
                                next = (dg, g);
                            }
                        }
                    }
                }
            }
            if next.1 == f {
                break;
            }
            (d, f) = next;
        }
        (d, f)
    }

    /// Exact certification of a new triangle `t` by a walk over the input mesh: from
    /// the input faces around its corners (input vertices), visit the input faces whose
    /// projection on the plane of `t` overlaps `t`, and add up the pieces within `tol`
    /// (see `surface_ok_projected`). Finds exactly the faces under `t`, without gathering
    /// candidates; returns `false` when the pieces found do not cover `t`.
    fn surface_ok_walk(&self, t: [u32; 3], tol: f64) -> bool {
        let Some(frame) = Frame::new(t.map(|w| self.p(w))) else {
            return false;
        };
        let mut covered = 0.0f64;
        let mut seen = SmallSet::new();
        let mut stack: Vec<u32> = Vec::with_capacity(32);
        let mut scratch = Scratch::default();
        // the input faces under t are connected: start from one of them, found around
        // the first corner (if they are not, the cover is incomplete and the caller uses
        // another method)
        let mut first = None;
        for &g in self.input.faces_of(t[0]) {
            seen.insert(g);
            let p = self.input.tris[g as usize].map(|w| self.p(w));
            let piece = frame.piece(p, tol, &mut scratch);
            if !matches!(piece, Piece::Disjoint) {
                first = Some((g, piece));
                break;
            }
        }
        let Some((g0, piece0)) = first else {
            return false;
        };
        let mut pending = Some((g0, piece0));
        loop {
            let (g, piece) = match pending.take() {
                Some(x) => x,
                None => match stack.pop() {
                    Some(g) => {
                        let p = self.input.tris[g as usize].map(|w| self.p(w));
                        (g, frame.piece(p, tol, &mut scratch))
                    }
                    None => break,
                },
            };
            match piece {
                Piece::Disjoint => continue,
                Piece::Far => {}
                Piece::Area(a) => covered += a,
            }
            if seen.len() > WALK_LIMIT {
                return false;
            }
            for &h in &self.input.nbr[g as usize] {
                if h != NONE && seen.insert(h) {
                    stack.push(h);
                }
            }
        }
        (covered - frame.area).abs() <= 1e-7 * frame.area
    }

    /// Exact certification of a new triangle `t` against the input faces `cands`, by
    /// projection on the plane of `t`.
    ///
    /// Each input face is projected on the plane of `t` and clipped by `t`. On a clipped
    /// piece, the gap between `t` and the input face (along the normal of `t`) is linear,
    /// so its maximum is at a corner of the piece. If the pieces whose gap is within `tol`
    /// cover `t` exactly (their areas add up to the area of `t`), every point of `t` is
    /// within `tol` of the input surface. Returns `false` when this cannot be shown (a fold,
    /// a gap, a far part of the surface): the caller then uses `surface_ok`.
    fn surface_ok_projected(&self, t: [u32; 3], cands: &[Cand], tol: f64) -> bool {
        let Some(frame) = Frame::new(t.map(|w| self.p(w))) else {
            return false;
        };
        // 3D box of t, grown by tol: faces entirely outside cannot be within tol of it
        let (blo, bhi) = frame.box3(tol);
        let mut covered = 0.0f64;
        let mut scratch = Scratch::default();
        for c in cands {
            if (0..3).any(|k| c.hi[k] < blo[k] || c.lo[k] > bhi[k]) {
                continue;
            }
            if let Piece::Area(a) = frame.piece(c.p, tol, &mut scratch) {
                covered += a;
            }
        }
        (covered - frame.area).abs() <= 1e-7 * frame.area
    }

    /// Is the whole triangle `t` (whose corners are input vertices) within `tol` of the
    /// input surface?
    ///
    /// The distance to one triangle is a convex function, so a cell of `t` is certified
    /// when its three corners are within `tol` of a single input triangle. Otherwise the
    /// cell is split in four, down to `MAX_DEPTH`; cells of the last level are accepted
    /// when their corners are within `tol` of the input surface.
    fn surface_ok(&self, t: [u32; 3], tol: f64) -> bool {
        let tol2 = tol * tol;
        #[derive(Clone, Copy)]
        struct Sv {
            p: [f64; 3],
            d2: f64,
            face: u32,
            corner: u32,
            id: u32,
        }
        let c = [0u32, 1, 2].map(|i| Sv {
            p: self.p(t[i as usize]),
            d2: 0.0,
            face: self
                .input
                .faces_of(t[i as usize])
                .first()
                .copied()
                .unwrap_or(NONE),
            corner: t[i as usize],
            id: i,
        });
        if c.iter().any(|s| s.face == NONE) {
            return false;
        }
        let tri = |g: u32| self.input.tris[g as usize].map(|w| self.p(w));
        let certified_by = |g: u32, cell: &[Sv; 3]| -> bool {
            let [a, b, c] = tri(g);
            cell.iter().all(|s| {
                s.d2 == 0.0 && s.corner != NONE && self.input.tris[g as usize].contains(&s.corner)
                    || dist2_point_tri(s.p, a, b, c) <= tol2
            })
        };
        // nearest input face of a cell edge midpoint: walk from the nearest faces of the
        // edge ends, and from every face around an end that is an input vertex (a walk
        // from a single face can stop in a local minimum across a sharp edge)
        let mid = |x: &Sv, y: &Sv| -> Sv {
            let p = [
                (x.p[0] + y.p[0]) * 0.5,
                (x.p[1] + y.p[1]) * 0.5,
                (x.p[2] + y.p[2]) * 0.5,
            ];
            let mut best = (f64::INFINITY, NONE);
            for s in [x, y] {
                let starts: &[u32] = if s.corner != NONE {
                    self.input.faces_of(s.corner)
                } else {
                    std::slice::from_ref(&s.face)
                };
                for &g in starts {
                    let r = self.walk(p, g);
                    if r.0 < best.0 {
                        best = r;
                    }
                    if best.0 <= tol2 {
                        break;
                    }
                }
                if best.0 <= tol2 {
                    break;
                }
            }
            Sv {
                p,
                d2: best.0,
                face: best.1,
                corner: NONE,
                id: 0,
            }
        };
        // each midpoint is shared by two cells: compute it once
        let mut cache: std::collections::HashMap<(u32, u32), Sv> = std::collections::HashMap::new();
        let mut next_id = 3u32;
        let mut mid_cached = |x: &Sv, y: &Sv| -> Sv {
            let key = (x.id.min(y.id), x.id.max(y.id));
            if let Some(s) = cache.get(&key) {
                return *s;
            }
            let mut s = mid(x, y);
            s.id = next_id;
            next_id += 1;
            cache.insert(key, s);
            s
        };
        // breadth first: a violation shows up at a coarse level, before any deep work
        let mut queue: std::collections::VecDeque<([Sv; 3], u32)> = [(c, 0)].into();
        while let Some((cell, depth)) = queue.pop_front() {
            if cell.iter().any(|s| s.d2 > tol2) {
                return false;
            }
            // the distance to a surface is 1-Lipschitz: every point of the cell is within
            // its radius (at most longest edge / sqrt 3) of a corner
            let longest2 = dot(sub(cell[1].p, cell[0].p), sub(cell[1].p, cell[0].p))
                .max(dot(sub(cell[2].p, cell[1].p), sub(cell[2].p, cell[1].p)))
                .max(dot(sub(cell[0].p, cell[2].p), sub(cell[0].p, cell[2].p)));
            let dmax = cell.iter().map(|s| s.d2).fold(0.0, f64::max).sqrt();
            if dmax + (longest2 / 3.0).sqrt() <= tol {
                continue;
            }
            // candidate input triangles: the nearest ones of the corners, and the faces
            // around the input vertices among the corners
            let mut ok = false;
            'cands: for s in &cell {
                if s.corner != NONE {
                    for &g in self.input.faces_of(s.corner) {
                        if certified_by(g, &cell) {
                            ok = true;
                            break 'cands;
                        }
                    }
                } else if certified_by(s.face, &cell) {
                    ok = true;
                    break;
                }
            }
            if ok || depth == MAX_DEPTH {
                continue;
            }
            let [a, b, c] = cell;
            let (ab, bc, ca) = (mid_cached(&a, &b), mid_cached(&b, &c), mid_cached(&c, &a));
            queue.push_back(([a, ab, ca], depth + 1));
            queue.push_back(([ab, b, bc], depth + 1));
            queue.push_back(([ca, bc, c], depth + 1));
            queue.push_back(([ab, bc, ca], depth + 1));
        }
        true
    }

    /// Error bound, both ways, cheapest test first:
    /// 1. input -> output: `u` and every input vertex owned by the faces of `u` must be
    ///    within `tol` of the new faces (or of the unchanged faces of `v`);
    /// 2. output -> input: every re-attached face must be within `tol` of the input
    ///    surface (`surface_ok`).
    ///
    /// With `plan`, records the new owners of the removed vertices.
    fn error_ok(&self, u: u32, v: u32, tol: f64, mut plan: Option<&mut Plan>) -> bool {
        let tol2 = tol * tol;
        let pv = self.p(v);
        let fu = self.faces_of(u);
        let mut targets: Vec<(u32, [[f64; 3]; 3])> = Vec::with_capacity(24);
        let mut new_faces: Vec<[u32; 3]> = Vec::with_capacity(12);
        for &f in fu {
            let t = self.tris[f as usize];
            if !t.contains(&v) {
                let nt = t.map(|w| if w == u { v } else { w });
                new_faces.push(nt);
                targets.push((f, t.map(|w| if w == u { pv } else { self.p(w) })));
            }
        }
        for &f in self.faces_of(v) {
            let t = self.tris[f as usize];
            if !t.contains(&u) {
                targets.push((f, t.map(|w| self.p(w))));
            }
        }
        let closest = |q: [f64; 3]| -> (f64, u32) {
            let mut best = (f64::INFINITY, NONE);
            for &(f, [a, b, c]) in &targets {
                let d = dist2_point_tri(q, a, b, c);
                if d < best.0 {
                    best = (d, f);
                    if d == 0.0 {
                        break;
                    }
                }
            }
            best
        };
        for p in std::iter::once(u).chain(fu.iter().flat_map(|&f| self.owned(f))) {
            let (d, f) = closest(self.p(p));
            if d > tol2 {
                return false;
            }
            if let Some(pl) = plan.as_deref_mut() {
                pl.owners.push((p, f));
            }
        }
        // input faces that may lie under the new faces: those around u, its ring and the
        // removed vertices owned by the faces of u and v; if that is not enough to certify
        // a face, also those owned by the faces around the ring, then the cell method
        let gather = |wide: bool| -> Vec<Cand> {
            let mut verts: Vec<u32> = Vec::with_capacity(64);
            verts.push(u);
            for &f in fu {
                verts.extend_from_slice(&self.tris[f as usize]);
            }
            let ring_len = verts.len();
            if wide {
                for i in 0..ring_len {
                    for &f in self.faces_of(verts[i]) {
                        verts.extend(self.owned(f));
                    }
                }
            } else {
                for &f in fu.iter().chain(self.faces_of(v)) {
                    verts.extend(self.owned(f));
                }
            }
            verts.sort_unstable();
            verts.dedup();
            let mut cands: Vec<u32> = verts
                .iter()
                .flat_map(|&w| self.input.faces_of(w).iter().copied())
                .collect();
            cands.sort_unstable();
            cands.dedup();
            // coordinates and boxes in one contiguous buffer: every new face scans them
            cands
                .iter()
                .map(|&g| {
                    let p = self.input.tris[g as usize].map(|w| self.p(w));
                    let mut lo = p[0];
                    let mut hi = p[0];
                    for q in &p[1..] {
                        for k in 0..3 {
                            lo[k] = lo[k].min(q[k]);
                            hi[k] = hi[k].max(q[k]);
                        }
                    }
                    Cand { p, lo, hi }
                })
                .collect::<Vec<Cand>>()
        };
        // cheapest first: the walk under each new face; then gathered candidates (near,
        // then wide); then the cell method
        let mut near: Option<Vec<Cand>> = None;
        let mut wide: Option<Vec<Cand>> = None;
        new_faces.iter().all(|&t| {
            self.surface_ok_walk(t, tol)
                || self.surface_ok_projected(t, near.get_or_insert_with(|| gather(false)), tol)
                || self.surface_ok_projected(t, wide.get_or_insert_with(|| gather(true)), tol)
                || self.surface_ok(t, tol)
        })
    }

    /// Is `u` itself within `tol` of the surface after the collapse u -> v? A free lower
    /// bound of the error, used to rank candidates before the full check.
    fn u_close(&self, u: u32, v: u32, tol2: f64) -> bool {
        let (pu, pv) = (self.p(u), self.p(v));
        let near = |f: u32, moved: bool| {
            let t = self.tris[f as usize];
            let [a, b, c] = t.map(|w| if moved && w == u { pv } else { self.p(w) });
            dist2_point_tri(pu, a, b, c) <= tol2
        };
        self.faces_of(u)
            .iter()
            .any(|&f| !self.tris[f as usize].contains(&v) && near(f, true))
            || self
                .faces_of(v)
                .iter()
                .any(|&f| !self.tris[f as usize].contains(&u) && near(f, false))
    }

    /// Best candidate collapse of u by the cheap tests (topology, flips, quality, distance
    /// of u), skipping the `skip` best ones (they failed the full error check): (cost, v).
    fn best_collapse(&self, u: u32, skip: u8, prm: &Ctx) -> Option<(f32, u32)> {
        if !self.valive[u as usize] || self.kind[u as usize] != FREE {
            return None;
        }
        let fu = self.faces_of(u);
        let mut ring_u = Vec::with_capacity(12);
        self.ring(u, &mut ring_u);
        if fu.len() < 3 || ring_u.len() != fu.len() {
            return None; // not a single closed fan
        }
        let qu = quad64(&self.quad[u as usize]);
        let mut cands: Vec<(f64, u32)> = ring_u
            .iter()
            .filter(|&&v| self.kind[v as usize] != SINGULAR)
            .map(|&v| {
                (
                    quad_shift(&qu, sub(self.p(v), self.p(u)))[9]
                        + f64::from(self.quad[v as usize][9]),
                    v,
                )
            })
            .collect();
        cands.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
        let tol2 = prm.tol * prm.tol;
        let mut ring_v = Vec::with_capacity(12);
        let mut seen = 0u8;
        for (cost, v) in cands {
            if self.topo_ok(u, v, &ring_u, &mut ring_v)
                && self.geom_ok(u, v, prm.cos_max, prm.min_q)
                && self.u_close(u, v, tol2)
            {
                if seen == skip {
                    return Some((cost.max(0.0) as f32, v));
                }
                seen += 1;
            }
        }
        None
    }
}

struct Ctx {
    cos_max: f64,
    min_q: f64,
    tol: f64,
}

/// A small set of u32 (open addressing, linear probing), cleared by dropping it.
struct SmallSet {
    slots: Vec<u32>,
    len: usize,
}

impl SmallSet {
    fn new() -> Self {
        SmallSet {
            slots: vec![NONE; 64],
            len: 0,
        }
    }

    /// Inserts `x` (not NONE); returns `false` if it was already there.
    fn insert(&mut self, x: u32) -> bool {
        if 2 * (self.len + 1) > self.slots.len() {
            let grown = vec![NONE; self.slots.len() * 2];
            let old = std::mem::replace(&mut self.slots, grown);
            self.len = 0;
            for y in old.into_iter().filter(|&y| y != NONE) {
                self.insert(y);
            }
        }
        let mask = self.slots.len() - 1;
        let mut i = (x.wrapping_mul(0x9E37_79B1) >> 7) as usize & mask;
        loop {
            match self.slots[i] {
                NONE => {
                    self.slots[i] = x;
                    self.len += 1;
                    return true;
                }
                y if y == x => return false,
                _ => i = (i + 1) & mask,
            }
        }
    }

    fn len(&self) -> usize {
        self.len
    }
}

/// Max number of input faces visited by `Mesh::surface_ok_walk` for one new face.
const WALK_LIMIT: usize = 4096;

/// A new triangle in its own plane: origin at its first corner, `e1` along its first
/// edge, `n` its unit normal (so its corners are counterclockwise in 2D).
struct Frame {
    p0: [f64; 3],
    e1: [f64; 3],
    e2: [f64; 3],
    n: [f64; 3],
    tri: [[f64; 2]; 3],
    lo: [f64; 2],
    hi: [f64; 2],
    area: f64,
    corners: [[f64; 3]; 3],
}

/// What an input face contributes to the cover of a new triangle.
enum Piece {
    /// Its projection does not overlap the triangle.
    Disjoint,
    /// It overlaps, but is seen from behind, or the gap exceeds the tolerance somewhere.
    Far,
    /// Area of the overlap, where the gap is within the tolerance.
    Area(f64),
}

#[derive(Default)]
struct Scratch {
    poly: Vec<[f64; 2]>,
    next: Vec<[f64; 2]>,
}

#[inline]
fn cross2(a: [f64; 2], b: [f64; 2], c: [f64; 2]) -> f64 {
    (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
}

impl Frame {
    fn new(corners: [[f64; 3]; 3]) -> Option<Frame> {
        let [p0, p1, p2] = corners;
        let nrm = cross(sub(p1, p0), sub(p2, p0));
        let area2 = norm(nrm);
        if area2.is_nan() || area2 <= 0.0 {
            return None;
        }
        let n = [nrm[0] / area2, nrm[1] / area2, nrm[2] / area2];
        let d = sub(p1, p0);
        let l = norm(d);
        let e1 = [d[0] / l, d[1] / l, d[2] / l];
        let e2 = cross(n, e1);
        let mut f = Frame {
            p0,
            e1,
            e2,
            n,
            tri: [[0.0; 2]; 3],
            lo: [0.0; 2],
            hi: [0.0; 2],
            area: 0.0,
            corners,
        };
        f.tri = corners.map(|q| f.to2(q).0);
        f.lo = [
            f.tri.iter().map(|q| q[0]).fold(f64::INFINITY, f64::min),
            f.tri.iter().map(|q| q[1]).fold(f64::INFINITY, f64::min),
        ];
        f.hi = [
            f.tri.iter().map(|q| q[0]).fold(f64::NEG_INFINITY, f64::max),
            f.tri.iter().map(|q| q[1]).fold(f64::NEG_INFINITY, f64::max),
        ];
        f.area = 0.5 * cross2(f.tri[0], f.tri[1], f.tri[2]);
        Some(f)
    }

    #[inline]
    fn to2(&self, q: [f64; 3]) -> ([f64; 2], f64) {
        let d = sub(q, self.p0);
        ([dot(d, self.e1), dot(d, self.e2)], dot(d, self.n))
    }

    fn box3(&self, tol: f64) -> ([f64; 3], [f64; 3]) {
        let mut lo = [f64::INFINITY; 3];
        let mut hi = [f64::NEG_INFINITY; 3];
        for p in &self.corners {
            for k in 0..3 {
                lo[k] = lo[k].min(p[k] - tol);
                hi[k] = hi[k].max(p[k] + tol);
            }
        }
        (lo, hi)
    }

    /// The piece of the triangle covered by the input face `op`. On a piece, the gap
    /// between the triangle and the input face (along `n`) is linear: it is within
    /// `tol` everywhere if it is at the corners of the piece.
    fn piece(&self, op: [[f64; 3]; 3], tol: f64, s: &mut Scratch) -> Piece {
        let qh = op.map(|w| self.to2(w));
        let q = qh.map(|x| x.0);
        let h = qh.map(|x| x.1);
        if q.iter().all(|a| a[0] < self.lo[0])
            || q.iter().all(|a| a[0] > self.hi[0])
            || q.iter().all(|a| a[1] < self.lo[1])
            || q.iter().all(|a| a[1] > self.hi[1])
        {
            return Piece::Disjoint;
        }
        let tri = &self.tri;
        // separating edge: the projected face is outside one edge of the triangle
        if (0..3).any(|k| {
            let (a, b) = (tri[k], tri[(k + 1) % 3]);
            q.iter().all(|&c| cross2(a, b, c) <= 0.0)
        }) {
            return Piece::Disjoint;
        }
        let area_o = cross2(q[0], q[1], q[2]);
        if area_o.is_nan() || area_o <= 0.0 {
            return Piece::Far; // seen edge-on or from behind: it covers nothing
        }
        // fast path: the projected face lies inside the triangle
        let inside = |c: [f64; 2]| {
            cross2(tri[0], tri[1], c) >= 0.0
                && cross2(tri[1], tri[2], c) >= 0.0
                && cross2(tri[2], tri[0], c) >= 0.0
        };
        if q.iter().all(|&c| inside(c)) {
            return if h.iter().all(|x| x.abs() <= tol) {
                Piece::Area(0.5 * area_o)
            } else {
                Piece::Far
            };
        }
        // clip the triangle by the three half-planes of the face (Sutherland-Hodgman)
        let (poly, next) = (&mut s.poly, &mut s.next);
        poly.clear();
        poly.extend_from_slice(tri);
        for k in 0..3 {
            let (a, b) = (q[k], q[(k + 1) % 3]);
            next.clear();
            for i in 0..poly.len() {
                let (c, d) = (poly[i], poly[(i + 1) % poly.len()]);
                let (sc, sd) = (cross2(a, b, c), cross2(a, b, d));
                if sc >= 0.0 {
                    next.push(c);
                }
                if (sc >= 0.0) != (sd >= 0.0) {
                    let tt = sc / (sc - sd);
                    next.push([c[0] + (d[0] - c[0]) * tt, c[1] + (d[1] - c[1]) * tt]);
                }
            }
            std::mem::swap(poly, next);
            if poly.len() < 3 {
                return Piece::Disjoint;
            }
        }
        let mut a = 0.0;
        for i in 1..poly.len() - 1 {
            a += 0.5 * cross2(poly[0], poly[i], poly[i + 1]);
        }
        if a.is_nan() || a <= 0.0 {
            return Piece::Disjoint;
        }
        let gap_ok = poly.iter().all(|&c| {
            let b0 = cross2(q[1], q[2], c) / area_o;
            let b1 = cross2(q[2], q[0], c) / area_o;
            let b2 = 1.0 - b0 - b1;
            (b0 * h[0] + b1 * h[1] + b2 * h[2]).abs() <= tol
        });
        if gap_ok {
            Piece::Area(a)
        } else {
            Piece::Far
        }
    }
}

/// An input face near a collapse: its corners and bounding box.
struct Cand {
    p: [[f64; 3]; 3],
    lo: [f64; 3],
    hi: [f64; 3],
}

#[derive(Default)]
struct Plan {
    owners: Vec<(u32, u32)>,
}

/// Max subdivision depth of a new triangle when certifying its distance to the input
/// surface (see `Mesh::surface_ok`). Cells of the last level are checked at their corners.
const MAX_DEPTH: u32 = 6;

/// Number of targets of a vertex that get the full error check (in cost order).
const MAX_ERROR_CHECKS: usize = 3;

const FREE: u8 = 0;
/// On an open border: never removed, but other vertices may collapse onto it.
const BORDER: u8 = 1;
/// Non-manifold, inconsistently oriented, or several fans: never touched.
const SINGULAR: u8 = 2;

/// Classify every vertex by walking around its fan of faces.
fn vertex_kinds(topo: &Topo, tris: &[[u32; 3]], nv: usize) -> Vec<u8> {
    (0..nv as u32)
        .into_par_iter()
        .map(|v| {
            let fs = topo.faces_of(v);
            if fs.is_empty() {
                return SINGULAR;
            }
            let pos = |f: u32| tris[f as usize].iter().position(|&x| x == v);
            // forward walk: across edge (v, t[k+1])
            let start = fs[0];
            let mut f = start;
            let mut seen = 1usize;
            let mut closed = false;
            loop {
                let Some(k) = pos(f) else { return SINGULAR };
                let g = topo.nbr[f as usize][k];
                if g == NONE {
                    break;
                }
                if g == start {
                    closed = true;
                    break;
                }
                seen += 1;
                if seen > fs.len() {
                    return SINGULAR;
                }
                f = g;
            }
            if closed {
                return if seen == fs.len() && fs.len() >= 3 {
                    FREE
                } else {
                    SINGULAR
                };
            }
            // open fan: walk backwards from the start, across edge (t[k+2], v)
            let mut f = start;
            loop {
                let Some(k) = pos(f) else { return SINGULAR };
                let g = topo.nbr[f as usize][(k + 2) % 3];
                if g == NONE {
                    break;
                }
                seen += 1;
                if seen > fs.len() {
                    return SINGULAR;
                }
                f = g;
            }
            if seen == fs.len() {
                BORDER
            } else {
                SINGULAR
            }
        })
        .collect()
}

/// Spread the 21 low bits of `x` to every third bit.
fn spread3(x: u64) -> u64 {
    let mut x = x & 0x1f_ffff;
    x = (x | (x << 32)) & 0x001f_0000_0000_ffff;
    x = (x | (x << 16)) & 0x001f_0000_ff00_00ff;
    x = (x | (x << 8)) & 0x100f_00f0_0f00_f00f;
    x = (x | (x << 4)) & 0x10c3_0c30_c30c_30c3;
    x = (x | (x << 2)) & 0x1249_2492_4924_9249;
    x
}

/// Mesh reordered along a Morton (Z-order) curve, with the maps back to the input.
struct Ordered {
    pts: Vec<[f64; 3]>,
    tris: Vec<[u32; 3]>,
    old_vertex: Vec<u32>,
    old_face: Vec<u32>,
}

fn check_input(pts: &[[f64; 3]], tris: &[[u32; 3]]) -> Result<(), String> {
    let nv = pts.len();
    if nv >= NONE as usize || tris.len() * 3 >= NONE as usize {
        return Err("mesh too large for 32-bit indices".into());
    }
    if let Some(bad) = tris
        .par_iter()
        .find_any(|t| t.iter().any(|&v| v as usize >= nv))
    {
        return Err(format!("face {:?} references a vertex out of range", bad));
    }
    Ok(())
}

/// Vertices and faces close in space end up close in memory: the work is dominated by
/// memory accesses to the neighbourhood of each collapse.
fn morton_order(pts: &[[f64; 3]], tris: &[[u32; 3]]) -> Ordered {
    let nv = pts.len();
    // Morton order of the vertices
    let (lo, hi) = pts
        .par_iter()
        .fold(
            || ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]),
            |(mut lo, mut hi), p| {
                for k in 0..3 {
                    lo[k] = lo[k].min(p[k]);
                    hi[k] = hi[k].max(p[k]);
                }
                (lo, hi)
            },
        )
        .reduce(
            || ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]),
            |a, b| {
                (
                    [a.0[0].min(b.0[0]), a.0[1].min(b.0[1]), a.0[2].min(b.0[2])],
                    [a.1[0].max(b.1[0]), a.1[1].max(b.1[1]), a.1[2].max(b.1[2])],
                )
            },
        );
    let ext = (0..3).map(|k| hi[k] - lo[k]).fold(0.0f64, f64::max);
    let scale = if ext > 0.0 {
        ((1u64 << 21) - 1) as f64 / ext
    } else {
        0.0
    };
    let mut order: Vec<(u64, u32)> = pts
        .par_iter()
        .enumerate()
        .map(|(i, p)| {
            let c = |k: usize| ((p[k] - lo[k]) * scale) as u64;
            (
                spread3(c(0)) | (spread3(c(1)) << 1) | (spread3(c(2)) << 2),
                i as u32,
            )
        })
        .collect();
    order.par_sort_unstable();
    let old_of_new: Vec<u32> = order.iter().map(|&(_, i)| i).collect();
    drop(order);
    let mut new_of_old = vec![0u32; nv];
    for (n, &o) in old_of_new.iter().enumerate() {
        new_of_old[o as usize] = n as u32;
    }
    let pts2: Vec<[f64; 3]> = old_of_new.par_iter().map(|&o| pts[o as usize]).collect();
    // faces in the order of their smallest (new) vertex
    let mut forder: Vec<(u32, u32)> = tris
        .par_iter()
        .enumerate()
        .map(|(f, t)| {
            let m = t.iter().map(|&v| new_of_old[v as usize]).min().unwrap_or(0);
            (m, f as u32)
        })
        .collect();
    forder.par_sort_unstable();
    let old_face: Vec<u32> = forder.iter().map(|&(_, f)| f).collect();
    drop(forder);
    let tris2: Vec<[u32; 3]> = old_face
        .par_iter()
        .map(|&f| tris[f as usize].map(|v| new_of_old[v as usize]))
        .collect();
    drop(new_of_old);
    Ordered {
        pts: pts2,
        tris: tris2,
        old_vertex: old_of_new,
        old_face,
    }
}

fn run_ordered(o: Ordered, prm: &DecimateParams) -> Result<DecimateOutput, String> {
    let mut out = decimate_ordered(&o.pts, &o.tris, prm)?;
    for v in out.vertex_ids.iter_mut() {
        *v = o.old_vertex[*v as usize];
    }
    for f in out.face_ids.iter_mut() {
        *f = o.old_face[*f as usize];
    }
    Ok(out)
}

/// Decimate within `prm.max_error` (see the module documentation).
pub fn decimate(
    pts: &[[f64; 3]],
    tris: &[[u32; 3]],
    prm: &DecimateParams,
) -> Result<DecimateOutput, String> {
    check_input(pts, tris)?;
    run_ordered(morton_order(pts, tris), prm)
}

/// Like `decimate`, but takes the mesh, and frees it once reordered.
pub fn decimate_owned(
    pts: Vec<[f64; 3]>,
    tris: Vec<[u32; 3]>,
    prm: &DecimateParams,
) -> Result<DecimateOutput, String> {
    check_input(&pts, &tris)?;
    let o = morton_order(&pts, &tris);
    drop(tris);
    drop(pts);
    run_ordered(o, prm)
}

fn decimate_ordered(
    pts: &[[f64; 3]],
    tris: &[[u32; 3]],
    prm: &DecimateParams,
) -> Result<DecimateOutput, String> {
    let nv = pts.len();
    let nf = tris.len();
    if nv >= NONE as usize || nf * 3 >= NONE as usize {
        return Err("mesh too large for 32-bit indices".into());
    }
    if let Some(bad) = tris
        .par_iter()
        .find_any(|t| t.iter().any(|&v| v as usize >= nv))
    {
        return Err(format!("face {:?} references a vertex out of range", bad));
    }
    if prm.max_error.is_nan() || prm.max_error < 0.0 {
        return Err("max_error must be >= 0".into());
    }
    let mut stats = DecimateStats {
        vertices_in: nv,
        faces_in: nf,
        ..Default::default()
    };

    let topo = Topo::build(pts, tris);
    let (kind, quad) = {
        let kind = vertex_kinds(&topo, tris, nv);
        let quad: Vec<Quad> = (0..nv as u32)
            .into_par_iter()
            .map(|v| {
                let mut q = [0.0; 10];
                let o = pts[v as usize];
                for &f in topo.faces_of(v) {
                    let t = tris[f as usize];
                    let [a, b, c] = t.map(|w| pts[w as usize]);
                    q = quad_add(&q, &quad_of_face(a, b, c, o));
                }
                quad32(&q)
            })
            .collect();
        (kind, quad)
    };
    stats.fixed_vertices = kind.iter().filter(|&&k| k != FREE).count();

    let mut m = Mesh {
        pts,
        tris: tris.to_vec(),
        falive: vec![true; nf],
        face_src: (0..nf as u32).collect(),
        valive: vec![true; nv],
        kind,
        quad,
        owned_head: vec![NONE; nf],
        owned_next: vec![NONE; nv],
        input: topo,
        vf_off: Vec::new(),
        vf: Vec::new(),
    };
    // vertices used by no face are dropped (they are not part of the surface)
    let ctx = Ctx {
        cos_max: prm
            .max_normal_change_deg
            .clamp(0.0, 180.0)
            .to_radians()
            .cos(),
        min_q: prm.min_quality,
        tol: prm.max_error,
    };

    let mut faces_alive = nf;
    // vertices to (re-)evaluate, and vertices that have a candidate collapse: kept as
    // lists, so that the work of a round follows what changed, not the size of the mesh
    let mut dirty = vec![true; nv];
    let mut dirty_list: Vec<u32> = (0..nv as u32).collect();
    let mut cand: Vec<(f32, u32)> = vec![(0.0, NONE); nv];
    let mut in_cands = vec![false; nv];
    let mut cand_list: Vec<u32> = Vec::new();
    // number of candidates of each vertex that failed the full error check, since its
    // neighbourhood last changed
    let mut skip: Vec<u8> = vec![0; nv];
    let mut stamp: Vec<u32> = vec![0; nv];
    let mut ring_a = Vec::new();
    let mut list: Vec<(f32, u32)> = Vec::new();

    for round in 1..=prm.max_rounds as u32 {
        if prm.target_faces > 0 && faces_alive <= prm.target_faces {
            break;
        }
        m.compact(faces_alive);
        m.rebuild();
        // evaluate the vertices whose neighbourhood changed
        let todo = std::mem::take(&mut dirty_list);
        let evals: Vec<(f32, u32)> = todo
            .par_iter()
            .map(|&u| {
                m.best_collapse(u, skip[u as usize], &ctx)
                    .unwrap_or((0.0, NONE))
            })
            .collect();
        for (&u, e) in todo.iter().zip(evals) {
            cand[u as usize] = e;
            dirty[u as usize] = false;
            if e.1 != NONE && !in_cands[u as usize] {
                in_cands[u as usize] = true;
                cand_list.push(u);
            }
        }
        cand_list.retain(|&u| {
            let keep = cand[u as usize].1 != NONE && m.valive[u as usize];
            in_cands[u as usize] = keep;
            keep
        });
        if cand_list.is_empty() {
            break;
        }
        list.clear();
        list.extend(cand_list.iter().map(|&u| (cand[u as usize].0, u)));
        list.par_sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));

        // independent set: closed one-rings pairwise disjoint
        let mut accepted: Vec<(u32, u32)> = Vec::new();
        let mut budget = if prm.target_faces > 0 {
            faces_alive - prm.target_faces
        } else {
            usize::MAX
        };
        for &(_, u) in &list {
            if budget < 2 {
                break;
            }
            if stamp[u as usize] == round {
                continue;
            }
            m.ring(u, &mut ring_a);
            if ring_a.iter().any(|&w| stamp[w as usize] == round) {
                continue;
            }
            stamp[u as usize] = round;
            for &w in &ring_a {
                stamp[w as usize] = round;
            }
            accepted.push((u, cand[u as usize].1));
            budget -= 2;
        }
        if accepted.is_empty() {
            break;
        }
        stats.rounds = round as usize;

        // full validation and new owners of the points of the changed faces, computed
        // before any change (the collapses of a round do not interfere)
        let plans: Vec<Option<Plan>> = accepted
            .par_iter()
            .map(|&(u, v)| {
                let mut ring_u = Vec::new();
                let mut ring_v = Vec::new();
                m.ring(u, &mut ring_u);
                let mut plan = Plan::default();
                let ok = m.topo_ok(u, v, &ring_u, &mut ring_v)
                    && m.geom_ok(u, v, ctx.cos_max, ctx.min_q)
                    && m.error_ok(u, v, ctx.tol, Some(&mut plan));
                ok.then_some(plan)
            })
            .collect();

        let mark = |w: u32, dirty: &mut Vec<bool>, list: &mut Vec<u32>| {
            if !dirty[w as usize] {
                dirty[w as usize] = true;
                list.push(w);
            }
        };
        for (&(u, v), plan) in accepted.iter().zip(plans) {
            let Some(plan) = plan else {
                // failed the full check: try the next candidate of u (at most
                // MAX_ERROR_CHECKS of them until its neighbourhood changes)
                skip[u as usize] = skip[u as usize].saturating_add(1);
                if (skip[u as usize] as usize) < MAX_ERROR_CHECKS {
                    mark(u, &mut dirty, &mut dirty_list);
                } else {
                    cand[u as usize] = (0.0, NONE);
                }
                continue;
            };
            // re-evaluate the vertices whose faces change; the others keep their cached
            // candidate, re-validated in full before it is applied
            m.ring(u, &mut ring_a);
            for &w in &ring_a {
                mark(w, &mut dirty, &mut dirty_list);
                skip[w as usize] = 0;
            }
            for i in m.vf_off[u as usize]..m.vf_off[u as usize + 1] {
                let f = m.vf[i as usize] as usize;
                // every point owned by the faces of u gets a new owner (in the plan)
                m.owned_head[f] = NONE;
                let t = &mut m.tris[f];
                if t.contains(&v) {
                    m.falive[f] = false;
                    faces_alive -= 1;
                } else {
                    for w in t.iter_mut() {
                        if *w == u {
                            *w = v;
                        }
                    }
                }
            }
            let moved = quad_shift(&quad64(&m.quad[u as usize]), sub(m.p(v), m.p(u)));
            m.quad[v as usize] = quad32(&quad_add(&moved, &quad64(&m.quad[v as usize])));
            m.valive[u as usize] = false;
            cand[u as usize] = (0.0, NONE);
            for (p, f) in plan.owners {
                m.owned_next[p as usize] = m.owned_head[f as usize];
                m.owned_head[f as usize] = p;
            }
            stats.collapses += 1;
        }
    }

    // ------------------------------------------------------------ assemble
    let alive: Vec<u32> = (0..m.tris.len() as u32)
        .filter(|&f| m.falive[f as usize])
        .collect();
    let face_ids: Vec<u32> = alive.iter().map(|&f| m.face_src[f as usize]).collect();
    let mut remap = vec![NONE; nv];
    for &f in &alive {
        for &v in &m.tris[f as usize] {
            remap[v as usize] = 0;
        }
    }
    let mut vertex_ids = Vec::new();
    for (v, r) in remap.iter_mut().enumerate() {
        if *r == 0 {
            *r = vertex_ids.len() as u32;
            vertex_ids.push(v as u32);
        }
    }
    let faces: Vec<[u32; 3]> = alive
        .par_iter()
        .map(|&f| m.tris[f as usize].map(|v| remap[v as usize]))
        .collect();
    let points: Vec<[f64; 3]> = vertex_ids.par_iter().map(|&v| pts[v as usize]).collect();
    stats.vertices_out = points.len();
    stats.faces_out = faces.len();
    Ok(DecimateOutput {
        points,
        faces,
        vertex_ids,
        face_ids,
        stats,
    })
}

// ---------------------------------------------------------------- tests
#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    fn check_closed(faces: &[[u32; 3]]) {
        let mut m: HashMap<(u32, u32), i32> = HashMap::new();
        for t in faces {
            for k in 0..3 {
                *m.entry((t[k], t[(k + 1) % 3])).or_default() += 1;
            }
        }
        for (&(a, b), &c) in &m {
            assert_eq!(c, 1, "directed edge used twice");
            assert_eq!(m.get(&(b, a)), Some(&1), "open edge");
        }
    }

    /// Height field z = f(x, y) on a closed box, n x n cells on every side.
    fn bumpy_box(n: usize) -> (Vec<[f64; 3]>, Vec<[u32; 3]>) {
        let (p, t) = crate::core::tests::grid_box(n);
        let p = p
            .into_iter()
            .map(|q| {
                if q[2] > 0.999 {
                    [
                        q[0],
                        q[1],
                        1.0 + 0.2 * (3.0 * q[0]).sin() * (2.0 * q[1]).cos(),
                    ]
                } else {
                    q
                }
            })
            .collect();
        (p, t)
    }

    #[test]
    fn flat_box_decimates_to_12() {
        let (p, t) = crate::core::tests::grid_box(12);
        let out = decimate(
            &p,
            &t,
            &DecimateParams {
                max_error: 1e-9,
                ..Default::default()
            },
        )
        .unwrap();
        check_closed(&out.faces);
        assert_eq!(out.faces.len(), 12, "{:?}", out.stats);
    }

    #[test]
    fn error_bound_is_respected() {
        let (p, t) = bumpy_box(24);
        let tol = 0.01;
        let out = decimate(
            &p,
            &t,
            &DecimateParams {
                max_error: tol,
                ..Default::default()
            },
        )
        .unwrap();
        check_closed(&out.faces);
        assert!(out.faces.len() < t.len() / 4, "{:?}", out.stats);
        for q in &p {
            let d = out
                .faces
                .iter()
                .map(|f| {
                    let [a, b, c] = f.map(|v| out.points[v as usize]);
                    dist2_point_tri(*q, a, b, c)
                })
                .fold(f64::INFINITY, f64::min)
                .sqrt();
            assert!(d <= tol * (1.0 + 1e-9), "distance {d} > {tol}");
        }
    }

    #[test]
    fn target_faces_stops_early() {
        let (p, t) = bumpy_box(16);
        let prm = DecimateParams {
            max_error: 1.0,
            target_faces: 500,
            ..Default::default()
        };
        let out = decimate(&p, &t, &prm).unwrap();
        check_closed(&out.faces);
        assert!(
            out.faces.len() >= 500 && out.faces.len() < 600,
            "{}",
            out.faces.len()
        );
    }

    #[test]
    fn point_triangle_distance() {
        let (a, b, c) = ([0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]);
        assert!((dist2_point_tri([0.2, 0.2, 2.0], a, b, c) - 4.0).abs() < 1e-12);
        assert!((dist2_point_tri([-1.0, 0.0, 0.0], a, b, c) - 1.0).abs() < 1e-12);
        assert!((dist2_point_tri([1.0, 1.0, 0.0], a, b, c) - 0.5).abs() < 1e-12);
    }
}
