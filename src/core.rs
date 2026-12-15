//! Core algorithm: detect planar patches, re-triangulate them with as few triangles as possible
//! while keeping every vertex shared with non-planar geometry, so the mesh stays watertight and
//! manifold.
//!
//! Pipeline
//! 1. vertex -> face adjacency (CSR) and face -> face neighbours across each edge
//! 2. region growing of coplanar faces into connected *patches* (seeded by largest faces)
//! 3. vertex classification: INTERIOR (only touches one patch, removable),
//!    CREASE (lies on a straight-ish line shared by exactly two patches), FIXED (everything else)
//! 4. crease straightening: Douglas-Peucker on each crease chain, done once globally so the two
//!    patches on either side of a crease always agree on which vertices disappear
//! 5. per patch, in parallel: constrained Delaunay triangulation of the patch outline in the
//!    patch plane, inside/outside by flood fill from the oriented boundary
//! 6. validation (area preserved, no duplicated / non-manifold edges). A patch that fails is
//!    re-run without its crease removals (and so are its neighbours), then left untouched.

use rayon::prelude::*;
use spade::handles::FixedVertexHandle;
use spade::{ConstrainedDelaunayTriangulation, Point2, Triangulation};
use std::collections::{HashMap, HashSet};

pub const NONE: u32 = u32::MAX;
/// Marks the faces that cannot be in a planar patch, while patches are grown.
const NOT_CAND: u32 = u32::MAX - 1;

const KIND_FIXED: u8 = 0;
const KIND_INTERIOR: u8 = 1;
const KIND_CREASE: u8 = 2;

#[derive(Clone, Debug)]
pub struct Params {
    /// Max angle (degrees) between a face normal and its patch seed normal.
    pub angle_tol_deg: f64,
    /// Max distance of any patch vertex to the patch plane. <= 0 means 1e-6 * bbox diagonal.
    pub dist_tol: f64,
    /// Max deviation allowed when straightening crease lines between two planar patches.
    /// < 0 means "same as dist_tol".
    pub crease_tol: f64,
    /// Straighten creases shared by two planar patches (e.g. wall/wall or wall/bottom).
    pub simplify_creases: bool,
    /// Only consider faces whose normal is horizontal (i.e. vertical walls).
    pub vertical_only: bool,
    /// Tolerance (degrees) for `vertical_only`.
    pub vertical_tol_deg: f64,
    /// Patches with fewer faces are ignored.
    pub min_patch_faces: usize,
}

impl Default for Params {
    fn default() -> Self {
        Params {
            angle_tol_deg: 0.5,
            dist_tol: -1.0,
            crease_tol: -1.0,
            simplify_creases: true,
            vertical_only: false,
            vertical_tol_deg: 1.0,
            min_patch_faces: 3,
        }
    }
}

#[derive(Clone, Debug, Default)]
pub struct Stats {
    pub vertices_in: usize,
    pub faces_in: usize,
    pub vertices_out: usize,
    pub faces_out: usize,
    pub planar_patches: usize,
    pub patches_simplified: usize,
    pub patches_unchanged: usize,
    pub patches_failed: usize,
    pub interior_vertices_removed: usize,
    pub crease_vertices_removed: usize,
    pub rounds: usize,
    pub dist_tol_used: f64,
}

pub struct Output {
    pub points: Vec<[f64; 3]>,
    pub faces: Vec<[u32; 3]>,
    /// For each output vertex, its index in the input.
    pub vertex_ids: Vec<u32>,
    /// For each output face, the input face it comes from (new faces: a face of the same patch).
    pub face_ids: Vec<u32>,
    pub stats: Stats,
}

// ---------------------------------------------------------------- small vector helpers
#[inline]
pub(crate) fn sub(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
#[inline]
pub(crate) fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}
#[inline]
pub(crate) fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
#[inline]
pub(crate) fn norm(a: [f64; 3]) -> f64 {
    dot(a, a).sqrt()
}
#[inline]
pub(crate) fn scale(a: [f64; 3], s: f64) -> [f64; 3] {
    [a[0] * s, a[1] * s, a[2] * s]
}
#[inline]
fn ekey(a: u32, b: u32) -> u64 {
    let (lo, hi) = if a < b { (a, b) } else { (b, a) };
    ((lo as u64) << 32) | hi as u64
}

fn point_segment_dist(p: [f64; 3], a: [f64; 3], b: [f64; 3]) -> f64 {
    let ab = sub(b, a);
    let l2 = dot(ab, ab);
    if l2 <= 0.0 {
        return norm(sub(p, a));
    }
    let t = (dot(sub(p, a), ab) / l2).clamp(0.0, 1.0);
    norm(sub(
        p,
        [a[0] + ab[0] * t, a[1] + ab[1] * t, a[2] + ab[2] * t],
    ))
}

// ---------------------------------------------------------------- mesh topology
pub(crate) struct Topo<'a> {
    pts: &'a [[f64; 3]],
    pub(crate) tris: &'a [[u32; 3]],
    /// Vertex -> faces table (CSR). Emptied by `build_light`, which keeps only one face
    /// and the number of faces of each vertex, and walks around vertices instead.
    vf_off: Vec<u32>,
    vf: Vec<u32>,
    v_face: Vec<u32>,
    v_deg: Vec<u8>,
    /// nbr[f][k] = face across edge (tris[f][k] -> tris[f][k+1]); NONE if border,
    /// non-manifold or inconsistently oriented.
    pub(crate) nbr: Vec<[u32; 3]>,
}

/// Max number of faces around a vertex for `Topo::fan`.
pub(crate) const MAX_FAN: usize = 64;

impl<'a> Topo<'a> {
    pub(crate) fn build(pts: &'a [[f64; 3]], tris: &'a [[u32; 3]]) -> Self {
        let nv = pts.len();
        let mut vf_off = vec![0u32; nv + 1];
        for t in tris {
            for &v in t {
                vf_off[v as usize + 1] += 1;
            }
        }
        for i in 0..nv {
            vf_off[i + 1] += vf_off[i];
        }
        let mut cursor: Vec<u32> = vf_off[..nv].to_vec();
        let mut vf = vec![0u32; tris.len() * 3];
        for (f, t) in tris.iter().enumerate() {
            for &v in t {
                let c = &mut cursor[v as usize];
                vf[*c as usize] = f as u32;
                *c += 1;
            }
        }
        drop(cursor);
        let mut topo = Topo {
            pts,
            tris,
            vf_off,
            vf,
            v_face: Vec::new(),
            v_deg: Vec::new(),
            nbr: Vec::new(),
        };
        let nbr: Vec<[u32; 3]> = tris
            .par_iter()
            .enumerate()
            .map(|(f, t)| {
                let mut r = [NONE; 3];
                for k in 0..3 {
                    let a = t[k];
                    let b = t[(k + 1) % 3];
                    if a == b {
                        continue;
                    }
                    let mut found = NONE;
                    let mut cnt = 0;
                    for &g in topo.faces_of(a) {
                        if g as usize == f {
                            continue;
                        }
                        let tg = tris[g as usize];
                        for j in 0..3 {
                            let (x, y) = (tg[j], tg[(j + 1) % 3]);
                            if x == b && y == a {
                                found = g;
                                cnt += 1;
                            } else if x == a && y == b {
                                cnt += 1; // same direction: inconsistent orientation
                            }
                        }
                    }
                    if cnt == 1 {
                        r[k] = found;
                    }
                }
                r
            })
            .collect();
        topo.nbr = nbr;
        topo
    }

    /// Like `build`, then drops the vertex -> faces table (12 bytes per face), keeping
    /// one face and the number of faces of each vertex (5 bytes per vertex).
    pub(crate) fn build_light(pts: &'a [[f64; 3]], tris: &'a [[u32; 3]]) -> Self {
        let mut t = Self::build(pts, tris);
        let nv = pts.len();
        t.v_face = (0..nv)
            .into_par_iter()
            .map(|v| {
                let (a, b) = (t.vf_off[v] as usize, t.vf_off[v + 1] as usize);
                if a < b {
                    t.vf[a]
                } else {
                    NONE
                }
            })
            .collect();
        t.v_deg = (0..nv)
            .into_par_iter()
            .map(|v| (t.vf_off[v + 1] - t.vf_off[v]).min(255) as u8)
            .collect();
        t.vf = Vec::new();
        t.vf_off = Vec::new();
        t
    }

    /// A face of vertex `v` (NONE if it has none).
    #[inline]
    pub(crate) fn first_face(&self, v: u32) -> u32 {
        if self.vf_off.is_empty() {
            self.v_face[v as usize]
        } else {
            self.faces_of(v).first().copied().unwrap_or(NONE)
        }
    }

    /// The faces of vertex `v`, in `buf`; `None` when they cannot all be reached by
    /// walking around `v` (open border, non-manifold or inconsistently oriented edge,
    /// several fans), or when there are more than `MAX_FAN`.
    pub(crate) fn fan(&self, v: u32, buf: &mut [u32; MAX_FAN]) -> Option<usize> {
        if !self.vf_off.is_empty() {
            let fs = self.faces_of(v);
            if fs.len() > MAX_FAN {
                return None;
            }
            buf[..fs.len()].copy_from_slice(fs);
            return Some(fs.len());
        }
        let deg = self.v_deg[v as usize] as usize;
        let start = self.v_face[v as usize];
        if start == NONE || deg > MAX_FAN {
            return None;
        }
        let pos = |f: u32| self.tris[f as usize].iter().position(|&x| x == v);
        let mut n = 0;
        let mut f = start;
        // forward, across edge (v, t[k+1]): back to the start for a closed fan
        loop {
            buf[n] = f;
            n += 1;
            let k = pos(f)?;
            let g = self.nbr[f as usize][k];
            if g == start {
                return (n == deg).then_some(n);
            }
            if g == NONE {
                break;
            }
            if n == deg {
                return None;
            }
            f = g;
        }
        // open fan (border vertex): backward from the start, across edge (t[k+2], v)
        let mut f = start;
        loop {
            let k = pos(f)?;
            let g = self.nbr[f as usize][(k + 2) % 3];
            if g == NONE {
                break;
            }
            if n == deg {
                return None;
            }
            buf[n] = g;
            n += 1;
            f = g;
        }
        (n == deg).then_some(n)
    }

    #[inline]
    pub(crate) fn faces_of(&self, v: u32) -> &[u32] {
        let v = v as usize;
        &self.vf[self.vf_off[v] as usize..self.vf_off[v + 1] as usize]
    }
    #[inline]
    fn p(&self, v: u32) -> [f64; 3] {
        self.pts[v as usize]
    }
    #[inline]
    fn face_cross(&self, f: u32) -> [f64; 3] {
        let t = self.tris[f as usize];
        let a = self.p(t[0]);
        cross(sub(self.p(t[1]), a), sub(self.p(t[2]), a))
    }
    /// Is (a, b) an edge of the mesh? When the faces of `a` cannot all be reached,
    /// answers `false`, so that the edge is checked as a new one (the safe side).
    #[inline]
    fn has_edge(&self, a: u32, b: u32) -> bool {
        let mut buf = [0u32; MAX_FAN];
        match self.fan(a, &mut buf) {
            Some(n) => buf[..n].iter().any(|&g| self.tris[g as usize].contains(&b)),
            None => false,
        }
    }
}

// ---------------------------------------------------------------- patches
struct Patches {
    patch_id: Vec<u32>,
    off: Vec<u32>,
    faces: Vec<u32>,
}

impl Patches {
    fn len(&self) -> usize {
        self.off.len() - 1
    }
    fn faces(&self, p: usize) -> &[u32] {
        &self.faces[self.off[p] as usize..self.off[p + 1] as usize]
    }
}

fn grow_patches(t: &Topo, prm: &Params, dist_tol: f64) -> Patches {
    let nf = t.tris.len();
    let cos_tol = prm.angle_tol_deg.to_radians().cos();
    let sin_vert = prm.vertical_tol_deg.to_radians().sin();
    // Seeds: candidate faces, largest first. A two-byte area bucket per face (0: not a
    // candidate) and a counting sort keep this at 6 bytes per face instead of 8.
    let double_area = |f: u32| -> Option<f64> {
        let tr = t.tris[f as usize];
        if tr[0] == tr[1] || tr[1] == tr[2] || tr[0] == tr[2] {
            return None;
        }
        let c = t.face_cross(f);
        let a2 = norm(c);
        if a2.is_nan() || a2 <= 0.0 {
            return None;
        }
        if prm.vertical_only && (c[2] / a2).abs() > sin_vert {
            return None;
        }
        Some(a2)
    };
    let (lmin, lmax) = (0..nf as u32)
        .into_par_iter()
        .filter_map(|f| double_area(f).map(f64::log2))
        .fold(
            || (f64::INFINITY, f64::NEG_INFINITY),
            |(lo, hi), l| (lo.min(l), hi.max(l)),
        )
        .reduce(
            || (f64::INFINITY, f64::NEG_INFINITY),
            |a, b| (a.0.min(b.0), a.1.max(b.1)),
        );
    const TOP: f64 = (u16::MAX - 1) as f64;
    let bucket_scale = if lmax > lmin {
        TOP / (lmax - lmin)
    } else {
        0.0
    };
    let key: Vec<u16> = (0..nf as u32)
        .into_par_iter()
        .map(|f| match double_area(f) {
            Some(a2) => 1 + ((a2.log2() - lmin) * bucket_scale).clamp(0.0, TOP) as u16,
            None => 0,
        })
        .collect();
    let mut count = vec![0usize; 1 << 16];
    for &k in &key {
        count[k as usize] += 1;
    }
    // largest bucket first; within a bucket, by face index
    let mut start_of = vec![0usize; 1 << 16];
    let mut acc = 0;
    for k in (1..1usize << 16).rev() {
        start_of[k] = acc;
        acc += count[k];
    }
    let mut order = vec![0u32; acc];
    for (f, &k) in key.iter().enumerate() {
        if k != 0 {
            order[start_of[k as usize]] = f as u32;
            start_of[k as usize] += 1;
        }
    }
    // non-candidates are marked NOT_CAND, so that the growth skips them
    let mut patch_id: Vec<u32> = key
        .par_iter()
        .map(|&k| if k == 0 { NOT_CAND } else { NONE })
        .collect();
    drop(key);
    let mut faces: Vec<u32> = Vec::new();
    let mut off: Vec<u32> = vec![0];
    for &s in &order {
        if patch_id[s as usize] != NONE {
            continue;
        }
        let pid = (off.len() - 1) as u32;
        // Pass 1: grow while refitting the (area-weighted) plane, so that the plane of a
        // single, possibly noisy seed triangle does not cut a large patch short.
        // Pass 2: the patch is the set of faces connected to the seed that fit the final
        // plane, held fixed: every vertex of the patch is then within `dist_tol` of it.
        let start = faces.len();
        let seed_plane = || {
            let c = t.face_cross(s);
            let n = scale(c, 1.0 / norm(c));
            (n, dot(n, t.p(t.tris[s as usize][0])))
        };
        let fits = |g: u32, (n, d): ([f64; 3], f64)| {
            let c = t.face_cross(g);
            dot(c, n) >= cos_tol * norm(c)
                && t.tris[g as usize]
                    .iter()
                    .all(|&v| (dot(n, t.p(v)) - d).abs() <= dist_tol)
        };
        let mut plane = seed_plane();
        let add = |f: u32, acc: &mut ([f64; 3], [f64; 3], f64)| {
            let c = t.face_cross(f);
            let a = 0.5 * norm(c);
            let [p0, p1, p2] = t.tris[f as usize].map(|v| t.p(v));
            for (i, ci) in c.iter().enumerate() {
                acc.0[i] += ci;
                acc.1[i] += a * (p0[i] + p1[i] + p2[i]) / 3.0;
            }
            acc.2 += a;
        };
        // breadth-first growth from faces[from..], against `plane` (refitted if asked)
        let grow = |from: usize,
                    plane: &mut ([f64; 3], f64),
                    refit: bool,
                    faces: &mut Vec<u32>,
                    patch_id: &mut Vec<u32>,
                    acc: &mut ([f64; 3], [f64; 3], f64)| {
            let mut next_refit = 4usize;
            let mut i = from;
            while i < faces.len() {
                let f = faces[i] as usize;
                i += 1;
                for k in 0..3 {
                    let g = t.nbr[f][k];
                    if g == NONE || patch_id[g as usize] != NONE {
                        continue;
                    }
                    if !fits(g, *plane) {
                        continue;
                    }
                    patch_id[g as usize] = pid;
                    faces.push(g);
                    if refit {
                        add(g, acc);
                        if faces.len() - start >= next_refit {
                            next_refit *= 2;
                            let nl = norm(acc.0);
                            if nl > 0.0 && acc.2 > 0.0 {
                                let n = scale(acc.0, 1.0 / nl);
                                *plane = (n, dot(n, scale(acc.1, 1.0 / acc.2)));
                            }
                        }
                    }
                }
            }
        };
        let mut acc = ([0.0f64; 3], [0.0f64; 3], 0.0f64);
        patch_id[s as usize] = pid;
        faces.push(s);
        add(s, &mut acc);
        grow(start, &mut plane, true, &mut faces, &mut patch_id, &mut acc);
        // too small to be kept: no need for the second pass
        if faces.len() - start >= prm.min_patch_faces.max(2) {
            let nl = norm(acc.0);
            if nl > 0.0 && acc.2 > 0.0 {
                let n = scale(acc.0, 1.0 / nl);
                plane = (n, dot(n, scale(acc.1, 1.0 / acc.2)));
            }
            if !fits(s, plane) {
                plane = seed_plane(); // the seed itself must fit the final plane
            }
            if faces[start..].iter().all(|&f| fits(f, plane)) {
                // the faces found fit the final plane: just look for more around them
                grow(
                    start,
                    &mut plane,
                    false,
                    &mut faces,
                    &mut patch_id,
                    &mut acc,
                );
            } else {
                for &f in &faces[start..] {
                    patch_id[f as usize] = NONE;
                }
                faces.truncate(start);
                patch_id[s as usize] = pid;
                faces.push(s);
                grow(
                    start,
                    &mut plane,
                    false,
                    &mut faces,
                    &mut patch_id,
                    &mut acc,
                );
            }
        }
        if faces.len() - start < prm.min_patch_faces.max(2) {
            for &f in &faces[start..] {
                patch_id[f as usize] = NONE;
            }
            faces.truncate(start);
        } else {
            off.push(faces.len() as u32);
        }
    }
    drop(order);
    patch_id.par_iter_mut().for_each(|p| {
        if *p == NOT_CAND {
            *p = NONE;
        }
    });
    Patches {
        patch_id,
        off,
        faces,
    }
}

// ---------------------------------------------------------------- vertex classification
struct CreaseInfo {
    nb: [u32; 2],
    patches: [u32; 2],
}

/// Returns (kind, crease neighbours, the two patches)
fn classify(t: &Topo, pid: &[u32], v: u32) -> (u8, [u32; 2], [u32; 2]) {
    let fixed = (KIND_FIXED, [NONE; 2], [NONE; 2]);
    let mut buf = [0u32; MAX_FAN];
    let Some(n) = t.fan(v, &mut buf) else {
        return fixed;
    };
    let fs = &buf[..n];
    if fs.is_empty() {
        return fixed;
    }
    let (mut pa, mut pb) = (NONE, NONE);
    let mut w = [NONE; 2];
    let mut nw = 0;
    for &f in fs {
        let p = pid[f as usize];
        if p == NONE {
            return fixed;
        }
        if pa == NONE {
            pa = p
        } else if p != pa {
            if pb == NONE {
                pb = p
            } else if p != pb {
                return fixed;
            }
        }
        let tr = t.tris[f as usize];
        let k = match tr.iter().position(|&x| x == v) {
            Some(k) => k,
            None => return fixed,
        };
        for (e, other) in [(k, tr[(k + 1) % 3]), ((k + 2) % 3, tr[(k + 2) % 3])] {
            let g = t.nbr[f as usize][e];
            if g == NONE {
                return fixed;
            }
            if pid[g as usize] != p && !w[..nw].contains(&other) {
                if nw == 2 {
                    return fixed;
                }
                w[nw] = other;
                nw += 1;
            }
        }
    }
    if pb == NONE {
        if nw == 0 {
            (KIND_INTERIOR, [NONE; 2], [pa, NONE])
        } else {
            fixed
        }
    } else if nw == 2 {
        (KIND_CREASE, w, [pa, pb])
    } else {
        fixed
    }
}

/// Douglas-Peucker on every crease chain. Returns per-vertex "removed" flags.
fn straighten_creases(
    t: &Topo,
    creases: &HashMap<u32, CreaseInfo>,
    tol: f64,
    removed: &mut [bool],
) {
    let mut keys: Vec<u32> = creases.keys().copied().collect();
    keys.sort_unstable();
    let mut visited: HashSet<u32> = HashSet::with_capacity(keys.len());

    enum Walk {
        End(u32, Vec<u32>),
        Cycle(Vec<u32>),
    }
    let walk = |start: u32, first: u32| -> Walk {
        let mut path = Vec::new();
        let (mut prev, mut cur) = (start, first);
        loop {
            if cur == start {
                return Walk::Cycle(path);
            }
            match creases.get(&cur) {
                Some(ci) => {
                    path.push(cur);
                    let next = if ci.nb[0] == prev {
                        ci.nb[1]
                    } else if ci.nb[1] == prev {
                        ci.nb[0]
                    } else {
                        return Walk::Cycle(path); // inconsistent: keep everything
                    };
                    prev = cur;
                    cur = next;
                }
                None => return Walk::End(cur, path),
            }
        }
    };

    for &c in &keys {
        if visited.contains(&c) {
            continue;
        }
        visited.insert(c);
        let ci = &creases[&c];
        let (l, r) = (walk(c, ci.nb[0]), walk(c, ci.nb[1]));
        let (el, pl, er, pr) = match (l, r) {
            (Walk::End(el, pl), Walk::End(er, pr)) => (el, pl, er, pr),
            (Walk::Cycle(p), _) | (_, Walk::Cycle(p)) => {
                visited.extend(p);
                continue;
            }
        };
        let mut chain = Vec::with_capacity(pl.len() + pr.len() + 3);
        chain.push(el);
        chain.extend(pl.iter().rev());
        chain.push(c);
        chain.extend(pr.iter());
        chain.push(er);
        visited.extend(pl);
        visited.extend(pr);

        let n = chain.len();
        let mut keep = vec![false; n];
        keep[0] = true;
        keep[n - 1] = true;
        let mut stack = vec![(0usize, n - 1)];
        while let Some((i, j)) = stack.pop() {
            if j <= i + 1 {
                continue;
            }
            let (a, b) = (t.p(chain[i]), t.p(chain[j]));
            let (mut best, mut bd) = (i + 1, -1.0);
            for (k, &ck) in chain.iter().enumerate().take(j).skip(i + 1) {
                let d = point_segment_dist(t.p(ck), a, b);
                if d > bd {
                    bd = d;
                    best = k;
                }
            }
            if bd > tol {
                keep[best] = true;
                stack.push((i, best));
                stack.push((best, j));
            }
        }
        for k in 1..n - 1 {
            if !keep[k] {
                removed[chain[k] as usize] = true;
            }
        }
    }
}

// ---------------------------------------------------------------- per-patch re-triangulation
enum Outcome {
    Unchanged,
    New {
        tris: Vec<[u32; 3]>,
        n_interior: usize,
    },
    Fail,
}

fn snap(x: f64) -> f64 {
    if x.abs() < 1e-40 {
        0.0
    } else {
        x
    }
}

fn retriangulate(
    t: &Topo,
    pt: &Patches,
    kind: &[u8],
    removed: &[bool],
    patch_creases: &[u32],
    pid: u32,
    crease_tol: f64,
) -> Outcome {
    let faces = pt.faces(pid as usize);
    let patch_id = &pt.patch_id;

    // interior vertices, each counted once (at the first face of its fan)
    let mut n_interior = 0usize;
    let mut bnd: Vec<(u32, u32)> = Vec::new();
    let mut nsum = [0.0f64; 3];
    for &f in faces {
        let tr = t.tris[f as usize];
        for k in 0..3 {
            let v = tr[k];
            if kind[v as usize] == KIND_INTERIOR && t.first_face(v) == f {
                n_interior += 1;
            }
            let g = t.nbr[f as usize][k];
            if g == NONE || patch_id[g as usize] != pid {
                bnd.push((v, tr[(k + 1) % 3]));
            }
        }
        let c = t.face_cross(f);
        nsum = [nsum[0] + c[0], nsum[1] + c[1], nsum[2] + c[2]];
    }
    let n_crease = patch_creases
        .iter()
        .filter(|&&v| removed[v as usize])
        .count();
    if n_interior == 0 && n_crease == 0 {
        return Outcome::Unchanged;
    }
    let nl = norm(nsum);
    if nl.is_nan() || nl <= 0.0 {
        return Outcome::Fail;
    }
    let n = scale(nsum, 1.0 / nl);
    let orig_area = 0.5 * nl; // == sum of areas projected on the patch plane

    // outline with removed crease vertices skipped
    let mut next: HashMap<u32, u32> = HashMap::new();
    for &(a, b) in &bnd {
        if removed[a as usize] && next.insert(a, b).is_some() {
            return Outcome::Fail;
        }
    }
    let mut local: HashMap<u32, usize> = HashMap::with_capacity(bnd.len());
    let mut verts: Vec<u32> = Vec::with_capacity(bnd.len());
    let mut edges: Vec<[usize; 2]> = Vec::with_capacity(bnd.len());
    let mut shortcut_len = 0.0;
    let mut loc = |v: u32, verts: &mut Vec<u32>| -> usize {
        *local.entry(v).or_insert_with(|| {
            verts.push(v);
            verts.len() - 1
        })
    };
    for &(a, b) in &bnd {
        if removed[a as usize] {
            continue;
        }
        let mut c = b;
        let mut steps = 0usize;
        while removed[c as usize] {
            c = match next.get(&c) {
                Some(&x) => x,
                None => return Outcome::Fail,
            };
            steps += 1;
            if steps > bnd.len() {
                return Outcome::Fail;
            }
        }
        if c == a {
            return Outcome::Fail;
        }
        if steps > 0 {
            shortcut_len += norm(sub(t.p(c), t.p(a)));
        }
        let ia = loc(a, &mut verts);
        let ic = loc(c, &mut verts);
        edges.push([ia, ic]);
    }
    if verts.len() < 3 {
        return Outcome::Fail;
    }

    // plane basis with e1 x e2 = n  -> CCW in 2D == original winding
    let helper = if n[0].abs() <= n[1].abs() && n[0].abs() <= n[2].abs() {
        [1.0, 0.0, 0.0]
    } else if n[1].abs() <= n[2].abs() {
        [0.0, 1.0, 0.0]
    } else {
        [0.0, 0.0, 1.0]
    };
    let e1 = {
        let c = cross(n, helper);
        scale(c, 1.0 / norm(c))
    };
    let e2 = cross(n, e1);
    let o = t.p(verts[0]);
    let p2: Vec<Point2<f64>> = verts
        .iter()
        .map(|&v| {
            let d = sub(t.p(v), o);
            Point2::new(snap(dot(d, e1)), snap(dot(d, e2)))
        })
        .collect();

    let mut conflict = false;
    let cdt = match ConstrainedDelaunayTriangulation::<Point2<f64>>::try_bulk_load_cdt(
        p2,
        edges.clone(),
        |_| conflict = true,
    ) {
        Ok(c) => c,
        Err(_) => return Outcome::Fail,
    };
    if conflict || cdt.num_vertices() != verts.len() {
        return Outcome::Fail;
    }
    let h = FixedVertexHandle::from_index;

    // flood fill the inside, starting left of every oriented outline edge
    let mut inside = vec![false; cdt.num_all_faces()];
    let mut stack = Vec::new();
    for &[a, b] in &edges {
        let e = match cdt.get_edge_from_neighbors(h(a), h(b)) {
            Some(e) => e,
            None => return Outcome::Fail,
        };
        if !e.is_constraint_edge() {
            return Outcome::Fail;
        }
        match e.face().as_inner() {
            None => return Outcome::Fail,
            Some(fh) => {
                if !inside[fh.index()] {
                    inside[fh.index()] = true;
                    stack.push(fh);
                }
            }
        }
    }
    while let Some(fh) = stack.pop() {
        for de in fh.adjacent_edges() {
            if de.is_constraint_edge() {
                continue;
            }
            match de.rev().face().as_inner() {
                None => return Outcome::Fail, // outline not closed
                Some(g) => {
                    if !inside[g.index()] {
                        inside[g.index()] = true;
                        stack.push(g);
                    }
                }
            }
        }
    }
    for &[a, b] in &edges {
        let e = cdt.get_edge_from_neighbors(h(a), h(b)).unwrap();
        if let Some(r) = e.rev().face().as_inner() {
            if inside[r.index()] {
                return Outcome::Fail; // both sides inside: overlapping / folded patch
            }
        }
    }

    let mut tris = Vec::new();
    let mut new_area = 0.0;
    for f in cdt.inner_faces() {
        if !inside[f.fix().index()] {
            continue;
        }
        let vs = f.vertices();
        let [p0, p1, p2] = f.positions();
        new_area += 0.5 * ((p1.x - p0.x) * (p2.y - p0.y) - (p1.y - p0.y) * (p2.x - p0.x));
        tris.push([
            verts[vs[0].fix().index()],
            verts[vs[1].fix().index()],
            verts[vs[2].fix().index()],
        ]);
    }
    let allow = 1e-6 * orig_area + 2.0 * crease_tol * shortcut_len + 1e-12;
    if (new_area - orig_area).abs() > allow {
        return Outcome::Fail;
    }

    // a non-outline edge must not already exist outside this patch
    let cset: HashSet<u64> = edges
        .iter()
        .map(|&[a, b]| ekey(verts[a], verts[b]))
        .collect();
    for tr in &tris {
        for k in 0..3 {
            let (a, b) = (tr[k], tr[(k + 1) % 3]);
            if cset.contains(&ekey(a, b)) {
                continue;
            }
            let mut buf = [0u32; MAX_FAN];
            let Some(n) = t.fan(a, &mut buf) else {
                return Outcome::Fail; // cannot check: keep the patch as it is
            };
            for &g in &buf[..n] {
                if patch_id[g as usize] != pid && t.tris[g as usize].contains(&b) {
                    return Outcome::Fail;
                }
            }
        }
    }
    Outcome::New { tris, n_interior }
}

// ---------------------------------------------------------------- driver
/// New triangles of a patch and the number of interior vertices it removed.
type PatchResult = (Vec<[u32; 3]>, usize);

#[derive(Clone, Copy, PartialEq, Eq)]
enum St {
    Pending,
    Done,
    Unchanged,
    Failed,
}

pub fn simplify(pts: &[[f64; 3]], tris: &[[u32; 3]], prm: &Params) -> Result<Output, String> {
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

    // tolerances
    let (lo, hi) = pts
        .par_iter()
        .fold(
            || ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]),
            |(mut lo, mut hi), p| {
                for i in 0..3 {
                    lo[i] = lo[i].min(p[i]);
                    hi[i] = hi[i].max(p[i]);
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
    let diag = if nv > 0 { norm(sub(hi, lo)) } else { 0.0 };
    let dist_tol = if prm.dist_tol > 0.0 {
        prm.dist_tol
    } else {
        1e-6 * diag.max(1e-300)
    };
    let crease_tol = if prm.crease_tol >= 0.0 {
        prm.crease_tol
    } else {
        dist_tol
    };

    let mut stats = Stats {
        vertices_in: nv,
        faces_in: nf,
        dist_tol_used: dist_tol,
        ..Default::default()
    };

    let topo = Topo::build_light(pts, tris);
    let pt = grow_patches(&topo, prm, dist_tol);
    let np = pt.len();
    stats.planar_patches = np;

    // vertex classification
    let kind: Vec<u8> = (0..nv as u32)
        .into_par_iter()
        .map(|v| classify(&topo, &pt.patch_id, v).0)
        .collect();
    let creases: HashMap<u32, CreaseInfo> = kind
        .par_iter()
        .enumerate()
        .filter(|(_, &k)| k == KIND_CREASE)
        .map(|(v, _)| {
            let (_, nb, patches) = classify(&topo, &pt.patch_id, v as u32);
            (v as u32, CreaseInfo { nb, patches })
        })
        .collect();
    let mut removed = vec![false; nv];
    if prm.simplify_creases {
        straighten_creases(&topo, &creases, crease_tol, &mut removed);
    }
    let mut patch_creases: Vec<Vec<u32>> = vec![Vec::new(); np];
    let mut ck: Vec<&u32> = creases.keys().collect();
    ck.sort_unstable();
    for &v in ck {
        let ci = &creases[&v];
        patch_creases[ci.patches[0] as usize].push(v);
        patch_creases[ci.patches[1] as usize].push(v);
    }

    let mut status = vec![St::Pending; np];
    let mut results: Vec<Option<PatchResult>> = vec![None; np];

    let fail = |p: usize,
                status: &mut Vec<St>,
                removed: &mut Vec<bool>,
                results: &mut Vec<Option<PatchResult>>| {
        let used: Vec<u32> = patch_creases[p]
            .iter()
            .copied()
            .filter(|&v| removed[v as usize])
            .collect();
        if used.is_empty() {
            status[p] = St::Failed;
            results[p] = None;
        } else {
            for v in used {
                removed[v as usize] = false;
                for &q in &creases[&v].patches {
                    if status[q as usize] != St::Failed {
                        status[q as usize] = St::Pending;
                        results[q as usize] = None;
                    }
                }
            }
        }
    };

    loop {
        let pending: Vec<usize> = (0..np).filter(|&p| status[p] == St::Pending).collect();
        if pending.is_empty() {
            break;
        }
        stats.rounds += 1;
        let outs: Vec<Outcome> = pending
            .par_iter()
            .map(|&p| {
                retriangulate(
                    &topo,
                    &pt,
                    &kind,
                    &removed,
                    &patch_creases[p],
                    p as u32,
                    crease_tol,
                )
            })
            .collect();
        let mut failed = Vec::new();
        for (&p, o) in pending.iter().zip(outs) {
            match o {
                Outcome::Unchanged => status[p] = St::Unchanged,
                Outcome::New { tris, n_interior } => {
                    status[p] = St::Done;
                    results[p] = Some((tris, n_interior));
                }
                Outcome::Fail => failed.push(p),
            }
        }
        // global check: every newly created edge used exactly twice, in opposite directions
        let mut ne: Vec<(u64, bool, u32)> = (0..np)
            .into_par_iter()
            .filter(|&p| status[p] == St::Done)
            .flat_map_iter(|p| {
                let topo = &topo;
                results[p].as_ref().unwrap().0.iter().flat_map(move |tr| {
                    (0..3).filter_map(move |k| {
                        let (a, b) = (tr[k], tr[(k + 1) % 3]);
                        if topo.has_edge(a, b) {
                            None
                        } else {
                            Some((ekey(a, b), a < b, p as u32))
                        }
                    })
                })
            })
            .collect();
        ne.par_sort_unstable();
        let mut i = 0;
        while i < ne.len() {
            let mut j = i + 1;
            while j < ne.len() && ne[j].0 == ne[i].0 {
                j += 1;
            }
            let ok = j - i == 2 && ne[i].1 != ne[i + 1].1;
            if !ok {
                for e in &ne[i..j] {
                    failed.push(e.2 as usize);
                }
            }
            i = j;
        }
        failed.sort_unstable();
        failed.dedup();
        for p in failed {
            fail(p, &mut status, &mut removed, &mut results);
        }
    }

    // ------------------------------------------------------------ assemble
    // the topology (about 15 bytes per face) is not needed any more
    drop(topo);
    let keep_face = |f: usize| {
        let p = pt.patch_id[f];
        p == NONE || matches!(status[p as usize], St::Unchanged | St::Failed)
    };
    let mut out_faces: Vec<[u32; 3]> = Vec::with_capacity(nf);
    let mut face_ids: Vec<u32> = Vec::with_capacity(nf);
    let kept: Vec<u32> = (0..nf)
        .into_par_iter()
        .filter(|&f| keep_face(f))
        .map(|f| f as u32)
        .collect();
    out_faces.extend(kept.iter().map(|&f| tris[f as usize]));
    face_ids.extend_from_slice(&kept);
    drop(kept);
    for p in 0..np {
        match status[p] {
            St::Done => {
                let (tr, ni) = results[p].take().unwrap();
                stats.patches_simplified += 1;
                stats.interior_vertices_removed += ni;
                let src = pt.faces(p)[0];
                face_ids.extend(std::iter::repeat_n(src, tr.len()));
                out_faces.extend(tr);
            }
            St::Unchanged => stats.patches_unchanged += 1,
            St::Failed => stats.patches_failed += 1,
            St::Pending => unreachable!(),
        }
    }
    stats.crease_vertices_removed = removed.iter().filter(|&&r| r).count();

    let mut remap = vec![NONE; nv];
    for t in &out_faces {
        for &v in t {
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
    let points: Vec<[f64; 3]> = vertex_ids.par_iter().map(|&v| pts[v as usize]).collect();
    out_faces.par_iter_mut().for_each(|t| {
        *t = [
            remap[t[0] as usize],
            remap[t[1] as usize],
            remap[t[2] as usize],
        ]
    });
    stats.vertices_out = points.len();
    stats.faces_out = out_faces.len();
    Ok(Output {
        points,
        faces: out_faces,
        vertex_ids,
        face_ids,
        stats,
    })
}

// ---------------------------------------------------------------- tests
#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// Closed box [0,1]^3 where every side is an n x n grid of quads (2 tris each).
    pub fn grid_box(n: usize) -> (Vec<[f64; 3]>, Vec<[u32; 3]>) {
        let mut pts: Vec<[f64; 3]> = Vec::new();
        let mut idx: HashMap<(i64, i64, i64), u32> = HashMap::new();
        let mut tris = Vec::new();
        let mut get = |x: usize, y: usize, z: usize, pts: &mut Vec<[f64; 3]>| -> u32 {
            *idx.entry((x as i64, y as i64, z as i64))
                .or_insert_with(|| {
                    pts.push([
                        x as f64 / n as f64,
                        y as f64 / n as f64,
                        z as f64 / n as f64,
                    ]);
                    (pts.len() - 1) as u32
                })
        };
        // 6 sides: (axis fixed, value, outward sign)
        for axis in 0..3 {
            for &side in &[0usize, n] {
                for i in 0..n {
                    for j in 0..n {
                        let c = |a: usize, b: usize| {
                            let mut q = [0usize; 3];
                            q[axis] = side;
                            q[(axis + 1) % 3] = a;
                            q[(axis + 2) % 3] = b;
                            q
                        };
                        let qs = [c(i, j), c(i + 1, j), c(i + 1, j + 1), c(i, j + 1)];
                        let v: Vec<u32> =
                            qs.iter().map(|q| get(q[0], q[1], q[2], &mut pts)).collect();
                        if side == n {
                            tris.push([v[0], v[1], v[2]]);
                            tris.push([v[0], v[2], v[3]]);
                        } else {
                            tris.push([v[0], v[2], v[1]]);
                            tris.push([v[0], v[3], v[2]]);
                        }
                    }
                }
            }
        }
        (pts, tris)
    }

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

    #[test]
    fn box_collapses_to_12_triangles() {
        let (p, t) = grid_box(20);
        check_closed(&t);
        let out = simplify(&p, &t, &Params::default()).unwrap();
        check_closed(&out.faces);
        assert_eq!(out.faces.len(), 12, "{:?}", out.stats);
        assert_eq!(out.points.len(), 8);
    }

    #[test]
    fn box_without_creases_keeps_edges() {
        let (p, t) = grid_box(10);
        let prm = Params {
            simplify_creases: false,
            ..Default::default()
        };
        let out = simplify(&p, &t, &prm).unwrap();
        check_closed(&out.faces);
        // all edge vertices kept: 8 corners + 12 * 9 edge vertices
        assert_eq!(out.points.len(), 8 + 12 * 9);
    }
}
