//! A chunk's behavioral-distance and behaviour-anchor records and the pair
//! target between two of them (datagen/compare.py: `placements`,
//! `_placed_record`, `_register_file_fields`, `pair_distance`;
//! datagen/knownbits.py: `max_distance`, `column_distance`).

use crate::error::DatagenError;
use crate::fixed;

const MASK: i64 = 0xFFFF_FFFF;
const HALF: i64 = 1 << 31;
const FULL: i64 = 1 << 32;
const FRESH_COL: usize = 31;
const MAX_PLACED_POSITIONS: usize = 4;

/// Every assignment of canonical inputs to `n_pos` positions in
/// `itertools.permutations` order, the identity first; past
/// MAX_PLACED_POSITIONS the identity alone.
pub fn placements(n_pos: usize) -> Vec<Vec<usize>> {
    if n_pos > MAX_PLACED_POSITIONS {
        return vec![(0..n_pos).collect()];
    }
    let mut out = Vec::new();
    let mut cur = Vec::new();
    let mut used = vec![false; n_pos];
    fn rec(n: usize, cur: &mut Vec<usize>, used: &mut Vec<bool>, out: &mut Vec<Vec<usize>>) {
        if cur.len() == n {
            out.push(cur.clone());
            return;
        }
        for i in 0..n {
            if !used[i] {
                used[i] = true;
                cur.push(i);
                rec(n, cur, used, out);
                cur.pop();
                used[i] = false;
            }
        }
    }
    rec(n_pos, &mut cur, &mut used, &mut out);
    out
}

/// (zero, one): the bits of a column constant across its rows.
fn known_bits(vals: impl Iterator<Item = i32>) -> (i64, i64) {
    let (mut z, mut o) = (MASK, MASK);
    for v in vals {
        let u = (v as i64) & MASK;
        z &= !u & MASK;
        o &= u;
    }
    (z, o)
}

fn smin(z: i64, o: i64) -> i64 {
    let v = o | (if z & HALF != 0 { 0 } else { HALF });
    if v & HALF != 0 { v - FULL } else { v }
}

fn smax(z: i64, o: i64) -> i64 {
    let v = (!z & MASK) & !(if o & HALF != 0 { 0 } else { HALF }) & MASK;
    if v & HALF != 0 { v - FULL } else { v }
}

fn max_wrap_distance(lo: i64, hi: i64) -> i64 {
    if hi - lo >= FULL {
        return HALF;
    }
    let first = lo + (HALF - lo).rem_euclid(FULL);
    if first <= hi {
        return HALF;
    }
    let wrap = |t: i64| { let m = t.rem_euclid(FULL); m.min(FULL - m) };
    wrap(lo).max(wrap(hi))
}

/// The largest wrap-around distance between values two columns' known bits allow.
pub fn max_distance(a: (i64, i64), b: (i64, i64)) -> i64 {
    let (az, ao, bz, bo) = (a.0, a.1, b.0, b.1);
    let umax = |z: i64| !z & MASK;
    let u = max_wrap_distance(ao - umax(bz), umax(az) - bo);
    let s = max_wrap_distance(smin(az, ao) - smax(bz, bo), smax(az, ao) - smin(bz, bo));
    u.min(s)
}

/// numpy's pairwise summation of a contiguous float64 array.
fn pairwise_sum(a: &[f64]) -> f64 {
    let n = a.len();
    if n < 8 {
        let mut r = 0.0;
        for &x in a {
            r += x;
        }
        r
    } else if n <= 128 {
        let mut r = [a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7]];
        let mut i = 8;
        while i < n - (n % 8) {
            for j in 0..8 {
                r[j] += a[i + j];
            }
            i += 8;
        }
        let mut res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        while i < n {
            res += a[i];
            i += 1;
        }
        res
    } else {
        let mut n2 = n / 2;
        n2 -= n2 % 8;
        pairwise_sum(&a[..n2]) + pairwise_sum(&a[n2..])
    }
}

/// Mean over states of log1p(log1p(d)) / log1p(log1p(m)), d the wrap-around
/// difference, m the columns' largest possible distance; 0 when m is 0.
pub fn column_distance(a: &[i32], b: &[i32], m: i64) -> f64 {
    if m == 0 {
        return 0.0;
    }
    let den = (m as f64).ln_1p().ln_1p();
    let v: Vec<f64> = a.iter().zip(b).map(|(&x, &y)| {
        let d = ((x as i64) - (y as i64)) & MASK;
        let d = d.min(FULL - d) as f64;
        d.ln_1p().ln_1p() / den
    }).collect();
    pairwise_sum(&v) / v.len() as f64
}

/// The records `_register_file_fields` returns, as flat arrays.
pub struct Records {
    pub n_places: usize,
    pub rf_pos: Vec<i32>,       // (S, P, W)
    pub rf_pos_zero: Vec<i64>,  // (S, P)
    pub rf_pos_one: Vec<i64>,
    pub rf_wo: Vec<i32>,        // (S, L, W)
    pub rf_wo_zero: Vec<i64>,   // (L,)
    pub rf_wo_one: Vec<i64>,
    pub rf_wo_free: Vec<f32>,   // (L,)
    pub n_wo: usize,
    pub fr_in: Vec<i32>,        // (P, NF)
    pub fr_change: Vec<i32>,    // (P, NF)
    pub fr_wo: Vec<i32>,        // (L, NF)
}

/// The register file after the chunk at `states` (W × 32) under each
/// placement `cols[s]` (canonical input i at state column cols[s][i]): per
/// position its final value (new if the chunk wrote it, placed otherwise),
/// and each written-only register's.
fn placed_record<E>(execute: &E, roles: &[u8], wonly: &[u8], states: &[i32], w: usize,
                    cols: &[Vec<usize>], p: usize, max_len: usize)
                    -> Result<(Vec<i32>, Vec<i32>), DatagenError>
where E: Fn(&[i32], usize) -> Result<Vec<i32>, DatagenError> {
    let s_n = cols.len();
    let mut placed = vec![0i32; s_n * w * 32];
    for s in 0..s_n {
        for k in 0..w {
            for (i, &r) in roles.iter().enumerate() {
                placed[(s * w + k) * 32 + r as usize] = states[k * 32 + cols[s][i]];
            }
        }
    }
    let fin = execute(&placed, s_n * w)?;
    let mut pos = vec![0i32; s_n * p * w];
    for s in 0..s_n {
        for q in 0..p {
            for k in 0..w {
                pos[(s * p + q) * w + k] = states[k * 32 + q + 1];
            }
        }
        for (i, &r) in roles.iter().enumerate() {
            let q = cols[s][i] - 1;
            for k in 0..w {
                pos[(s * p + q) * w + k] = fin[(s * w + k) * 32 + r as usize];
            }
        }
    }
    let mut wo = vec![0i32; s_n * max_len * w];
    for s in 0..s_n {
        for (j, &r) in wonly.iter().enumerate() {
            for k in 0..w {
                wo[(s * max_len + j) * w + k] = fin[(s * w + k) * 32 + r as usize];
            }
        }
    }
    Ok((pos, wo))
}

/// `_register_file_fields`: `own` (NF × 32) the row's own anchor states,
/// `witness` (W × 32) the batch's witness states.
pub fn register_file_fields<E>(execute: &E, roles: &[u8], outs: &[u8], max_len: usize,
                               own: &[i32], nf: usize, witness: &[i32], w: usize,
                               canonical_only: bool) -> Result<Records, DatagenError>
where E: Fn(&[i32], usize) -> Result<Vec<i32>, DatagenError> {
    let p = 2 * max_len;
    let perms = if canonical_only { vec![(0..p).collect()] } else { placements(p) };
    if roles.len() > p {
        return Err(DatagenError::InvalidInput(format!("{} roles on {} positions", roles.len(), p)));
    }
    let wonly: Vec<u8> = outs.iter().copied().filter(|r| !roles.contains(r)).collect();
    if wonly.len() > max_len {
        return Err(DatagenError::InvalidInput("more written-only registers than instructions".into()));
    }
    let n = roles.len();
    let cols: Vec<Vec<usize>> = perms.iter().map(|pm| (0..n).map(|i| pm[i] + 1).collect()).collect();
    let (rf_pos, rf_wo) = placed_record(execute, roles, &wonly, witness, w, &cols, p, max_len)?;
    let (fr_pos, fr_wo) = placed_record(execute, roles, &wonly, own, nf, &cols[..1], p, max_len)?;
    let mut fr_in = vec![0i32; p * nf];
    for q in 0..p {
        for k in 0..nf {
            fr_in[q * nf + k] = own[k * 32 + q + 1];
        }
    }
    let fr_change: Vec<i32> = fr_pos[..p * nf].iter().zip(&fr_in).map(|(a, b)| a ^ b).collect();
    let fr_wo = fr_wo[..max_len * nf].to_vec();

    let f = fixed::get();
    let (b, nb) = (&f.bound, f.n_bound);
    let mut placed = vec![0i32; nb * 32];
    for k in 0..nb {
        for (i, &r) in roles.iter().enumerate() {
            placed[k * 32 + r as usize] = b[k * 32 + cols[0][i]];
        }
    }
    let fb = execute(&placed, nb)?;
    let col_bits = |r: usize| known_bits((0..nb).map(|k| fb[k * 32 + r]));
    let prior = |q: usize| known_bits((0..nb).map(|k| b[k * 32 + q]));
    let role_bits: Vec<(i64, i64)> = roles.iter().map(|&r| col_bits(r as usize)).collect();
    let prior_bits: Vec<(i64, i64)> = (0..p).map(|q| prior(q + 1)).collect();
    let s_n = perms.len();
    let mut rf_pos_zero = vec![0i64; s_n * p];
    let mut rf_pos_one = vec![0i64; s_n * p];
    for (s, pm) in perms.iter().enumerate() {
        let mut bits = prior_bits.clone();
        for i in 0..n {
            bits[pm[i]] = role_bits[i];
        }
        for q in 0..p {
            rf_pos_zero[s * p + q] = bits[q].0;
            rf_pos_one[s * p + q] = bits[q].1;
        }
    }
    let fresh = prior(FRESH_COL);
    let wcol: Vec<i32> = (0..w).map(|k| witness[k * 32 + FRESH_COL]).collect();
    let mut rf_wo_zero = vec![0i64; max_len];
    let mut rf_wo_one = vec![0i64; max_len];
    let mut rf_wo_free = vec![0f32; max_len];
    for (j, &r) in wonly.iter().enumerate() {
        let zo = col_bits(r as usize);
        rf_wo_zero[j] = zo.0;
        rf_wo_one[j] = zo.1;
        let d = column_distance(&rf_wo[j * w..(j + 1) * w], &wcol, max_distance(zo, fresh));
        rf_wo_free[j] = (d * d) as f32;
    }
    Ok(Records { n_places: s_n, rf_pos, rf_pos_zero, rf_pos_one, rf_wo, rf_wo_zero, rf_wo_one,
                 rf_wo_free, n_wo: wonly.len(), fr_in, fr_change, fr_wo })
}

/// The canonical-placement fields a pair target reads.
pub struct Canon<'a> {
    pub pos: &'a [i32],       // (P, W)
    pub pos_zero: &'a [i64],  // (P,)
    pub pos_one: &'a [i64],
    pub wo: &'a [i32],        // (L, W)
    pub wo_zero: &'a [i64],   // (L,)
    pub wo_one: &'a [i64],
    pub wo_free: &'a [f32],   // (L,)
    pub n_wo: usize,
}

/// `pair_distance`: tanh of the root-sum-square of the per-position
/// distances and the written-only registers matched by the cheapest
/// permutation, at the canonical placements.
pub fn pair_distance(a: &Canon, b: &Canon, p: usize, l: usize, w: usize) -> f64 {
    let mut c = 0.0f64;
    for q in 0..p {
        let m = max_distance((a.pos_zero[q], a.pos_one[q]), (b.pos_zero[q], b.pos_one[q]));
        let d = column_distance(&a.pos[q * w..(q + 1) * w], &b.pos[q * w..(q + 1) * w], m);
        c += d * d;
    }
    let mut mm = vec![0f64; l * l];
    for i in 0..l {
        for j in 0..l {
            let (ra, rb) = (i < a.n_wo, j < b.n_wo);
            mm[i * l + j] = if ra && rb {
                let m = max_distance((a.wo_zero[i], a.wo_one[i]), (b.wo_zero[j], b.wo_one[j]));
                let d = column_distance(&a.wo[i * w..(i + 1) * w], &b.wo[j * w..(j + 1) * w], m);
                d * d
            } else {
                // numpy float32 arithmetic: free * bool + free * bool.
                ((a.wo_free[i] * ra as u8 as f32) + (b.wo_free[j] * rb as u8 as f32)) as f64
            };
        }
    }
    let mut best = f64::INFINITY;
    for t in placements_all(l) {
        let mut s = 0.0f64;
        for i in 0..l {
            s += mm[i * l + t[i]];
        }
        if s < best {
            best = s;
        }
    }
    (c + best).max(0.0).sqrt().tanh()
}

/// Every permutation of 0..n in itertools order (no MAX_PLACED_POSITIONS cut).
fn placements_all(n: usize) -> Vec<Vec<usize>> {
    if n <= MAX_PLACED_POSITIONS {
        return placements(n);
    }
    let mut out = vec![(0..n).collect::<Vec<_>>()];
    // Lexicographic successor (n is the chunk length cap here: small).
    loop {
        let mut v = out.last().unwrap().clone();
        let mut i = n - 1;
        while i > 0 && v[i - 1] >= v[i] {
            i -= 1;
        }
        if i == 0 {
            return out;
        }
        let mut j = n - 1;
        while v[j] <= v[i - 1] {
            j -= 1;
        }
        v.swap(i - 1, j);
        v[i..].reverse();
        out.push(v);
    }
}
