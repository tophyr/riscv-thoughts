//! Canonical input roles (datagen/roles.py `canonical_inputs`): inputs
//! fingerprinted at the fixed role family, partitioned by Weisfeiler–Lehman
//! refinement, ties singled out by leaf colour. Orderings follow Python's
//! comparison of the same tuples and bytes.

use std::collections::{BTreeSet, HashMap};

use crate::error::DatagenError;
use crate::fixed;

const M: i64 = 0xFFFF_FFFF;

/// Bytes of int64 values, as numpy's `.tobytes()` (little-endian).
fn le_bytes(vals: impl Iterator<Item = i64>) -> Vec<u8> {
    let mut out = Vec::new();
    for v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn relabel<K: Ord + Clone>(keys: &[(u8, K)]) -> HashMap<u8, usize> {
    let order: Vec<K> = keys.iter().map(|(_, k)| k.clone()).collect::<BTreeSet<_>>().into_iter().collect();
    keys.iter().map(|(i, k)| (*i, order.binary_search(k).unwrap())).collect()
}

fn n_classes(cls: &HashMap<u8, usize>) -> usize {
    cls.values().collect::<BTreeSet<_>>().len()
}

/// `inputs` candidate registers; `execute(states, n)` the register files
/// after the chunk; `outs` the registers it writes; `colour(r)` the leaf
/// colour that picks which member of a tied class is singled out.
pub fn canonical_inputs<E, C>(inputs: &[u8], execute: E, outs: &[u8], colour: C) -> Result<Vec<u8>, DatagenError>
where
    E: Fn(&[i32], usize) -> Result<Vec<i32>, DatagenError>,
    C: Fn(u8) -> String,
{
    let f = fixed::get();
    let (fam, t) = (&f.family, f.n_family);
    let n = inputs.len();
    // The baseline, each input at column 1, each at column 3, each ordered pair.
    let mut assigns: Vec<Vec<(u8, usize)>> = vec![vec![]];
    assigns.extend(inputs.iter().map(|&i| vec![(i, 1)]));
    assigns.extend(inputs.iter().map(|&j| vec![(j, 3)]));
    let mut pair_list = Vec::new();
    for &i in inputs {
        for &j in inputs {
            if i != j {
                assigns.push(vec![(i, 1), (j, 3)]);
                pair_list.push((i, j));
            }
        }
    }
    let a_n = assigns.len();
    let mut regs = vec![0i32; a_n * t * 32];
    for (a, assign) in assigns.iter().enumerate() {
        for s in 0..t {
            let row = &mut regs[(a * t + s) * 32..(a * t + s + 1) * 32];
            for &i in inputs {
                row[i as usize] = fam[s * 32 + 2];
            }
            for &(r, col) in assign {
                row[r as usize] = fam[s * 32 + col];
            }
        }
    }
    let fin = execute(&regs, a_n * t)?;
    let val = |a: usize, s: usize, r: u8| (fin[(a * t + s) * 32 + r as usize] as i64) & M;
    // Per assignment: the outputs' values per state, and per state sorted
    // (numpy's `np.sort(outs, axis=1).tobytes()`).
    let outs_of = |a: usize| -> Vec<i64> { (0..t).flat_map(|s| outs.iter().map(move |&r| val(a, s, r))).collect() };
    let key_of = |a: usize| -> Vec<u8> {
        let mut bytes = Vec::with_capacity(t * outs.len() * 8);
        for s in 0..t {
            let mut row: Vec<i64> = outs.iter().map(|&r| val(a, s, r)).collect();
            row.sort();
            bytes.extend(row.iter().flat_map(|v| v.to_le_bytes()));
        }
        bytes
    };
    let self_key = |a: usize, i: u8| le_bytes((0..t).map(|s| val(a, s, i)));
    let idx = |r: u8| inputs.iter().position(|&x| x == r).unwrap();
    let pair_at = |i: u8, j: u8| 1 + 2 * n + pair_list.iter().position(|&p| p == (i, j)).unwrap();

    let base = outs_of(0);
    let keep: Vec<u8> = inputs.iter().copied().filter(|&i| {
        let unchanged = outs_of(1 + idx(i)) == base;
        let paired = inputs.iter().filter(|&&j| j != i).all(|&j| outs_of(pair_at(i, j)) == outs_of(1 + n + idx(j)));
        !(unchanged && paired)
    }).collect();
    if keep.is_empty() {
        return Ok(vec![]);
    }
    let u: Vec<(u8, (Vec<u8>, Vec<u8>))> = keep.iter()
        .map(|&i| (i, (key_of(1 + idx(i)), self_key(1 + idx(i), i)))).collect();
    let mut pk: HashMap<(u8, u8), (Vec<u8>, Vec<u8>)> = HashMap::new();
    for &i in &keep {
        for &j in &keep {
            if i != j {
                pk.insert((i, j), (key_of(pair_at(i, j)), self_key(pair_at(i, j), i)));
            }
        }
    }
    let refine = |mut cls: HashMap<u8, usize>| -> HashMap<u8, usize> {
        loop {
            let keyed: Vec<(u8, (usize, Vec<(usize, Vec<u8>, Vec<u8>)>))> = keep.iter().map(|&i| {
                let mut nb: Vec<(usize, Vec<u8>, Vec<u8>)> = keep.iter().filter(|&&j| j != i)
                    .map(|&j| { let p = &pk[&(i, j)]; (cls[&j], p.0.clone(), p.1.clone()) }).collect();
                nb.sort();
                (i, (cls[&i], nb))
            }).collect();
            let new = relabel(&keyed);
            if n_classes(&new) == n_classes(&cls) {
                return new;
            }
            cls = new;
        }
    };
    let mut cls = refine(relabel(&u));
    while n_classes(&cls) < keep.len() {
        let mut sizes: HashMap<usize, usize> = HashMap::new();
        for v in cls.values() {
            *sizes.entry(*v).or_insert(0) += 1;
        }
        let c = *sizes.iter().filter(|(_, &v)| v > 1).map(|(k, _)| k).min().unwrap();
        let chosen = keep.iter().copied().filter(|i| cls[i] == c)
            .min_by(|a, b| (colour(*a), *a).cmp(&(colour(*b), *b))).unwrap();
        let ind: Vec<(u8, (usize, bool))> = keep.iter().map(|&i| (i, (cls[&i], i != chosen))).collect();
        cls = refine(relabel(&ind));
    }
    let mut out = keep.clone();
    out.sort_by_key(|i| cls[i]);
    Ok(out)
}
