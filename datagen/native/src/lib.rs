//! Rust implementation of the per-chunk records `datagen/compare.py` builds
//! (`precompute_chunk`'s structural analysis and `_register_file_fields`, and
//! `pair_distance`), with the same results: integers exactly, floats to the
//! platform's `log1p` (datagen/tests/test_native.py).

use numpy::{IntoPyArray, PyArray2, PyReadonlyArray1, PyReadonlyArray2, PyUntypedArrayMethods};
use numpy::ndarray::{Array1, Array2, Array3};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList, PyTuple};

mod colour;
mod error;
mod eval;
mod fixed;
mod instruction;
mod opcode;
mod reads;
mod record;
mod roles;
mod sha1;
mod ssa;

use error::DatagenError;
use instruction::Instruction;
use opcode::Opcode;

/// A Python `list[Instruction]` (`.opcode: str`, `.args: tuple[int, ...]`).
fn convert_chunk(py_list: &Bound<'_, PyList>) -> PyResult<Vec<Instruction>> {
    let mut out = Vec::with_capacity(py_list.len());
    for item in py_list.iter() {
        let opcode_str: String = item.getattr("opcode")?.extract()?;
        let opcode = Opcode::from_str(&opcode_str).map_err(PyErr::from)?;
        let args_tuple: Bound<'_, PyTuple> = item.getattr("args")?.downcast_into()?;
        let args: Vec<i32> = args_tuple.iter()
            .map(|a| a.extract::<i64>().map(|v| v as i32))
            .collect::<PyResult<_>>()?;
        out.push(Instruction::new(opcode, args));
    }
    Ok(out)
}

/// The fixed state families: `bound` the bound states, `family` the role
/// fingerprint family, `read_witness` the read-detection witness (each n × 32).
#[pyfunction]
fn init(bound: PyReadonlyArray2<i32>, family: PyReadonlyArray2<i32>, read_witness: PyReadonlyArray2<i32>) -> PyResult<()> {
    let _ = fixed::FIXED.set(fixed::Fixed {
        bound: bound.as_slice()?.to_vec(), n_bound: bound.shape()[0],
        family: family.as_slice()?.to_vec(), n_family: family.shape()[0],
        read_witness: read_witness.as_slice()?.to_vec(), n_read: read_witness.shape()[0],
    });
    Ok(())
}

/// Everything structural about one chunk, and its executor.
struct Inner {
    instrs: Vec<Instruction>,
    g: ssa::SSAGraph,
    live: Vec<bool>,
    inputs: Vec<u8>,
    pc_explicit: bool,
    reg_outs: Vec<u8>,
    behavioral_inputs: Vec<u8>,
    outs: Vec<u8>,
    deps: Vec<(u8, Vec<u8>)>,
    colouring: colour::Colouring,
    roles: Vec<u8>,
}

const MAX_OUTPUT_SLOTS: usize = 16;

impl Inner {
    fn new(instrs: Vec<Instruction>) -> Result<Self, DatagenError> {
        let g = ssa::to_ssa(&instrs)?;
        let live = ssa::live_nodes(&g);
        let inputs = ssa::live_input_regs(&g, &live);
        let (reg, pc, _mem) = ssa::split_outputs(&g);
        let mut reg_outs: Vec<u8> = reg.iter().map(|&(r, _)| r).collect();
        reg_outs.sort();
        let mut write_ordered = reg_outs.clone();
        write_ordered.sort_by_key(|r| g.output_for(*r).unwrap());
        let outs: Vec<u8> = write_ordered.into_iter().take(MAX_OUTPUT_SLOTS).collect();
        let behavioral_inputs = reads::input_order(&instrs)?;
        let colouring = colour::colouring(&instrs)?;
        let deps = colouring.output_inputs();
        let mut me = Inner { instrs, g, live, inputs, pc_explicit: pc.is_some(), reg_outs,
                             behavioral_inputs, outs, deps, colouring, roles: vec![] };
        if !me.outs.is_empty() {
            let mut cand: Vec<u8> = Vec::new();
            for r in &me.outs {
                if let Some((_, d)) = me.deps.iter().find(|(o, _)| o == r) {
                    cand.extend(d);
                }
            }
            cand.sort();
            cand.dedup();
            let roles = roles::canonical_inputs(&cand, |s, n| me.execute(s, n), &me.outs,
                                                |r| me.colouring.leaf_colour(r).to_string())?;
            me.roles = roles;
        }
        Ok(me)
    }

    fn execute(&self, states: &[i32], n: usize) -> Result<Vec<i32>, DatagenError> {
        Ok(eval::eval_ssa(&self.g, self.instrs.len(), states, n, Some(&self.live))?.out_regs)
    }

    fn records(&self, own: &[i32], nf: usize, witness: &[i32], w: usize, max_len: usize,
               canonical_only: bool) -> Result<record::Records, DatagenError> {
        record::register_file_fields(&|s: &[i32], n: usize| self.execute(s, n), &self.roles, &self.outs,
                                     max_len, own, nf, witness, w, canonical_only)
    }
}

#[pyclass]
struct Analysis {
    inner: Inner,
}

fn regs<'py>(py: Python<'py>, v: &[u8]) -> Bound<'py, PyList> {
    PyList::new_bound(py, v.iter().map(|&r| r as i64))
}

#[pymethods]
impl Analysis {
    #[new]
    fn new(chunk: &Bound<'_, PyList>) -> PyResult<Self> {
        Ok(Analysis { inner: Inner::new(convert_chunk(chunk)?).map_err(PyErr::from)? })
    }
    #[getter] fn inputs<'py>(&self, py: Python<'py>) -> Bound<'py, PyList> { regs(py, &self.inner.inputs) }
    #[getter] fn behavioral_inputs<'py>(&self, py: Python<'py>) -> Bound<'py, PyList> { regs(py, &self.inner.behavioral_inputs) }
    #[getter] fn reg_outs<'py>(&self, py: Python<'py>) -> Bound<'py, PyList> { regs(py, &self.inner.reg_outs) }
    #[getter] fn outs<'py>(&self, py: Python<'py>) -> Bound<'py, PyList> { regs(py, &self.inner.outs) }
    #[getter] fn roles<'py>(&self, py: Python<'py>) -> Bound<'py, PyList> { regs(py, &self.inner.roles) }
    #[getter] fn pc_explicit(&self) -> bool { self.inner.pc_explicit }
    /// Per output register, its input registers by colour then number.
    #[getter] fn deps<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new_bound(py);
        for (r, v) in &self.inner.deps {
            d.set_item(*r as i64, regs(py, v))?;
        }
        Ok(d)
    }
    /// Each live leaf register's colour.
    #[getter] fn colours<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new_bound(py);
        for (n, c) in &self.inner.colouring.colour {
            if let colour::Node::Leaf(r) = n {
                d.set_item(*r as i64, c)?;
            }
        }
        Ok(d)
    }
    fn execute<'py>(&self, py: Python<'py>, states: PyReadonlyArray2<'py, i32>) -> PyResult<Bound<'py, PyArray2<i32>>> {
        let n = states.shape()[0];
        let out = self.inner.execute(states.as_slice()?, n).map_err(PyErr::from)?;
        Ok(Array2::from_shape_vec((n, 32), out).unwrap().into_pyarray_bound(py))
    }
    /// `_register_file_fields` as a dict of arrays.
    fn records<'py>(&self, py: Python<'py>, own: PyReadonlyArray2<'py, i32>, witness: PyReadonlyArray2<'py, i32>,
                    max_len: usize, canonical_only: bool) -> PyResult<Bound<'py, PyDict>> {
        let (nf, w) = (own.shape()[0], witness.shape()[0]);
        let r = self.inner.records(own.as_slice()?, nf, witness.as_slice()?, w, max_len, canonical_only)
            .map_err(PyErr::from)?;
        records_dict(py, r, 2 * max_len, max_len, w, nf)
    }
}

fn records_dict<'py>(py: Python<'py>, r: record::Records, p: usize, l: usize, w: usize, nf: usize)
                     -> PyResult<Bound<'py, PyDict>> {
    let s = r.n_places;
    let d = PyDict::new_bound(py);
    d.set_item("rf_pos", Array3::from_shape_vec((s, p, w), r.rf_pos).unwrap().into_pyarray_bound(py))?;
    d.set_item("rf_pos_zero", Array2::from_shape_vec((s, p), r.rf_pos_zero).unwrap().into_pyarray_bound(py))?;
    d.set_item("rf_pos_one", Array2::from_shape_vec((s, p), r.rf_pos_one).unwrap().into_pyarray_bound(py))?;
    d.set_item("rf_wo", Array3::from_shape_vec((s, l, w), r.rf_wo).unwrap().into_pyarray_bound(py))?;
    d.set_item("rf_wo_zero", Array1::from_vec(r.rf_wo_zero).into_pyarray_bound(py))?;
    d.set_item("rf_wo_one", Array1::from_vec(r.rf_wo_one).into_pyarray_bound(py))?;
    d.set_item("rf_wo_free", Array1::from_vec(r.rf_wo_free).into_pyarray_bound(py))?;
    d.set_item("n_wo", r.n_wo)?;
    d.set_item("fr_in", Array2::from_shape_vec((p, nf), r.fr_in).unwrap().into_pyarray_bound(py))?;
    d.set_item("fr_change", Array2::from_shape_vec((p, nf), r.fr_change).unwrap().into_pyarray_bound(py))?;
    d.set_item("fr_wo", Array2::from_shape_vec((l, nf), r.fr_wo).unwrap().into_pyarray_bound(py))?;
    Ok(d)
}

/// A row's neighbours, each recorded at the row's own states (`own`, NF ×
/// 32) at the canonical placement, and its pair target against the row
/// (whose canonical-placement fields are passed): (fr_change (k, P, NF),
/// fr_wo (k, L, NF), n_wo (k,), target (k,)).
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn neighbour_records<'py>(py: Python<'py>, chunks: &Bound<'py, PyList>, own: PyReadonlyArray2<'py, i32>,
                          witness: PyReadonlyArray2<'py, i32>, max_len: usize,
                          row_pos: PyReadonlyArray2<'py, i32>, row_pos_zero: PyReadonlyArray1<'py, i64>,
                          row_pos_one: PyReadonlyArray1<'py, i64>, row_wo: PyReadonlyArray2<'py, i32>,
                          row_wo_zero: PyReadonlyArray1<'py, i64>, row_wo_one: PyReadonlyArray1<'py, i64>,
                          row_wo_free: PyReadonlyArray1<'py, f32>, row_n_wo: usize)
                          -> PyResult<Bound<'py, PyTuple>> {
    let (nf, w, p, l) = (own.shape()[0], witness.shape()[0], 2 * max_len, max_len);
    let (own_s, wit_s) = (own.as_slice()?, witness.as_slice()?);
    let row = record::Canon { pos: row_pos.as_slice()?, pos_zero: row_pos_zero.as_slice()?,
                              pos_one: row_pos_one.as_slice()?, wo: row_wo.as_slice()?,
                              wo_zero: row_wo_zero.as_slice()?, wo_one: row_wo_one.as_slice()?,
                              wo_free: row_wo_free.as_slice()?, n_wo: row_n_wo };
    let k = chunks.len();
    let mut fr_change = vec![0i32; k * p * nf];
    let mut fr_wo = vec![0i32; k * l * nf];
    let mut n_wo = vec![0i8; k];
    let mut target = vec![0f32; k];
    for (j, item) in chunks.iter().enumerate() {
        let lst: Bound<'_, PyList> = item.downcast_into()?;
        let inner = Inner::new(convert_chunk(&lst)?).map_err(PyErr::from)?;
        let r = inner.records(own_s, nf, wit_s, w, max_len, true).map_err(PyErr::from)?;
        let nb = record::Canon { pos: &r.rf_pos[..p * w], pos_zero: &r.rf_pos_zero[..p], pos_one: &r.rf_pos_one[..p],
                                 wo: &r.rf_wo[..l * w], wo_zero: &r.rf_wo_zero, wo_one: &r.rf_wo_one,
                                 wo_free: &r.rf_wo_free, n_wo: r.n_wo };
        target[j] = record::pair_distance(&row, &nb, p, l, w) as f32;
        fr_change[j * p * nf..(j + 1) * p * nf].copy_from_slice(&r.fr_change);
        fr_wo[j * l * nf..(j + 1) * l * nf].copy_from_slice(&r.fr_wo);
        n_wo[j] = r.n_wo as i8;
    }
    Ok(PyTuple::new_bound(py, [
        Array3::from_shape_vec((k, p, nf), fr_change).unwrap().into_pyarray_bound(py).into_any(),
        Array3::from_shape_vec((k, l, nf), fr_wo).unwrap().into_pyarray_bound(py).into_any(),
        Array1::from_vec(n_wo).into_pyarray_bound(py).into_any(),
        Array1::from_vec(target).into_pyarray_bound(py).into_any(),
    ]))
}

#[pymodule]
fn datagen_native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(init, m)?)?;
    m.add_function(wrap_pyfunction!(neighbour_records, m)?)?;
    m.add_class::<Analysis>()?;
    Ok(())
}
