//! Which reads an instruction's outputs depend on, decided once per form at
//! the fixed read-witness states, and the chunk's inputs in first-read order
//! (datagen/compare.py: `instruction_reads`, `_canonical_form_reads`,
//! `_input_order`).

use std::cell::RefCell;
use std::collections::HashMap;

use crate::error::DatagenError;
use crate::eval::eval_ssa;
use crate::fixed;
use crate::instruction::Instruction;
use crate::opcode::Opcode;
use crate::ssa::{live_nodes, to_ssa, N_REGS, PC_REG};

thread_local! {
    static FORMS: RefCell<HashMap<(Opcode, Vec<i32>), Vec<u8>>> = RefCell::new(HashMap::new());
}

fn source_regs(ins: &Instruction) -> &[i32] {
    let (op, a) = (ins.opcode, &ins.args[..]);
    if op.is_r_type() { &a[1..3] }
    else if op.is_b_type() { &a[0..2] }
    else if op.is_i_type() || op == Opcode::Jalr { &a[1..2] }
    else { &a[0..0] }
}

fn written_reg(ins: &Instruction) -> Option<u8> {
    let op = ins.opcode;
    if op.is_b_type() || op.is_store() || ins.args[0] == 0 { None } else { Some(ins.args[0] as u8) }
}

/// Relevant sources of an instruction in canonical form (sources x1, x2 in
/// read order, destination x3 unless it aliases a source).
fn canonical_form_reads(op: Opcode, args: &[i32]) -> Result<Vec<u8>, DatagenError> {
    let instr = [Instruction::new(op, args.to_vec())];
    let g = to_ssa(&instr)?;
    let live = live_nodes(&g);
    let f = fixed::get();
    let (w, n) = (&f.read_witness, f.n_read);
    let base = eval_ssa(&g, 1, w, n, Some(&live))?;
    let outs: Vec<usize> = g.output_versions.iter()
        .filter(|&&(r, _)| (r as usize) < N_REGS).map(|&(r, _)| r as usize).collect();
    let writes_pc = g.output_versions.iter().any(|&(r, _)| r == PC_REG);
    let mut relevant = Vec::new();
    for &r in &g.input_regs {
        let mut state = w.clone();
        for s in 0..n {
            state[s * 32 + r as usize] = !state[s * 32 + r as usize];
        }
        let e = eval_ssa(&g, 1, &state, n, Some(&live))?;
        let changed = (0..n).any(|s| outs.iter().any(|&o| e.out_regs[s * 32 + o] != base.out_regs[s * 32 + o]))
            || (writes_pc && e.out_pcs[..n] != base.out_pcs[..n]);
        if changed {
            relevant.push(r);
        }
    }
    Ok(relevant)
}

/// The source registers an instruction's outputs depend on, in read order.
pub fn instruction_reads(ins: &Instruction) -> Result<Vec<u8>, DatagenError> {
    let mut canon: Vec<(i32, i32)> = vec![(0, 0)];
    for &r in source_regs(ins) {
        if !canon.iter().any(|&(k, _)| k == r) {
            let c = canon.len() as i32;
            canon.push((r, c));
        }
    }
    let to_canon = |r: i32| canon.iter().find(|&&(k, _)| k == r).map(|&(_, c)| c);
    let op = ins.opcode;
    let mut args = ins.args.clone();
    let pos: &[usize] = if op.is_r_type() { &[1, 2] } else if op.is_b_type() { &[0, 1] } else { &[1] };
    if op.is_r_type() || op.is_b_type() || op.is_i_type() || op == Opcode::Jalr {
        for &i in pos {
            args[i] = to_canon(args[i]).unwrap();
        }
    }
    if !op.is_b_type() {
        let rd = ins.args[0];
        args[0] = to_canon(rd).unwrap_or(if rd == 0 { 0 } else { 3 });
    }
    let key = (op, args);
    let rel = FORMS.with(|m| m.borrow().get(&key).cloned());
    let rel = match rel {
        Some(v) => v,
        None => {
            let v = canonical_form_reads(key.0, &key.1)?;
            FORMS.with(|m| m.borrow_mut().insert(key, v.clone()));
            v
        }
    };
    let inverse = |c: u8| canon.iter().find(|&&(_, cc)| cc == c as i32).map(|&(k, _)| k as u8).unwrap();
    Ok(rel.into_iter().map(inverse).collect())
}

/// The chunk's inputs in first-read order, a dead instruction's reads included.
pub fn input_order(chunk: &[Instruction]) -> Result<Vec<u8>, DatagenError> {
    let mut order: Vec<u8> = Vec::new();
    let mut written = [false; 32];
    for ins in chunk {
        for r in instruction_reads(ins)? {
            if !written[r as usize] && !order.contains(&r) {
                order.push(r);
            }
        }
        if let Some(rd) = written_reg(ins) {
            written[rd as usize] = true;
        }
    }
    Ok(order)
}
