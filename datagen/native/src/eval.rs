//! SSA evaluator. Mirrors `_eval_ssa_numpy` in `datagen/compare.py`.
//!
//! Layout: one flat `Vec<i32>` of size `n_nodes * n_states`. Per-state values
//! are contiguous, so the inner loop is a tight stride-1 walk. Bool comparator
//! results are stored as 0/1 i32 — SELECT_PC then just tests `cond != 0`.
//!
//! The buffer is held in a caller-owned `EvalScratch` so callers that evaluate
//! many SSA graphs (e.g. tiled bijection enumeration in `distance::directional`)
//! can reuse the allocation across calls. uProf showed `clear_page_erms` and
//! `do_user_addr_fault` stealing ~14% of profile time before the pool — those
//! were almost entirely fresh-page faults from per-call eval allocation.

use crate::error::DatagenError;
use crate::ssa::{SSAGraph, PC_REG, MEM_REG};
use crate::opcode::SsaOp;

const SHIFT_MASK: i32 = 0x1f;

/// Reusable scratch storage for `eval_ssa_into`. One instance per evaluator
/// call site; resize on demand, hold across calls so allocations amortize.
#[derive(Default)]
pub struct EvalScratch {
    /// Per-node values, sized `n_nodes * n_states` per call. Contents
    /// overwritten on each call.
    pub values: Vec<i32>,
    /// Output register file `(n_states, 32)` row-major.
    pub out_regs: Vec<i32>,
    /// Output PCs, length `n_states`.
    pub out_pcs: Vec<i64>,
}

impl EvalScratch {
    pub fn new() -> Self { Self::default() }

    /// Ensure capacity for the upcoming call.
    fn prepare(&mut self, n_nodes: usize, n_states: usize) {
        let need_values = n_nodes * n_states;
        if self.values.len() < need_values {
            self.values.resize(need_values, 0);
        }
        let need_out = n_states * 32;
        if self.out_regs.len() < need_out {
            self.out_regs.resize(need_out, 0);
        }
        if self.out_pcs.len() < n_states {
            self.out_pcs.resize(n_states, 0);
        }
    }
}

/// Owned-output convenience: allocates a fresh `EvalScratch` and runs eval.
/// Callers in tight loops (distance) should use `eval_ssa_into` with a
/// reused `EvalScratch` instead.
pub struct EvalResult {
    pub out_regs: Vec<i32>,
    pub out_pcs: Vec<i64>,
}

pub fn eval_ssa(
    g: &SSAGraph,
    chunk_len: usize,
    anchor_states: &[i32],
    n_states: usize,
    live: Option<&[bool]>,
) -> Result<EvalResult, DatagenError> {
    let mut scratch = EvalScratch::new();
    eval_ssa_into(g, chunk_len, anchor_states, n_states, live, &mut scratch)?;
    let mut out_regs = std::mem::take(&mut scratch.out_regs);
    out_regs.truncate(n_states * 32);
    let mut out_pcs = std::mem::take(&mut scratch.out_pcs);
    out_pcs.truncate(n_states);
    Ok(EvalResult { out_regs, out_pcs })
}

/// Evaluate `g` on `anchor_states` (shape `n_states × 32`, row-major), writing
/// outputs into the caller-owned `scratch`. After the call, the relevant slices
/// are `scratch.out_regs[..n_states*32]` and `scratch.out_pcs[..n_states]`.
pub fn eval_ssa_into(
    g: &SSAGraph,
    chunk_len: usize,
    anchor_states: &[i32],
    n_states: usize,
    live: Option<&[bool]>,
    scratch: &mut EvalScratch,
) -> Result<(), DatagenError> {
    debug_assert_eq!(anchor_states.len(), n_states * 32);
    let n_nodes = g.nodes.len();
    scratch.prepare(n_nodes, n_states);

    let values = &mut scratch.values[..n_nodes * n_states];
    let is_live = |nid: usize| live.map_or(true, |l| l[nid]);

    for (nid, node) in g.nodes.iter().enumerate() {
        if !is_live(nid) { continue; }
        let dst_off = nid * n_states;
        match node.op {
            SsaOp::Input => {
                let reg = node.payload as usize;
                for s in 0..n_states {
                    values[dst_off + s] = anchor_states[s * 32 + reg];
                }
            }
            SsaOp::ConstZero | SsaOp::PcIn => {
                // PC_IN is treated as 0 in evaluation (`_eval_ssa_numpy`).
                for s in 0..n_states { values[dst_off + s] = 0; }
            }
            SsaOp::ConstImm => {
                let v = node.payload as i32;
                for s in 0..n_states { values[dst_off + s] = v; }
            }
            SsaOp::Lui => {
                // payload is the raw imm; lui shifts << 12.
                // i64 detour matches Python's int64-then-int32 truncation.
                let v = ((node.payload as i64) << 12) as i32;
                for s in 0..n_states { values[dst_off + s] = v; }
            }
            SsaOp::MemIn => return Err(DatagenError::MemoryNotSupported),

            SsaOp::Add | SsaOp::Addi => bin_op(values, n_states, node, dst_off,
                |a, b| (a as u32).wrapping_add(b as u32) as i32),
            SsaOp::Sub => bin_op(values, n_states, node, dst_off,
                |a, b| (a as u32).wrapping_sub(b as u32) as i32),
            SsaOp::Xor | SsaOp::Xori => bin_op(values, n_states, node, dst_off, |a, b| a ^ b),
            SsaOp::Or  | SsaOp::Ori  => bin_op(values, n_states, node, dst_off, |a, b| a | b),
            SsaOp::And | SsaOp::Andi => bin_op(values, n_states, node, dst_off, |a, b| a & b),

            SsaOp::Sll | SsaOp::Slli => bin_op(values, n_states, node, dst_off,
                |a, b| ((a as u32) << ((b & SHIFT_MASK) as u32)) as i32),
            SsaOp::Srl | SsaOp::Srli => bin_op(values, n_states, node, dst_off,
                |a, b| ((a as u32) >> ((b & SHIFT_MASK) as u32)) as i32),
            SsaOp::Sra | SsaOp::Srai => bin_op(values, n_states, node, dst_off,
                |a, b| a >> (b & SHIFT_MASK)),

            SsaOp::Slt | SsaOp::Slti => bin_op(values, n_states, node, dst_off,
                |a, b| (a < b) as i32),
            SsaOp::Sltu | SsaOp::Sltiu => bin_op(values, n_states, node, dst_off,
                |a, b| ((a as u32) < (b as u32)) as i32),

            SsaOp::BeqCond => bin_op(values, n_states, node, dst_off, |a, b| (a == b) as i32),
            SsaOp::BneCond => bin_op(values, n_states, node, dst_off, |a, b| (a != b) as i32),
            SsaOp::BltCond => bin_op(values, n_states, node, dst_off, |a, b| (a < b) as i32),
            SsaOp::BgeCond => bin_op(values, n_states, node, dst_off, |a, b| (a >= b) as i32),
            SsaOp::BltuCond => bin_op(values, n_states, node, dst_off,
                |a, b| ((a as u32) < (b as u32)) as i32),
            SsaOp::BgeuCond => bin_op(values, n_states, node, dst_off,
                |a, b| ((a as u32) >= (b as u32)) as i32),

            SsaOp::SelectPc => {
                let (c, t, nt) = (node.operands[0] as usize, node.operands[1] as usize,
                                  node.operands[2] as usize);
                let c_off = c * n_states;
                let t_off = t * n_states;
                let nt_off = nt * n_states;
                for s in 0..n_states {
                    values[dst_off + s] = if values[c_off + s] != 0 {
                        values[t_off + s]
                    } else {
                        values[nt_off + s]
                    };
                }
            }

            SsaOp::Lb | SsaOp::Lbu | SsaOp::Lh | SsaOp::Lhu | SsaOp::Lw
            | SsaOp::Sb | SsaOp::Sh | SsaOp::Sw => {
                return Err(DatagenError::MemoryNotSupported);
            }
        }
    }

    // Build out_regs as a copy of anchor_states with each non-PC/MEM modified
    // register overwritten. Initialize the relevant slice from anchor_states
    // first (don't trust whatever was left in scratch from a previous call).
    let out_regs = &mut scratch.out_regs[..n_states * 32];
    out_regs.copy_from_slice(anchor_states);
    let mut pc_id: Option<u32> = None;
    for &(r, nid) in &g.output_versions {
        if r == PC_REG {
            pc_id = Some(nid);
        } else if r == MEM_REG {
            // ignored
        } else {
            let src_off = (nid as usize) * n_states;
            for s in 0..n_states {
                out_regs[s * 32 + r as usize] = values[src_off + s];
            }
        }
    }

    let out_pcs = &mut scratch.out_pcs[..n_states];
    if let Some(nid) = pc_id {
        let off = (nid as usize) * n_states;
        for s in 0..n_states {
            out_pcs[s] = (values[off + s] as i64) & 0xFFFF_FFFFi64;
        }
    } else {
        let pc = (4 * chunk_len) as i64;
        for s in 0..n_states { out_pcs[s] = pc; }
    }

    Ok(())
}

#[inline(always)]
fn bin_op<F>(values: &mut [i32], n_states: usize, node: &crate::ssa::SSANode,
             dst_off: usize, f: F)
where F: Fn(i32, i32) -> i32 {
    let a_off = (node.operands[0] as usize) * n_states;
    let b_off = (node.operands[1] as usize) * n_states;
    for s in 0..n_states {
        let a = values[a_off + s];
        let b = values[b_off + s];
        values[dst_off + s] = f(a, b);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ssa::{SSAGraph, SSANode, PC_REG};
    use crate::opcode::SsaOp;

    /// Build a graph: INPUT(reg a) , INPUT(reg b) , <op>(a,b) -> output reg `rd`.
    /// Node layout: 0 = Input(a), 1 = Input(b), 2 = op. output_versions = [(rd, 2)].
    fn binop_graph(op: SsaOp, reg_a: u8, reg_b: u8, rd: u8) -> SSAGraph {
        let mut g = SSAGraph::default();
        g.nodes.push(SSANode { op: SsaOp::Input, operands: vec![], payload: reg_a as i64 });
        g.nodes.push(SSANode { op: SsaOp::Input, operands: vec![], payload: reg_b as i64 });
        g.nodes.push(SSANode { op, operands: vec![0, 1], payload: 0 });
        g.output_versions.push((rd, 2));
        g
    }

    /// One anchor state with reg `a`=va, reg `b`=vb. Returns flat (1,32) buffer.
    fn one_state(a: u8, va: i32, b: u8, vb: i32) -> Vec<i32> {
        let mut s = vec![0i32; 32];
        s[a as usize] = va;
        s[b as usize] = vb;
        s
    }

    fn eval_binop(op: SsaOp, va: i32, vb: i32) -> i32 {
        // regs: a=1, b=2, rd=3.
        let g = binop_graph(op, 1, 2, 3);
        let anchors = one_state(1, va, 2, vb);
        let r = eval_ssa(&g, 1, &anchors, 1, None).unwrap();
        r.out_regs[3]
    }

    #[test]
    fn sra_arithmetic_sign_fill() {
        // -8 >> 1 == -4 (sign bit replicated).
        assert_eq!(eval_binop(SsaOp::Sra, -8, 1), -4);
        // -1 >> 31 == -1.
        assert_eq!(eval_binop(SsaOp::Sra, -1, 31), -1);
        // 8 >> 1 == 4.
        assert_eq!(eval_binop(SsaOp::Sra, 8, 1), 4);
    }

    #[test]
    fn srl_logical_zero_fill() {
        // -8 == 0xFFFFFFF8; >> 1 logical == 0x7FFFFFFC.
        assert_eq!(eval_binop(SsaOp::Srl, -8, 1), 0x7FFF_FFFC);
        // -1 == 0xFFFFFFFF; >> 31 logical == 1.
        assert_eq!(eval_binop(SsaOp::Srl, -1, 31), 1);
    }

    #[test]
    fn shift_amount_masked_to_low_5_bits() {
        // shamt 33 & 0x1f == 1, so 1<<33 behaves as 1<<1 == 2.
        assert_eq!(eval_binop(SsaOp::Sll, 1, 33), 2);
        // shamt 32 & 0x1f == 0, so value unchanged.
        assert_eq!(eval_binop(SsaOp::Sll, 7, 32), 7);
        assert_eq!(eval_binop(SsaOp::Srl, -1, 32), -1);  // 0xFFFFFFFF >> 0
        assert_eq!(eval_binop(SsaOp::Sra, -4, 32), -4);
    }

    #[test]
    fn sltu_unsigned_comparison() {
        // 0xFFFFFFFF (-1 i32) is the LARGEST unsigned, so NOT < 1.
        assert_eq!(eval_binop(SsaOp::Sltu, -1, 1), 0);
        // 1 < 0xFFFFFFFF unsigned -> 1.
        assert_eq!(eval_binop(SsaOp::Sltu, 1, -1), 1);
        // Signed Slt would give the opposite for the first case: -1 < 1 -> 1.
        assert_eq!(eval_binop(SsaOp::Slt, -1, 1), 1);
    }

    #[test]
    fn bltu_cond_unsigned_comparison() {
        // BLTU condition is unsigned: 0xFFFFFFFF < 1 is false.
        assert_eq!(eval_binop(SsaOp::BltuCond, -1, 1), 0);
        assert_eq!(eval_binop(SsaOp::BltuCond, 1, -1), 1);
        // BGEU: 0xFFFFFFFF >= 1 unsigned -> 1.
        assert_eq!(eval_binop(SsaOp::BgeuCond, -1, 1), 1);
    }

    #[test]
    fn lui_shift_left_12_with_i32_truncation() {
        // imm=1 -> 1<<12 == 4096.
        let mut g = SSAGraph::default();
        g.nodes.push(SSANode { op: SsaOp::Lui, operands: vec![], payload: 1 });
        g.output_versions.push((5, 0));
        let anchors = vec![0i32; 32];
        let r = eval_ssa(&g, 1, &anchors, 1, None).unwrap();
        assert_eq!(r.out_regs[5], 4096);

        // imm=0x80000 -> 0x80000<<12 == 0x8000_0000, truncates to i32 MIN.
        let mut g2 = SSAGraph::default();
        g2.nodes.push(SSANode { op: SsaOp::Lui, operands: vec![], payload: 0x80000 });
        g2.output_versions.push((5, 0));
        let r2 = eval_ssa(&g2, 1, &anchors, 1, None).unwrap();
        assert_eq!(r2.out_regs[5], i32::MIN); // -2147483648
    }

    #[test]
    fn pc_fallthrough_is_4_times_chunk_len() {
        // No PC in output_versions -> out_pc = 4 * chunk_len for every state.
        let g = binop_graph(SsaOp::Add, 1, 2, 3);
        let anchors = one_state(1, 10, 2, 20);
        let r = eval_ssa(&g, 5, &anchors, 1, None).unwrap();
        assert_eq!(r.out_pcs[0], 20); // 4*5
    }

    #[test]
    fn pc_output_masked_to_32_bits() {
        // PC sourced from a value of -1 (0xFFFFFFFF) must come out as the
        // unsigned 32-bit 0xFFFFFFFF == 4294967295, not -1.
        let mut g = SSAGraph::default();
        g.nodes.push(SSANode { op: SsaOp::ConstImm, operands: vec![], payload: -1 });
        g.output_versions.push((PC_REG, 0));
        let anchors = vec![0i32; 32];
        let r = eval_ssa(&g, 1, &anchors, 1, None).unwrap();
        assert_eq!(r.out_pcs[0], 0xFFFF_FFFFi64); // 4294967295, not -1
    }

    #[test]
    fn unmodified_regs_pass_through_from_anchor() {
        // out_regs starts as a copy of anchor; only rd is overwritten.
        let g = binop_graph(SsaOp::Add, 1, 2, 3);
        let mut anchors = vec![0i32; 32];
        anchors[1] = 10; anchors[2] = 20; anchors[7] = 99;
        let r = eval_ssa(&g, 1, &anchors, 1, None).unwrap();
        assert_eq!(r.out_regs[3], 30);  // modified
        assert_eq!(r.out_regs[7], 99);  // untouched, passes through
        assert_eq!(r.out_regs[1], 10);  // input reg unchanged in output
    }

    #[test]
    fn add_wraps_modulo_2_32() {
        // i32::MAX + 1 wraps to i32::MIN (wrapping add).
        assert_eq!(eval_binop(SsaOp::Add, i32::MAX, 1), i32::MIN);
        assert_eq!(eval_binop(SsaOp::Sub, i32::MIN, 1), i32::MAX);
    }

    #[test]
    fn live_mask_skips_dead_nodes() {
        // Mark the op node dead -> its value slot stays 0, output reads 0.
        let g = binop_graph(SsaOp::Add, 1, 2, 3);
        let anchors = one_state(1, 10, 2, 20);
        let live = vec![true, true, false]; // node 2 (the Add) is dead
        let r = eval_ssa(&g, 1, &anchors, 1, Some(&live)).unwrap();
        // Add node never computed; its value buffer is 0, so out reg3 = 0.
        assert_eq!(r.out_regs[3], 0);
    }
}
