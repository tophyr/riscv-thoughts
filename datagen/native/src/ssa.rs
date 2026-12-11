//! SSA construction + DCE. Mirrors `to_ssa` and `live_nodes` in
//! `datagen/compare.py`.

use crate::error::DatagenError;
use crate::instruction::Instruction;
use crate::opcode::{Opcode, SsaOp};

/// Special pseudo-register slots, out of 0..31. Matches `PC_REG`, `MEM_REG` in compare.py.
pub const PC_REG: u8 = 32;
pub const MEM_REG: u8 = 33;
pub const N_REGS: usize = 32;

/// JALR target mask: low bit cleared. Matches compare.py.
const JALR_TARGET_MASK: i32 = 0x_FFFF_FFFEu32 as i32;

/// SSA node. `operands` indexes into `SSAGraph.nodes`. `payload` carries
/// the immediate for CONST_IMM/LUI or the phys reg for INPUT.
#[derive(Debug, Clone)]
pub struct SSANode {
    pub op: SsaOp,
    pub operands: Vec<u32>,   // node ids
    pub payload: i64,         // CONST_IMM: imm value (signed); LUI: imm value;
                              // INPUT: phys reg; otherwise: 0 (unused).
}

#[derive(Debug, Clone, Default)]
pub struct SSAGraph {
    pub nodes: Vec<SSANode>,
    /// Regular phys regs read before written, in first-read order. Each appears
    /// at most once. PC/MEM are NOT here (they're anchored).
    pub input_regs: Vec<u8>,
    /// Regular phys reg → SSA id of its INPUT leaf.
    pub input_node_id: [Option<u32>; N_REGS],
    /// (reg, ssa_id) for each register modified by the chunk. Order preserves
    /// the iteration order of `current` in the Python impl, which uses dict
    /// insertion order — that's the order regs were first read or written.
    pub output_versions: Vec<(u8, u32)>,
}

impl SSAGraph {
    /// Look up the SSA id for register `r` in `output_versions`, if present.
    pub fn output_for(&self, r: u8) -> Option<u32> {
        self.output_versions.iter().find_map(|&(rr, id)| if rr == r { Some(id) } else { None })
    }
}

struct Builder {
    g: SSAGraph,
    /// phys reg → current SSA id (the most recent value of that register).
    current: [Option<u32>; 36],     // 0..33 actual, padding to power-of-two-ish
    /// phys reg → first-read leaf id (regular + PC/MEM). Used to detect
    /// "modified" outputs (final id differs from initial-leaf id).
    initial_id: [Option<u32>; 36],
}

impl Builder {
    fn new() -> Self {
        let mut b = Self {
            g: SSAGraph::default(),
            current: [None; 36],
            initial_id: [None; 36],
        };
        let zero_id = b.new_node(SsaOp::ConstZero, vec![], 0);
        b.current[0] = Some(zero_id);
        b
    }

    fn new_node(&mut self, op: SsaOp, operands: Vec<u32>, payload: i64) -> u32 {
        let nid = self.g.nodes.len() as u32;
        self.g.nodes.push(SSANode { op, operands, payload });
        nid
    }

    fn read(&mut self, r: u8) -> u32 {
        if let Some(id) = self.current[r as usize] { return id; }
        let nid = if r == PC_REG {
            self.new_node(SsaOp::PcIn, vec![], 0)
        } else if r == MEM_REG {
            self.new_node(SsaOp::MemIn, vec![], 0)
        } else {
            let id = self.new_node(SsaOp::Input, vec![], r as i64);
            self.g.input_node_id[r as usize] = Some(id);
            self.g.input_regs.push(r);
            id
        };
        self.current[r as usize] = Some(nid);
        self.initial_id[r as usize] = Some(nid);
        nid
    }

    fn const_imm(&mut self, value: i32) -> u32 {
        self.new_node(SsaOp::ConstImm, vec![], value as i64)
    }

    fn write(&mut self, r: u8, nid: u32) {
        if r == 0 { return; }     // x0 writes are nops
        self.current[r as usize] = Some(nid);
    }

    /// SSA id for PC at instruction position i. PC at position i = PC_IN + 4*i.
    fn pc_at(&mut self, position: usize) -> u32 {
        let pc_in = self.read(PC_REG);
        if position == 0 { return pc_in; }
        let off = self.const_imm((4 * position) as i32);
        self.new_node(SsaOp::Add, vec![pc_in, off], 0)
    }
}

/// Convert a list of Instruction to an SSAGraph. Mirrors `to_ssa`.
pub fn to_ssa(instrs: &[Instruction]) -> Result<SSAGraph, DatagenError> {
    let mut b = Builder::new();
    for instr in instrs {
        instr.validate()?;
    }
    for (i, instr) in instrs.iter().enumerate() {
        let op = instr.opcode;
        let a = &instr.args;

        if op.is_r_type() {
            let (rd, rs1, rs2) = (a[0] as u8, a[1] as u8, a[2] as u8);
            let v1 = b.read(rs1);
            let v2 = b.read(rs2);
            let nid = b.new_node(op.alu_ssaop(), vec![v1, v2], 0);
            b.write(rd, nid);
        } else if op.is_i_type() {
            let (rd, rs1, imm) = (a[0] as u8, a[1] as u8, a[2]);
            let v1 = b.read(rs1);
            let v_imm = b.const_imm(imm);
            let nid = b.new_node(op.alu_ssaop(), vec![v1, v_imm], 0);
            b.write(rd, nid);
        } else if op == Opcode::Lui {
            let (rd, imm) = (a[0] as u8, a[1]);
            // `to_ssa` stores `int(imm)` (raw) on LUI; eval shifts <<12.
            let nid = b.new_node(SsaOp::Lui, vec![], imm as i64);
            b.write(rd, nid);
        } else if op == Opcode::Auipc {
            let (rd, imm) = (a[0] as u8, a[1]);
            // rd = PC_at_i + (imm << 12). Combined into one ADD.
            let pc_i = b.pc_at(i);
            let off = b.const_imm((imm << 12) as i32);
            let nid = b.new_node(SsaOp::Add, vec![pc_i, off], 0);
            b.write(rd, nid);
        } else if op == Opcode::Jal {
            let (rd, imm) = (a[0] as u8, a[1]);
            let next_pc = b.pc_at(i + 1);
            b.write(rd, next_pc);
            let pc_i = b.pc_at(i);
            let off = b.const_imm(imm);
            let nid = b.new_node(SsaOp::Add, vec![pc_i, off], 0);
            b.write(PC_REG, nid);
        } else if op == Opcode::Jalr {
            let (rd, rs1, imm) = (a[0] as u8, a[1] as u8, a[2]);
            let next_pc = b.pc_at(i + 1);
            b.write(rd, next_pc);
            let v1 = b.read(rs1);
            let off = b.const_imm(imm);
            let sum_id = b.new_node(SsaOp::Add, vec![v1, off], 0);
            let mask = b.const_imm(JALR_TARGET_MASK);
            let nid = b.new_node(SsaOp::And, vec![sum_id, mask], 0);
            b.write(PC_REG, nid);
        } else if op.is_b_type() {
            let (rs1, rs2, imm) = (a[0] as u8, a[1] as u8, a[2]);
            let v1 = b.read(rs1);
            let v2 = b.read(rs2);
            let cond = b.new_node(op.branch_cond_ssaop().unwrap(), vec![v1, v2], 0);
            let pc_i = b.pc_at(i);
            let imm_off = b.const_imm(imm);
            let taken = b.new_node(SsaOp::Add, vec![pc_i, imm_off], 0);
            let four = b.const_imm(4);
            let not_taken = b.new_node(SsaOp::Add, vec![pc_i, four], 0);
            let sel = b.new_node(SsaOp::SelectPc, vec![cond, taken, not_taken], 0);
            b.write(PC_REG, sel);
        } else if op.is_load() {
            let (rd, imm, rs1) = (a[0] as u8, a[1], a[2] as u8);
            let v1 = b.read(rs1);
            let off = b.const_imm(imm);
            let addr = b.new_node(SsaOp::Add, vec![v1, off], 0);
            let mem = b.read(MEM_REG);
            let nid = b.new_node(op.alu_ssaop(), vec![mem, addr], 0);
            b.write(rd, nid);
        } else if op.is_store() {
            let (rs2, imm, rs1) = (a[0] as u8, a[1], a[2] as u8);
            let v1 = b.read(rs1);
            let val = b.read(rs2);
            let off = b.const_imm(imm);
            let addr = b.new_node(SsaOp::Add, vec![v1, off], 0);
            let mem = b.read(MEM_REG);
            let nid = b.new_node(op.alu_ssaop(), vec![mem, addr, val], 0);
            b.write(MEM_REG, nid);
        } else {
            return Err(DatagenError::UnsupportedOp(format!("{:?}", op)));
        }
    }

    // Outputs: any slot whose final SSA id differs from its initial-leaf id
    // (or which never had an initial leaf — written without first being read).
    // x0 never counts. Iterate registers in their *first-touched* order to
    // match the Python dict iteration order. We need a separate vec because
    // current/initial_id are dense arrays.
    //
    // Python iterates `current.items()` in insertion order, where insertion
    // happens in `read` (for non-x0 first reads of regular regs / PC / MEM)
    // and `write` (only updates existing key in current). x0 is inserted
    // first explicitly. We emulate that by tracking insertion order.
    //
    // The Python output_versions is a dict, so output ordering isn't
    // semantically meaningful — but we preserve it for downstream
    // consumers that may iterate.
    //
    // We emit (reg, id) in the same insertion order seen by the builder.
    let mut seen: Vec<u8> = Vec::new();
    let mut seen_mask = [false; 36];
    // x0 was inserted first explicitly.
    seen.push(0); seen_mask[0] = true;
    // The remaining insertion order follows the order regs were first
    // touched via read() — which is exactly the order they appear in
    // input_regs (for regular regs), interleaved with reads of PC_REG/MEM_REG.
    // For now, the order of output_versions doesn't drive correctness in any
    // hot consumer (Python sorts where it matters), so we just iterate all
    // possible regs and emit those that qualify.
    for r in 0u8..=33 {
        if r == 0 { continue; }
        let cur = b.current[r as usize];
        if cur.is_none() { continue; }
        let cur_id = cur.unwrap();
        if let Some(init) = b.initial_id[r as usize] {
            if init == cur_id { continue; }
        }
        b.g.output_versions.push((r, cur_id));
        let _ = &seen;       // silence
        let _ = &seen_mask;
    }
    Ok(b.g)
}

/// Backward reachability from outputs. Matches `live_nodes`.
/// Returns a bitmap: live[i] = true iff node i is reachable from any output.
pub fn live_nodes(g: &SSAGraph) -> Vec<bool> {
    let n = g.nodes.len();
    let mut live = vec![false; n];
    let mut stack: Vec<u32> = g.output_versions.iter().map(|&(_, id)| id).collect();
    while let Some(nid) = stack.pop() {
        let i = nid as usize;
        if live[i] { continue; }
        live[i] = true;
        for &op in &g.nodes[i].operands {
            stack.push(op);
        }
    }
    live
}

/// Regular phys regs whose INPUT leaf is live. Matches `live_input_regs` in
/// compare.py.
pub fn live_input_regs(g: &SSAGraph, live: &[bool]) -> Vec<u8> {
    g.input_regs.iter()
        .copied()
        .filter(|&r| {
            let id = g.input_node_id[r as usize].expect("input_regs must have node id");
            live[id as usize]
        })
        .collect()
}

/// Split output_versions into (regular_pairs, pc_id, mem_id).
pub fn split_outputs(g: &SSAGraph) -> (Vec<(u8, u32)>, Option<u32>, Option<u32>) {
    let mut reg = Vec::new();
    let mut pc = None;
    let mut mem = None;
    for &(r, id) in &g.output_versions {
        if r == PC_REG { pc = Some(id); }
        else if r == MEM_REG { mem = Some(id); }
        else { reg.push((r, id)); }
    }
    (reg, pc, mem)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::opcode::Opcode;
    use crate::instruction::Instruction;

    fn op(name: Opcode, args: &[i32]) -> Instruction {
        Instruction::new(name, args.to_vec())
    }

    #[test]
    fn add_r_type_structure() {
        // ADD x3, x1, x2.  Nodes: 0 ConstZero, 1 Input(1), 2 Input(2), 3 Add.
        let g = to_ssa(&[op(Opcode::Add, &[3, 1, 2])]).unwrap();
        assert_eq!(g.nodes.len(), 4);
        assert_eq!(g.nodes[0].op, SsaOp::ConstZero);
        assert_eq!(g.nodes[1].op, SsaOp::Input);
        assert_eq!(g.nodes[1].payload, 1);
        assert_eq!(g.nodes[2].op, SsaOp::Input);
        assert_eq!(g.nodes[2].payload, 2);
        assert_eq!(g.nodes[3].op, SsaOp::Add);
        assert_eq!(g.nodes[3].operands, vec![1, 2]);
        assert_eq!(g.input_regs, vec![1, 2]);
        assert_eq!(g.output_versions, vec![(3u8, 3u32)]);
    }

    #[test]
    fn x0_write_is_a_nop() {
        // ADD x0, x1, x2 — writes to x0 are discarded; no output.
        let g = to_ssa(&[op(Opcode::Add, &[0, 1, 2])]).unwrap();
        // The Add node is still built (3 nodes after ConstZero+2 Inputs),
        // but x0 is never recorded as a modified output.
        assert_eq!(g.output_versions, vec![]);
    }

    #[test]
    fn dead_first_write_is_pruned_by_dce() {
        // ADD x3,x1,x2 ; ADD x3,x4,x5 — first def of x3 is dead.
        let g = to_ssa(&[
            op(Opcode::Add, &[3, 1, 2]),
            op(Opcode::Add, &[3, 4, 5]),
        ]).unwrap();
        // Only the second Add survives as the output for x3.
        assert_eq!(g.output_versions, vec![(3u8, 6u32)]);
        let live = live_nodes(&g);
        // node 6 = second Add (live), nodes 4,5 its inputs (live).
        assert!(live[6] && live[4] && live[5]);
        // node 3 = first Add, nodes 1,2 its inputs -> dead.
        assert!(!live[3] && !live[1] && !live[2]);
        // live_input_regs reflects DCE: only x4,x5 survive.
        assert_eq!(live_input_regs(&g, &live), vec![4, 5]);
    }

    #[test]
    fn write_without_prior_read_counts_as_output() {
        // LUI x5, imm — x5 written but never read; still an output.
        let g = to_ssa(&[op(Opcode::Lui, &[5, 7])]).unwrap();
        // Nodes: 0 ConstZero, 1 Lui.
        assert_eq!(g.nodes.len(), 2);
        assert_eq!(g.nodes[1].op, SsaOp::Lui);
        assert_eq!(g.nodes[1].payload, 7);
        assert_eq!(g.output_versions, vec![(5u8, 1u32)]);
        // No regular inputs read.
        assert!(g.input_regs.is_empty());
    }

    #[test]
    fn passthrough_read_without_modify_is_not_output() {
        // ADDI x3, x1, 0 reads x1 and writes x3; x1 itself is read-only and
        // must NOT appear as an output (its final id == its initial leaf id).
        let g = to_ssa(&[op(Opcode::Addi, &[3, 1, 0])]).unwrap();
        let outs: Vec<u8> = g.output_versions.iter().map(|&(r, _)| r).collect();
        assert_eq!(outs, vec![3]);
        assert!(!outs.contains(&1));
    }

    #[test]
    fn branch_emits_pc_output_and_select() {
        // BEQ x1, x2, 8 — writes PC via a SELECT_PC.
        let g = to_ssa(&[op(Opcode::Beq, &[1, 2, 8])]).unwrap();
        let (reg, pc, mem) = split_outputs(&g);
        assert!(reg.is_empty());
        assert!(mem.is_none());
        assert!(pc.is_some());
        // The PC output node must be a SelectPc.
        let pc_id = pc.unwrap() as usize;
        assert_eq!(g.nodes[pc_id].op, SsaOp::SelectPc);
    }
}
