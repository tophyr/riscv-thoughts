//! The encoder's structural colouring (datagen/signature.py: `dataflow`,
//! `live_nodes`, `colours` with every role ordered, `leaf_colours`,
//! `output_inputs`).

use std::collections::{HashMap, HashSet};

use crate::error::DatagenError;
use crate::instruction::Instruction;
use crate::opcode::Opcode;
use crate::sha1::hex12;

const WL_ROUNDS: usize = 8;

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Node {
    Leaf(u8),
    Op(usize),
}

pub struct Colouring {
    /// Per instruction, its two operand roles: a leaf, an earlier operation,
    /// or None for x0 / an immediate.
    pub edges: Vec<[Option<Node>; 2]>,
    /// (register, final writer), in order of first write.
    pub outputs: Vec<(u8, Node)>,
    pub colour: HashMap<Node, String>,
}

fn reads(ins: &Instruction) -> Result<[Option<i32>; 2], DatagenError> {
    let (op, a) = (ins.opcode, &ins.args);
    if op.is_r_type() {
        Ok([Some(a[1]), Some(a[2])])
    } else if op.is_i_type() || op == Opcode::Jalr {
        Ok([Some(a[1]), None])
    } else if op.is_b_type() {
        Ok([Some(a[0]), Some(a[1])])
    } else if matches!(op, Opcode::Lui | Opcode::Auipc | Opcode::Jal) {
        Ok([None, None])
    } else {
        Err(DatagenError::InvalidInput(format!("signature: memory op {:?} is out of scope", op)))
    }
}

fn dest(ins: &Instruction) -> Option<i32> {
    if ins.opcode.is_b_type() || ins.opcode.is_store() { None } else { Some(ins.args[0]) }
}

pub fn colouring(instrs: &[Instruction]) -> Result<Colouring, DatagenError> {
    let mut writer: [Option<Node>; 32] = [None; 32];
    let mut first_written: Vec<u8> = Vec::new();
    let mut edges = Vec::with_capacity(instrs.len());
    for (i, ins) in instrs.iter().enumerate() {
        let r = reads(ins)?;
        let kid = |x: Option<i32>| match x {
            None | Some(0) => None,
            Some(r) => Some(writer[r as usize].unwrap_or(Node::Leaf(r as u8))),
        };
        edges.push([kid(r[0]), kid(r[1])]);
        if let Some(rd) = dest(ins) {
            if rd != 0 {
                if writer[rd as usize].is_none() {
                    first_written.push(rd as u8);
                }
                writer[rd as usize] = Some(Node::Op(i));
            }
        }
    }
    let outputs: Vec<(u8, Node)> = first_written.iter().map(|&r| (r, writer[r as usize].unwrap())).collect();

    // Live nodes: reachable backwards from a final writer.
    let mut live: HashSet<Node> = HashSet::new();
    let mut stack: Vec<Node> = outputs.iter().map(|&(_, n)| n).collect();
    while let Some(n) = stack.pop() {
        if !live.insert(n) {
            continue;
        }
        if let Node::Op(i) = n {
            stack.extend(edges[i].iter().flatten().copied());
        }
    }

    let mut col: HashMap<Node, String> = live.iter()
        .map(|&n| (n, if matches!(n, Node::Leaf(_)) { "L".to_string() } else { "OP".to_string() }))
        .collect();
    let mut readers: HashMap<Node, Vec<(Node, usize)>> = live.iter().map(|&n| (n, Vec::new())).collect();
    for (i, kids) in edges.iter().enumerate() {
        if !live.contains(&Node::Op(i)) {
            continue;
        }
        for (role, k) in kids.iter().enumerate() {
            if let Some(k) = k {
                readers.get_mut(k).unwrap().push((Node::Op(i), role));
            }
        }
    }
    for _ in 0..WL_ROUNDS {
        let mut new = HashMap::with_capacity(col.len());
        for &n in live.iter() {
            let down = match n {
                Node::Op(i) => edges[i].iter()
                    .map(|k| k.map(|k| col[&k].as_str()).unwrap_or("x0"))
                    .collect::<Vec<_>>().join(","),
                Node::Leaf(_) => String::new(),
            };
            let mut up: Vec<String> = readers[&n].iter().map(|(p, role)| format!("{}@{}", col[p], role)).collect();
            up.sort();
            new.insert(n, hex12(&format!("{}|{}|{}", col[&n], down, up.join(","))));
        }
        col = new;
    }
    Ok(Colouring { edges, outputs, colour: col })
}

impl Colouring {
    /// Each live leaf register's colour.
    pub fn leaf_colour(&self, r: u8) -> &str {
        self.colour.get(&Node::Leaf(r)).map(|s| s.as_str()).unwrap_or("")
    }

    /// Per output register, the input registers its value depends on, by
    /// leaf colour then register number (`output_inputs`).
    pub fn output_inputs(&self) -> Vec<(u8, Vec<u8>)> {
        let mut out = Vec::with_capacity(self.outputs.len());
        for &(reg, node) in &self.outputs {
            let mut leaves: Vec<u8> = Vec::new();
            let mut seen: HashSet<Node> = HashSet::new();
            let mut stack = vec![node];
            while let Some(n) = stack.pop() {
                if !seen.insert(n) {
                    continue;
                }
                match n {
                    Node::Leaf(r) => { if !leaves.contains(&r) { leaves.push(r); } }
                    Node::Op(i) => stack.extend(self.edges[i].iter().flatten().copied()),
                }
            }
            leaves.sort_by(|a, b| (self.leaf_colour(*a), *a).cmp(&(self.leaf_colour(*b), *b)));
            out.push((reg, leaves));
        }
        out
    }
}
