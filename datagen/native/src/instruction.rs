use crate::error::DatagenError;
use crate::opcode::Opcode;

/// Native mirror of `emulator.cpu_emulator.Instruction`.
/// Args are stored as i32 (register indices fit; immediates are RV32 sign-extended).
#[derive(Debug, Clone)]
pub struct Instruction {
    pub opcode: Opcode,
    pub args: Vec<i32>,
}

impl Instruction {
    pub fn new(opcode: Opcode, args: Vec<i32>) -> Self {
        Self { opcode, args }
    }

    /// Validate arg count for the opcode shape. Mirrors what the Python
    /// dispatch in to_ssa unpacks (see `to_ssa`, datagen/compare.py).
    pub fn validate(&self) -> Result<(), DatagenError> {
        let n = self.args.len();
        let op = self.opcode;
        let expected = if op.is_r_type() || op.is_i_type() || op.is_b_type()
                       || op.is_load() || op.is_store() {
            3
        } else if matches!(op, Opcode::Lui | Opcode::Auipc | Opcode::Jal) {
            2
        } else if op == Opcode::Jalr {
            3
        } else {
            // Should be unreachable: Opcode covers exactly RV32I.
            return Err(DatagenError::InvalidInput(format!(
                "no arg-count rule for opcode {:?}", op)));
        };
        if n != expected {
            return Err(DatagenError::InvalidInput(format!(
                "{:?} expects {} args, got {}", self.opcode, expected, n)));
        }
        Ok(())
    }
}
