use crate::error::DatagenError;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Opcode {
    // R-type
    Add, Sub, Xor, Or, And, Sll, Srl, Sra, Slt, Sltu,
    // I-type
    Addi, Xori, Ori, Andi, Slli, Srli, Srai, Slti, Sltiu,
    // B-type
    Beq, Bne, Blt, Bge, Bltu, Bgeu,
    // LOAD
    Lb, Lbu, Lh, Lhu, Lw,
    // STORE
    Sb, Sh, Sw,
    // U/J-type
    Lui, Auipc, Jal, Jalr,
}

impl Opcode {
    pub fn from_str(s: &str) -> Result<Self, DatagenError> {
        Ok(match s {
            "ADD" => Self::Add, "SUB" => Self::Sub, "XOR" => Self::Xor,
            "OR" => Self::Or, "AND" => Self::And,
            "SLL" => Self::Sll, "SRL" => Self::Srl, "SRA" => Self::Sra,
            "SLT" => Self::Slt, "SLTU" => Self::Sltu,
            "ADDI" => Self::Addi, "XORI" => Self::Xori, "ORI" => Self::Ori,
            "ANDI" => Self::Andi,
            "SLLI" => Self::Slli, "SRLI" => Self::Srli, "SRAI" => Self::Srai,
            "SLTI" => Self::Slti, "SLTIU" => Self::Sltiu,
            "BEQ" => Self::Beq, "BNE" => Self::Bne, "BLT" => Self::Blt,
            "BGE" => Self::Bge, "BLTU" => Self::Bltu, "BGEU" => Self::Bgeu,
            "LB" => Self::Lb, "LBU" => Self::Lbu, "LH" => Self::Lh,
            "LHU" => Self::Lhu, "LW" => Self::Lw,
            "SB" => Self::Sb, "SH" => Self::Sh, "SW" => Self::Sw,
            "LUI" => Self::Lui, "AUIPC" => Self::Auipc,
            "JAL" => Self::Jal, "JALR" => Self::Jalr,
            other => return Err(DatagenError::UnsupportedOp(other.to_string())),
        })
    }

    pub fn is_r_type(self) -> bool {
        matches!(self,
            Self::Add | Self::Sub | Self::Xor | Self::Or | Self::And
            | Self::Sll | Self::Srl | Self::Sra | Self::Slt | Self::Sltu)
    }
    pub fn is_i_type(self) -> bool {
        matches!(self,
            Self::Addi | Self::Xori | Self::Ori | Self::Andi
            | Self::Slli | Self::Srli | Self::Srai | Self::Slti | Self::Sltiu)
    }
    pub fn is_b_type(self) -> bool {
        matches!(self,
            Self::Beq | Self::Bne | Self::Blt | Self::Bge | Self::Bltu | Self::Bgeu)
    }
    pub fn is_load(self) -> bool {
        matches!(self, Self::Lb | Self::Lbu | Self::Lh | Self::Lhu | Self::Lw)
    }
    pub fn is_store(self) -> bool {
        matches!(self, Self::Sb | Self::Sh | Self::Sw)
    }

    /// Branch opcodes map to their *_COND SSA op variant.
    pub fn branch_cond_ssaop(self) -> Option<SsaOp> {
        Some(match self {
            Self::Beq => SsaOp::BeqCond, Self::Bne => SsaOp::BneCond,
            Self::Blt => SsaOp::BltCond, Self::Bge => SsaOp::BgeCond,
            Self::Bltu => SsaOp::BltuCond, Self::Bgeu => SsaOp::BgeuCond,
            _ => return None,
        })
    }

    /// Map an opcode to the SSA node op it lowers to as-is (for ALU ops).
    pub fn alu_ssaop(self) -> SsaOp {
        match self {
            Self::Add => SsaOp::Add, Self::Sub => SsaOp::Sub,
            Self::Xor => SsaOp::Xor, Self::Or => SsaOp::Or, Self::And => SsaOp::And,
            Self::Sll => SsaOp::Sll, Self::Srl => SsaOp::Srl, Self::Sra => SsaOp::Sra,
            Self::Slt => SsaOp::Slt, Self::Sltu => SsaOp::Sltu,
            Self::Addi => SsaOp::Addi, Self::Xori => SsaOp::Xori,
            Self::Ori => SsaOp::Ori, Self::Andi => SsaOp::Andi,
            Self::Slli => SsaOp::Slli, Self::Srli => SsaOp::Srli, Self::Srai => SsaOp::Srai,
            Self::Slti => SsaOp::Slti, Self::Sltiu => SsaOp::Sltiu,
            Self::Lb => SsaOp::Lb, Self::Lbu => SsaOp::Lbu,
            Self::Lh => SsaOp::Lh, Self::Lhu => SsaOp::Lhu, Self::Lw => SsaOp::Lw,
            Self::Sb => SsaOp::Sb, Self::Sh => SsaOp::Sh, Self::Sw => SsaOp::Sw,
            _ => panic!("alu_ssaop called on non-ALU/non-mem opcode {:?}", self),
        }
    }
}

/// Operations that appear inside an SSAGraph node. Superset of input opcodes
/// because SSA construction synthesizes pseudo-ops (CONST, INPUT, leaves, branch
/// comparators, SELECT_PC).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SsaOp {
    // Leaf ops.
    Input,      // payload: phys reg
    PcIn,
    MemIn,
    ConstImm,   // payload: i32 immediate
    ConstZero,
    Lui,        // payload: i32 imm (raw, before <<12)

    // ALU R/I ops (commutative variants tagged by COMMUTATIVE_OPS).
    Add, Sub, Xor, Or, And,
    Sll, Srl, Sra,
    Slt, Sltu,
    Addi, Xori, Ori, Andi,
    Slli, Srli, Srai,
    Slti, Sltiu,

    // Branch comparators.
    BeqCond, BneCond, BltCond, BgeCond, BltuCond, BgeuCond,

    SelectPc,   // (cond, taken, not_taken)

    // Memory (LOAD/STORE) — present in SSA but distance path raises.
    Lb, Lbu, Lh, Lhu, Lw,
    Sb, Sh, Sw,
}
