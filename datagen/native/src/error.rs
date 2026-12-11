use pyo3::exceptions::{PyNotImplementedError, PyValueError};
use pyo3::PyErr;
use std::fmt;

#[derive(Debug)]
pub enum DatagenError {
    UnsupportedOp(String),
    MemoryNotSupported,
    CanonPositionOverflow,
    InvalidInput(String),
}

impl fmt::Display for DatagenError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnsupportedOp(s) => write!(f, "opcode {:?} not supported", s),
            Self::MemoryNotSupported => write!(f,
                "behavioral_distance V1 does not support memory ops (LOAD/STORE)"),
            Self::CanonPositionOverflow => write!(f,
                "pair needs more canonical positions than available (>31)"),
            Self::InvalidInput(s) => write!(f, "invalid input: {}", s),
        }
    }
}

impl std::error::Error for DatagenError {}

impl From<DatagenError> for PyErr {
    fn from(e: DatagenError) -> PyErr {
        match e {
            DatagenError::MemoryNotSupported => PyNotImplementedError::new_err(e.to_string()),
            DatagenError::UnsupportedOp(_) => PyValueError::new_err(e.to_string()),
            DatagenError::CanonPositionOverflow | DatagenError::InvalidInput(_) =>
                PyValueError::new_err(e.to_string()),
        }
    }
}
