//! The fixed state families the records are taken at, drawn once in Python
//! (`bound_states`, the role family, the read witness) and handed over by
//! `init`.

use std::sync::OnceLock;

pub struct Fixed {
    pub bound: Vec<i32>,
    pub n_bound: usize,
    pub family: Vec<i32>,
    pub n_family: usize,
    pub read_witness: Vec<i32>,
    pub n_read: usize,
}

pub static FIXED: OnceLock<Fixed> = OnceLock::new();

pub fn get() -> &'static Fixed {
    FIXED.get().expect("datagen_native.init was not called")
}
