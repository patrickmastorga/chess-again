//! Python bindings
//!
//! The compiled module is importable as `chess_again._rust`.

use chess_again_core::Board;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

/// Returns a fixed greeting, proving the extension module loaded.
#[pyfunction]
fn hello(name: &str) -> String {
    format!("hello {name} from Rust")
}

/// Counts leaf nodes reachable from `fen` at the given `depth` (perft).
#[pyfunction]
fn perft(fen: &str, depth: u32) -> PyResult<u64> {
    let mut board = Board::from_fen(fen).map_err(|err| PyValueError::new_err(err.to_string()))?;
    Ok(board.perft(depth))
}

#[pymodule]
fn _rust(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(hello, m)?)?;
    m.add_function(wrap_pyfunction!(perft, m)?)?;

    // Lets Python assert it is talking to the same build the Rust tests see.
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    Ok(())
}
