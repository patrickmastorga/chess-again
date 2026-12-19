//! Python bindings
//!
//! The compiled module is importable as `chess_again._rust`.

mod dataloader;

use pyo3::prelude::*;

/// Returns a fixed greeting, proving the extension module loaded.
#[pyfunction]
fn hello(name: &str) -> String {
    format!("hello {name} from Rust")
}

#[pymodule]
fn _rust(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(hello, m)?)?;
    m.add_function(wrap_pyfunction!(dataloader::v1_pretrain_dataloader, m)?)?;
    m.add_class::<dataloader::V1Dataloader>()?;
    m.add_class::<dataloader::V1DataloaderIter>()?;
    m.add_class::<dataloader::PyV1Batch>()?;

    // Lets Python assert it is talking to the same build the Rust tests see.
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    Ok(())
}
