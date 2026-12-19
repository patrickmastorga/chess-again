use numpy::{IntoPyArray, PyArray2, PyArray3, PyArrayMethods};
use pyo3::exceptions::{PyRuntimeError, PyStopIteration};
use pyo3::prelude::*;
use std::path::PathBuf;

use chess_again_dataset::{Dataloader, DataloaderIter, LoaderError, SingleMoveEvalRecord};
use chess_again_network::{N_INPUT_FEATURES, N_POLICY_CLASSES, N_WDL_CLASSES, V1Batch, batch_eval};

/// A batch of pretrain samples, exposing its buffers as numpy arrays.
#[pyclass(name = "V1Batch", frozen)]
pub struct PyV1Batch {
    batch_size: usize,
    input: Py<PyArray3<f32>>,
    policy_illegal_mask: Py<PyArray2<bool>>,
    policy_targets: Py<PyArray2<f32>>,
    wdl_targets: Py<PyArray2<f32>>,
}

impl PyV1Batch {
    /// Moves the batch's buffers into numpy arrays shaped for the model.
    fn new(py: Python<'_>, batch: V1Batch) -> PyResult<Self> {
        let input = batch
            .input
            .into_pyarray(py)
            .reshape((batch.batch_size, 64, N_INPUT_FEATURES))?
            .into();
        let policy_illegal_mask = batch
            .policy_illegal_mask
            .into_pyarray(py)
            .reshape((batch.batch_size, N_POLICY_CLASSES))?
            .into();
        let policy_targets = batch
            .policy_targets
            .into_pyarray(py)
            .reshape((batch.batch_size, N_POLICY_CLASSES))?
            .into();
        let wdl_targets = batch
            .wdl_targets
            .into_pyarray(py)
            .reshape((batch.batch_size, N_WDL_CLASSES))?
            .into();

        Ok(Self {
            batch_size: batch.batch_size,
            input,
            policy_illegal_mask,
            policy_targets,
            wdl_targets,
        })
    }
}

#[pymethods]
impl PyV1Batch {
    /// `[B, 64, 20]` input features, `float32`.
    #[getter]
    fn input(&self, py: Python<'_>) -> Py<PyArray3<f32>> {
        self.input.clone_ref(py)
    }

    /// `[B, 4352]`, `bool`, `True` where the move is illegal.
    #[getter]
    fn policy_illegal_mask(&self, py: Python<'_>) -> Py<PyArray2<bool>> {
        self.policy_illegal_mask.clone_ref(py)
    }

    /// `[B, 4352]`, `float32`, a distribution over the policy vector. Pretraining
    /// data is one-hot on the move played; self-play data is a visit distribution.
    #[getter]
    fn policy_targets(&self, py: Python<'_>) -> Py<PyArray2<f32>> {
        self.policy_targets.clone_ref(py)
    }

    /// `[B, 3]`, `float32`, a distribution over `WhiteWin, Draw, BlackWin`.
    #[getter]
    fn wdl_targets(&self, py: Python<'_>) -> Py<PyArray2<f32>> {
        self.wdl_targets.clone_ref(py)
    }

    /// Number of samples, which is short of the requested batch size on the
    /// last batch of a shard.
    #[getter]
    fn batch_size(&self) -> usize {
        self.batch_size
    }

    fn __len__(&self) -> usize {
        self.batch_size
    }

    fn __repr__(&self) -> String {
        format!(
            "V1Batch(batch_size={}, input=[{}, 64, 20], policy_illegal_mask=[{}, 4352], \
             policy_targets=[{}, 4352], wdl_targets=[{}, 3])",
            self.batch_size, self.batch_size, self.batch_size, self.batch_size, self.batch_size
        )
    }
}

/// Iterator over the batches of one shard.
#[pyclass]
pub struct V1DataloaderIter {
    iter: DataloaderIter<V1Batch>,
}

#[pymethods]
impl V1DataloaderIter {
    fn __iter__(slf: PyRef<'_, Self>) -> PyRef<'_, Self> {
        slf
    }

    fn __next__(&mut self, py: Python<'_>) -> PyResult<PyV1Batch> {
        // While waiting on a batch, release the GIL with `py.detach`
        let iter = &mut self.iter;
        let next = py.detach(move || iter.next());

        match next {
            None => Err(PyStopIteration::new_err(())),
            Some(Err(LoaderError::Io(error))) => Err(error.into()),
            Some(Err(LoaderError::Decode(error))) => {
                Err(PyRuntimeError::new_err(error.to_string()))
            }
            Some(Ok(batch)) => PyV1Batch::new(py, batch),
        }
    }
}

/// Source of batches for pretraining, one shard at a time.
#[pyclass(frozen)]
pub struct V1Dataloader {
    dataloader: Dataloader<SingleMoveEvalRecord, V1Batch, fn(Vec<SingleMoveEvalRecord>) -> V1Batch>,
}

#[pymethods]
impl V1Dataloader {
    /// Reads and decompresses the shard, then starts the worker threads.
    fn __iter__(&self, py: Python<'_>) -> PyResult<V1DataloaderIter> {
        // Decompression reads the whole shard and is the expensive part, and it
        // is synchronous, so this releases the GIL while it runs.
        let iter = py
            .detach(|| self.dataloader.iter())
            .map_err(|error| match error {
                LoaderError::Io(error) => error.into(),
                LoaderError::Decode(error) => PyRuntimeError::new_err(error.to_string()),
            })?;
        Ok(V1DataloaderIter { iter })
    }

    fn __repr__(&self) -> &'static str {
        "V1Dataloader(<shard>)"
    }
}

#[pyfunction]
pub fn v1_pretrain_dataloader(
    shard: PathBuf,
    batch_size: usize,
    num_workers: usize,
    seed: u64,
) -> V1Dataloader {
    V1Dataloader {
        dataloader: Dataloader::new(shard, batch_size, batch_eval, num_workers, seed),
    }
}
