use std::path::Path;

use burn::store::{ModuleSnapshot, PytorchStore};
use burn::tensor::Device;

use crate::model::V1Model;

/// Errors that can occur while loading a checkpoint.
#[derive(Debug)]
pub enum LoadError {
    /// The file could not be read or parsed as a PyTorch archive.
    Store(String),
    /// The archive parsed but no tensor could be matched against the model.
    NoWeightsApplied,
    /// Parameters present in the model had no counterpart in the archive.
    MissingParams(Vec<String>),
    /// The store reported per-tensor failures while applying the checkpoint.
    ApplyErrors(Vec<String>),
}

impl std::fmt::Display for LoadError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            LoadError::Store(e) => write!(f, "failed to read PyTorch checkpoint: {e}"),
            LoadError::NoWeightsApplied => write!(
                f,
                "checkpoint parsed but no tensors matched the model; \
                 check that the file is a torch.save(state_dict) archive"
            ),
            LoadError::MissingParams(names) => {
                write!(f, "checkpoint is missing {} parameter(s): ", names.len())?;
                for (i, name) in names.iter().enumerate() {
                    if i > 0 {
                        write!(f, ", ")?;
                    }
                    write!(f, "{name}")?;
                }
                Ok(())
            }
            LoadError::ApplyErrors(errors) => {
                write!(f, "{} tensor(s) failed to apply: ", errors.len())?;
                for (i, error) in errors.iter().enumerate() {
                    if i > 0 {
                        write!(f, "; ")?;
                    }
                    write!(f, "{error}")?;
                }
                Ok(())
            }
        }
    }
}

impl std::error::Error for LoadError {}

/// Loads a PyTorch `state_dict` checkpoint into a freshly initialised
/// [`V1Model`].
///
/// # Shape
/// - `path`: a `.pth`/`.pt` file written with `torch.save(model.state_dict(), ...)`
/// - `config`: the architecture the checkpoint was trained with
/// - `device`: where the model's tensors are allocated
pub fn load_model(
    path: impl AsRef<Path>,
    config: &crate::model::V1Config,
    device: &Device,
) -> Result<V1Model, LoadError> {
    let mut model = config.init(device);

    let mut store = PytorchStore::from_file(path.as_ref().to_path_buf());
    let result = model
        .load_from(&mut store)
        .map_err(|e| LoadError::Store(e.to_string()))?;

    if result.applied.is_empty() {
        return Err(LoadError::NoWeightsApplied);
    }
    if !result.errors.is_empty() {
        return Err(LoadError::ApplyErrors(
            result.errors.iter().map(|e| e.to_string()).collect(),
        ));
    }
    if !result.missing.is_empty() {
        return Err(LoadError::MissingParams(
            result.missing.into_iter().map(|(path, _)| path).collect(),
        ));
    }

    Ok(model)
}
