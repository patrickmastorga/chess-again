//! The V1 model: input projection, GAB encoder trunk and policy/value heads.
//!
//! This is a line-for-line port of `python/src/chess_again/network/model.py`.
//! The two must stay exact copies of each other: they share architecture,
//! parameter names, initialisation and forward-pass semantics, so that weights
//! exported from the Python model load into this one unchanged. Any edit here
//! has to be mirrored in the Python file, and vice versa. The shape comments
//! throughout are load-bearing for that reason.

use burn::config::Config;
use burn::module::Module;
use burn::nn::{Linear, LinearConfig};
use burn::tensor::{Device, Tensor};

use crate::components::{
    GabEncoderBlock, GabEncoderBlockConfig, GabTemplates, PolicyHead, PolicyHeadConfig, ValueHead,
    ValueHeadConfig,
};

pub const N_INPUT_FEATURES: usize = 20;

/// Architecture hyperparameters for [`V1Model`].
///
/// Mirrors `V1Config` in `python/src/chess_again/network/model.py`.
#[derive(Config, Debug)]
pub struct V1Config {
    pub d_model: usize,
    pub n_blocks: usize,
    pub block: GabEncoderBlockConfig,
    pub policy: PolicyHeadConfig,
    pub value: ValueHeadConfig,
}

// Based on Chessformer 2.5M ablation, total 2,221,955 parameters
pub const V1_2M_CONFIG: V1Config = V1Config {
    d_model: 192,
    n_blocks: 8,
    block: GabEncoderBlockConfig {
        d_model: 192,
        n_heads: 6,
        d_head: 32,
        d_ff: 192,
        d_1: Some(8),
        d_2: 32,
        d_3: 32,
    },
    policy: PolicyHeadConfig { d_model: 192 },
    value: ValueHeadConfig {
        d_model: 192,
        d_hidden: 128,
    },
};

/// Based on Chessformer MAIA-5M, total 5,061,379 parameters
pub const V1_5M_CONFIG: V1Config = V1Config {
    d_model: 256,
    n_blocks: 8,
    block: GabEncoderBlockConfig {
        d_model: 256,
        n_heads: 8,
        d_head: 32,
        d_ff: 512,
        d_1: None,
        d_2: 64,
        d_3: 64,
    },
    policy: PolicyHeadConfig { d_model: 256 },
    value: ValueHeadConfig {
        d_model: 256,
        d_hidden: 128,
    },
};

// Medium-sized model, total 20,699,683 parameters
pub const V1_20M_CONFIG: V1Config = V1Config {
    d_model: 512,
    n_blocks: 10,
    block: GabEncoderBlockConfig {
        d_model: 512,
        n_heads: 16,
        d_head: 32,
        d_ff: 768,
        d_1: Some(16),
        d_2: 64,
        d_3: 64,
    },
    policy: PolicyHeadConfig { d_model: 512 },
    value: ValueHeadConfig {
        d_model: 512,
        d_hidden: 128,
    },
};

/// The V1 network: input projection, GAB encoder trunk and the two heads.
///
/// Mirrors `V1Model` in `python/src/chess_again/network/model.py`. Parameter
/// names must match the Python module exactly, since that is what lets
/// `load_model` map an exported `state_dict` onto these fields.
#[derive(Module, Debug)]
pub struct V1Model {
    input_proj: Linear,
    gab_templates: GabTemplates,
    blocks: Vec<GabEncoderBlock>,
    policy: PolicyHead,
    value: ValueHead,
}

impl V1Config {
    /// Builds a model with random weights using this architecture.
    pub fn init(&self, device: &Device) -> V1Model {
        assert_eq!(self.d_model, self.block.d_model);
        assert_eq!(self.d_model, self.policy.d_model);
        assert_eq!(self.d_model, self.value.d_model);

        V1Model {
            input_proj: LinearConfig::new(N_INPUT_FEATURES, self.d_model).init(device),
            gab_templates: self.block.init_templates(device),
            blocks: (0..self.n_blocks)
                .map(|_| self.block.init(device))
                .collect(),
            policy: self.policy.init(device),
            value: self.value.init(device),
        }
    }
}

impl V1Model {
    /// Runs a forward pass over a batch of encoded boards.
    ///
    /// # Shape
    /// - `input`: `[B, 64, 20]` raw board encoding
    /// - returns: a [`V1Output`] with the flattened policy vector and the
    ///   value head logits
    pub fn forward(&self, input: Tensor<3>) -> V1Output {
        // [B, 64, 20] -> [B, 64, 192] shared-token linear projection.
        let tokens = self.input_proj.forward(input);

        // Trunk; each block generates its own GAB templates and projects them
        // through the shared bias projection.
        let mut x = tokens;
        for block in &self.blocks {
            x = block.forward(x, &self.gab_templates);
        }

        // Heads.
        let policy_logits = self.policy.forward(x.clone());
        let wdl_logits = self.value.forward(x);

        V1Output {
            policy_logits,
            wdl_logits,
        }
    }
}

/// Per-head logits produced by one forward pass of [`V1Model`].
///
/// Mirrors `V1Output` in `python/src/chess_again/network/model.py`.
#[derive(Debug, Clone)]
pub struct V1Output {
    /// Flattened policy logits, `[B, 4352]`: the 4096 `source * 64 + dest`
    /// from-to entries followed by the 256 promotion entries indexed
    /// `(from_file * 8 + to_file) * 4 + piece` (piece order: knight, bishop,
    /// rook, queen), matching [`chess_again_dataset::encode_move`].
    pub policy_logits: Tensor<2>,
    /// WDL logits (win / draw / loss), `[B, 3]`.
    pub wdl_logits: Tensor<2>,
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::components::{N_POLICY_CLASSES, N_SQUARES, N_WDL_CLASSES};
    use crate::default_device;

    #[test]
    fn forward_shapes_batched() {
        let device = default_device();
        let model = V1_2M_CONFIG.init(&device);
        let input = Tensor::<3>::zeros([2, N_SQUARES, N_INPUT_FEATURES], &device);
        let out = model.forward(input);

        assert_eq!(out.policy_logits.dims(), [2, N_POLICY_CLASSES]);
        assert_eq!(out.wdl_logits.dims(), [2, N_WDL_CLASSES]);
    }
}
