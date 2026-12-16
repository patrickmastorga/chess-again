use burn::module::Module;
use burn::tensor::{Tensor, TensorData};

use chess_again_network::default_device;
use chess_again_network::model::{N_INPUT_FEATURES, V1_5M_CONFIG};
use chess_again_network::{N_SQUARES, load_model};

const BATCH_SIZE: usize = 1;
const CHECKPOINT: &str = "models/v1_5m.pth";

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let device = default_device();
    let model = load_model(CHECKPOINT, &V1_5M_CONFIG, &device)?;
    println!("device: {device:?}");
    println!("loaded {} parameters from {CHECKPOINT}", model.num_params());

    // A fixed, non-trivial input so the output depends only on the weights.
    let n = BATCH_SIZE * N_SQUARES * N_INPUT_FEATURES;
    let values: Vec<f32> = (0..n).map(|i| i as f32 * 0.01).collect();
    let input = Tensor::<3>::from_data(
        TensorData::new(values, [BATCH_SIZE, N_SQUARES, N_INPUT_FEATURES]),
        &device,
    );
    let output = model.forward(input);
    println!("policy_logits: {:?}", output.policy_logits.dims());
    println!("wdl_logits:    {:?}", output.wdl_logits.dims());

    let policy = output.policy_logits.into_data().try_to_vec::<f32>().unwrap();
    let wdl = output.wdl_logits.into_data().try_to_vec::<f32>().unwrap();
    println!("policy[0..4]: {:?}", &policy[..4]);
    println!("wdl:          {wdl:?}");
    Ok(())
}
