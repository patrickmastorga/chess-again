use crate::batch::encode_boards;
use crate::components::N_SQUARES;
use crate::model::{N_INPUT_FEATURES, V1Model};
use burn::tensor::{Tensor, TensorData, activation::softmax};
use chess_again_core::{Board, Color, Move};
use chess_again_dataset::encode_move;
use chess_again_mcts::Predictor;

impl Predictor for V1Model {
    fn predict(&self, board: &Board) -> (f32, Vec<(Move, f32)>) {
        // Inference runs on the default device, like encode_input.
        let device = crate::default_device();
        let input = encode_boards(std::slice::from_ref(board));
        let output = self.forward(Tensor::from_data(
            TensorData::new(input, [1, N_SQUARES, N_INPUT_FEATURES]),
            &device,
        ));
        let policy_logits: Vec<f32> = output
            .policy_logits
            .into_data()
            .try_to_vec()
            .expect("policy logits should be f32");
        let probabilities: Vec<f32> = softmax(output.wdl_logits, 1)
            .into_data()
            .try_to_vec::<f32>()
            .expect("WDL probabilities should be f32");
        let value = probabilities[0] - probabilities[2];
        let mirrored = board.side_to_move() == Color::Black;
        let moves = board
            .legal_moves()
            .into_iter()
            .map(|mv| {
                let indexed_mv = if mirrored { mv.mirrored() } else { mv };
                (mv, policy_logits[encode_move(indexed_mv)])
            })
            .collect();
        (value, moves)
    }
}
