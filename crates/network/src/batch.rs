use crate::components::N_POLICY_CLASSES;
use chess_again_core::{Board, Color, GameResult};
use chess_again_dataset::{N_MOVE_CODES, SingleMoveRecord, encode_move};

const N_SQUARES: usize = 64;
const N_INPUT_FEATURES: usize = 20;

// The dataset stores each move as a move code, while the model predicts a
// flattened policy vector. Here the two happen to coincide one-to-one, so a
// move code is used directly as a policy index. This assert is what ties the
// two vocabularies together; it is the only place that knows they coincide.
const _: () = assert!(N_MOVE_CODES == N_POLICY_CLASSES);

#[derive(Debug, Clone)]
pub struct V1Batch {
    // input of size [B, 64, 20]
    pub input: Vec<f32>,
    // policy illegal mask of size [B, 4352]: 1 where the index is an illegal move,
    // so masked logits are excluded from the policy loss.
    pub policy_illegal_mask: Vec<bool>,
    // output policy targets of size [B], each an index into the policy vector.
    // `i64` because that is the dtype `cross_entropy` requires of its targets.
    pub policy_targets: Vec<i64>,
    // output WDL targets of size [B], each an index into the value head's output
    pub wdl_targets: Vec<i64>,
}

pub fn batch(records: Vec<SingleMoveRecord>) -> V1Batch {
    let batch_size = records.len();
    let mut input = Vec::with_capacity(batch_size * N_SQUARES * N_INPUT_FEATURES);
    let mut policy_illegal_mask = vec![true; batch_size * N_POLICY_CLASSES];
    let mut policy_targets: Vec<i64> = Vec::with_capacity(batch_size);
    let mut wdl_targets: Vec<i64> = Vec::with_capacity(batch_size);

    for (batch_index, record) in records.into_iter().enumerate() {
        let (board, next_move, result) = record
            .to_board(false)
            .expect("training records must decode successfully");
        input.extend(encode_input(&board, &record));
        mark_legal_moves(&board, batch_index, &mut policy_illegal_mask);
        policy_targets.push(encode_move(next_move) as i64);
        wdl_targets.push(wdl_index(result));
    }

    V1Batch {
        input,
        policy_illegal_mask,
        policy_targets,
        wdl_targets,
    }
}

/// Index of a result in the value head's output, relative to the side to move.
fn wdl_index(result: GameResult) -> i64 {
    match result {
        GameResult::WhiteWin => 0,
        GameResult::Draw => 1,
        GameResult::BlackWin => 2,
    }
}

fn encode_input(board: &Board, record: &SingleMoveRecord) -> Vec<f32> {
    let mut input = vec![0.0; N_SQUARES * N_INPUT_FEATURES];
    for (square, piece) in board.pieces() {
        let color_offset = match piece.color {
            Color::White => 0,
            Color::Black => 6,
        };
        input[square.index() * N_INPUT_FEATURES + color_offset + piece.piece_type as usize] = 1.0;
    }
    if let Some(square) = board.en_passant_square() {
        input[square.index() * N_INPUT_FEATURES + 12] = 1.0;
    }

    let castling = board.castling_rights();
    let repetition = record.repetition_count as f32 / 2.0;
    let fifty_move_clock = board.fifty_move_clock() as f32 / 100.0;
    for square in 0..N_SQUARES {
        let offset = square * N_INPUT_FEATURES;
        input[offset + 13] = 1.0;
        input[offset + 14] = castling.kingside(Color::White) as u8 as f32;
        input[offset + 15] = castling.queenside(Color::White) as u8 as f32;
        input[offset + 16] = castling.kingside(Color::Black) as u8 as f32;
        input[offset + 17] = castling.queenside(Color::Black) as u8 as f32;
        input[offset + 18] = repetition;
        input[offset + 19] = fifty_move_clock;
    }
    input
}

fn mark_legal_moves(board: &Board, batch_index: usize, policy_illegal_masks: &mut [bool]) {
    for mv in board.legal_moves() {
        let policy_index = encode_move(mv.into());
        policy_illegal_masks[batch_index * N_POLICY_CLASSES + policy_index] = false;
    }
}
