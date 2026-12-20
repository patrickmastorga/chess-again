use crate::components::{N_POLICY_CLASSES, N_WDL_CLASSES};
use chess_again_core::{Board, CastlingRights, Color, GameResult, Piece, Square};
use chess_again_dataset::{N_MOVE_CODES, SingleMoveEvalRecord, SingleMoveRecord, encode_move};

const N_SQUARES: usize = 64;
const N_INPUT_FEATURES: usize = 20;

/// Slope multiplier applied on top of Stockfish's fit. The higher the value,
/// the softer the resulting WDL distribution becomes.
const WDL_SOFTENING: f32 = 1.5;

// The dataset stores each move as a move code, while the model predicts a
// flattened policy vector. Here the two happen to coincide one-to-one, so a
// move code is used directly as a policy index. This assert is what ties the
// two vocabularies together; it is the only place that knows they coincide.
const _: () = assert!(N_MOVE_CODES == N_POLICY_CLASSES);

#[derive(Debug, Clone)]
pub struct V1Batch {
    // number of samples, B in every shape below
    pub batch_size: usize,
    // input of size [B, 64, 20]
    pub input: Vec<f32>,
    // policy illegal mask of size [B, 4352]: 1 where the index is an illegal move,
    // so masked logits are excluded from the policy loss.
    pub policy_illegal_mask: Vec<bool>,
    // policy targets of size [B, 4352], a distribution over the policy vector.
    pub policy_targets: Vec<f32>,
    // WDL targets of size [B, 3], a distribution over win/draw/loss for the side to move.
    pub wdl_targets: Vec<f32>,
}

pub fn batch(records: Vec<SingleMoveRecord>) -> V1Batch {
    let batch_size = records.len();
    let mut input = Vec::with_capacity(batch_size * N_SQUARES * N_INPUT_FEATURES);
    let mut policy_illegal_mask = vec![true; batch_size * N_POLICY_CLASSES];
    let mut policy_targets = vec![0.0f32; batch_size * N_POLICY_CLASSES];
    let mut wdl_targets = vec![0.0f32; batch_size * N_WDL_CLASSES];

    for (batch_index, record) in records.into_iter().enumerate() {
        let (board, next_move, result) = record
            .to_board(false)
            .expect("training records must decode successfully");
        input.extend(encode_input(
            &record.pieces,
            record.side_to_move,
            record.castling_rights,
            record.en_passant_square,
            record.repetition_count as usize,
            record.fifty_move_clock,
        ));
        mark_legal_moves(&board, batch_index, &mut policy_illegal_mask);
        policy_targets[batch_index * N_POLICY_CLASSES + encode_move(next_move)] = 1.0;
        wdl_targets[batch_index * N_WDL_CLASSES..(batch_index + 1) * N_WDL_CLASSES]
            .copy_from_slice(&result_to_wdl(result));
    }

    V1Batch {
        batch_size,
        input,
        policy_illegal_mask,
        policy_targets,
        wdl_targets,
    }
}

/// Builds a batch from records that carry a stockfish evaluation.
///
/// The difference from [`batch`] is the WDL target: instead of the game's
/// result it is the outcome distribution [`cp_to_wdl`] derives from the
/// evaluation, which describes how good the position is rather than how the
/// game happened to finish.
///
/// The evaluation is stored from the point of view of the side to move and the
/// board is normalized so that side is white, so the value needs no sign flip
/// here.
pub fn batch_eval(records: Vec<SingleMoveEvalRecord>) -> V1Batch {
    let batch_size = records.len();
    let mut input = Vec::with_capacity(batch_size * N_SQUARES * N_INPUT_FEATURES);
    let mut policy_illegal_mask = vec![true; batch_size * N_POLICY_CLASSES];
    let mut policy_targets = vec![0.0f32; batch_size * N_POLICY_CLASSES];
    let mut wdl_targets = vec![0.0f32; batch_size * N_WDL_CLASSES];

    for (batch_index, record) in records.into_iter().enumerate() {
        let (board, next_move, _result, cp) = record
            .to_board(false)
            .expect("training records must decode successfully");
        input.extend(encode_input(
            &record.record.pieces,
            record.record.side_to_move,
            record.record.castling_rights,
            record.record.en_passant_square,
            record.record.repetition_count as usize,
            record.record.fifty_move_clock,
        ));
        mark_legal_moves(&board, batch_index, &mut policy_illegal_mask);
        policy_targets[batch_index * N_POLICY_CLASSES + encode_move(next_move)] = 1.0;
        let target = cp_to_wdl(cp, board.material());
        wdl_targets[batch_index * N_WDL_CLASSES..(batch_index + 1) * N_WDL_CLASSES]
            .copy_from_slice(&target);
    }

    V1Batch {
        batch_size,
        input,
        policy_illegal_mask,
        policy_targets,
        wdl_targets,
    }
}

/// Encodes boards into the flattened `[B, 64, 20]` input expected by `V1Model`.
///
/// Each board is oriented with its side to move at the bottom.
pub fn encode_boards(boards: &[Board]) -> Vec<f32> {
    let batch_size = boards.len();
    let mut input = Vec::with_capacity(batch_size * N_SQUARES * N_INPUT_FEATURES);
    for board in boards {
        let encoded = if board.side_to_move() == Color::Black {
            let pieces = board
                .pieces()
                .into_iter()
                .map(|(square, piece)| (square.mirrored(), piece.mirrored()))
                .collect::<Vec<_>>();
            encode_input(
                &pieces,
                Color::Black,
                board.castling_rights().mirrored(),
                board.en_passant_square().map(|square| square.mirrored()),
                board.repetition_count().min(3),
                board.fifty_move_clock(),
            )
        } else {
            encode_input(
                board.pieces().as_slice(),
                Color::White,
                board.castling_rights(),
                board.en_passant_square(),
                board.repetition_count().min(3),
                board.fifty_move_clock(),
            )
        };
        input.extend(encoded);
    }
    input
}

/// Encodes the input features for a single board.
fn encode_input(
    pieces: &[(Square, Piece)],
    _side_to_move: Color,
    castling: CastlingRights,
    en_passant_square: Option<Square>,
    repetition_count: usize,
    fifty_move_clock: u8,
) -> Vec<f32> {
    let mut input = vec![0.0; N_SQUARES * N_INPUT_FEATURES];
    for (square, piece) in pieces {
        let color_offset = match piece.color {
            Color::White => 0,
            Color::Black => 6,
        };
        input[square.index() * N_INPUT_FEATURES + color_offset + piece.piece_type as usize] = 1.0;
    }
    if let Some(square) = en_passant_square {
        input[square.index() * N_INPUT_FEATURES + 12] = 1.0;
    }
    let repetition = repetition_count as f32 / 2.0;
    let fifty_move_clock = fifty_move_clock as f32 / 100.0;
    for square in 0..N_SQUARES {
        let offset = square * N_INPUT_FEATURES;
        //input[offset + 13] = side_to_move as u8 as f32;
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

/// Marks the legal moves false in a given board in the policy illegal masks array.
fn mark_legal_moves(board: &Board, batch_index: usize, policy_illegal_masks: &mut [bool]) {
    for mv in board.legal_moves() {
        let policy_index = encode_move(mv.into());
        policy_illegal_masks[batch_index * N_POLICY_CLASSES + policy_index] = false;
    }
}

// Stockfish's win-draw-loss model, which turns a centipawn evaluation into a
// distribution over the three outcomes.
pub fn cp_to_wdl(cp: f32, material: u32) -> [f32; N_WDL_CLASSES] {
    let m = material.clamp(17, 78) as f32 / 58.0;
    let a = ((-142.720_53 * m + 372.351_76) * m - 340.710_74) * m + 415.234_9;
    let b = ((5.938_328 * m + 15.612_671) * m - 30.578_17) * m + 69.638_67;
    let b = b * WDL_SOFTENING;

    let x = cp * a / 100.0;
    let win = 1.0 / (1.0 + ((a - x) / b).exp());
    let loss = 1.0 / (1.0 + ((a + x) / b).exp());
    let draw = (1.0 - win - loss).max(0.0);
    [win, draw, loss]
}

/// The target used while no evaluation is available: one-hot on the result.
pub fn result_to_wdl(result: GameResult) -> [f32; N_WDL_CLASSES] {
    match result {
        GameResult::WhiteWin => [1.0, 0.0, 0.0],
        GameResult::Draw => [0.0, 1.0, 0.0],
        GameResult::BlackWin => [0.0, 0.0, 1.0],
    }
}
