use crate::components::{N_POLICY_CLASSES, N_WDL_CLASSES};
use chess_again_core::{Board, Color, GameResult};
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
        input.extend(encode_input(&board, &record));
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
        input.extend(encode_input(&board, &record.record));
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

#[cfg(test)]
mod tests {
    use super::*;

    /// The 78 of a full board sits exactly at the top of the fitted range.
    #[test]
    fn curve_at_the_starting_position() {
        let [win, draw, loss] = cp_to_wdl(0.0, 78);
        assert!((win - loss).abs() < 1e-6, "0cp must be symmetric");
        // 78 is the extreme of the fitted range, where Stockfish's own slope is
        // widest, so the curve is at its softest here.
        assert!(draw > 0.85, "0cp should be a near-certain draw, got {draw}");
        assert!(win + draw + loss > 0.999);
    }

    /// Material must actually move the curve, which is the whole reason the
    /// parameters are polynomials rather than constants.
    /// Material changes how the mass is split away from the centre. The win
    /// rate at exactly 100cp stays 0.5 in every case, because `a` cancels in the
    /// conversion from centipawns, so the effect shows up in the draw and loss
    /// probabilities instead.
    #[test]
    fn material_shifts_the_curve() {
        // The effect is largest near equality: with less material on the board
        // a level position is more drawn and less likely to swing either way.
        let full = cp_to_wdl(0.0, 78);
        let bare = cp_to_wdl(0.0, 17);
        assert!(
            full[1] < bare[1] - 0.05,
            "a full board should be less drawn than a bare one: full {full:?} vs bare {bare:?}"
        );
    }

    /// Outside the fitted range the polynomials would extrapolate wildly, so
    /// the material is clamped.
    #[test]
    fn material_is_clamped_to_the_fitted_range() {
        assert_eq!(cp_to_wdl(50.0, 0), cp_to_wdl(50.0, 17));
        assert_eq!(cp_to_wdl(50.0, 200), cp_to_wdl(50.0, 78));
    }

    #[test]
    fn cp_to_wdl_is_a_distribution() {
        for material in [17, 39, 58, 78] {
            for cp in [-3000.0, -500.0, -100.0, 0.0, 100.0, 500.0, 3000.0] {
                let [win, draw, loss] = cp_to_wdl(cp, material);
                assert!(
                    (win + draw + loss - 1.0).abs() < 1e-5,
                    "cp {cp} material {material} sums to {}",
                    win + draw + loss
                );
                assert!(
                    win >= 0.0 && draw >= 0.0 && loss >= 0.0,
                    "cp {cp} material {material} went negative: {:?}",
                    [win, draw, loss]
                );
            }
        }
    }

    /// Softening the slope must not move the calibration anchor.
    #[test]
    fn one_pawn_is_an_even_chance() {
        let [win, _, loss] = cp_to_wdl(100.0, 58);
        assert!(
            (win - 0.5).abs() < 1e-3,
            "100cp should win half the time, got {win}"
        );
        assert!(loss < 0.01, "100cp should almost never lose, got {loss}");
    }

    /// `batch_eval` must produce one target row per record, and every row must
    /// be a distribution rather than the one-hot the result path writes.
    #[test]
    fn batch_eval_writes_soft_targets() {
        use chess_again_core::{Eval, Move};

        let board = Board::starting();
        let mv = Move::from_san("e4", &board).expect("e4 is legal");
        let records: Vec<_> = [150, -150]
            .into_iter()
            .map(|cp| SingleMoveEvalRecord::from_board(&board, mv, GameResult::Draw, Eval::Cp(cp)))
            .collect();

        let v = batch_eval(records);
        assert_eq!(v.batch_size, 2);
        assert_eq!(v.wdl_targets.len(), 2 * N_WDL_CLASSES);

        let rows: Vec<[f32; N_WDL_CLASSES]> = v
            .wdl_targets
            .chunks_exact(N_WDL_CLASSES)
            .map(|row| [row[0], row[1], row[2]])
            .collect();
        for row in &rows {
            assert!((row.iter().sum::<f32>() - 1.0).abs() < 1e-4, "{row:?}");
            // Soft, not one-hot: a middling evaluation must leave draw mass.
            assert!(row[1] > 0.05, "expected a soft target, got {row:?}");
        }
        // The evaluation is from the side to move, so +150 then -150 must
        // produce opposite targets.
        assert!(rows[0][0] > rows[0][2], "{:?}", rows[0]);
        assert!(rows[1][2] > rows[1][0], "{:?}", rows[1]);
    }

    #[test]
    fn cp_to_wdl_is_monotonic() {
        for material in [17, 58, 78] {
            let mut previous = 0.0;
            for cp in (-1000..=1000).step_by(50) {
                let win = cp_to_wdl(cp as f32, material)[0];
                assert!(
                    win >= previous,
                    "win rate fell at {cp}cp, material {material}"
                );
                previous = win;
            }
        }
    }
}
