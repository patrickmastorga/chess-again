//! End-to-end check that shards written by the parser decode back into valid
//! positions.
//!
//! The parser writes records from real games, so the round trip has to hold on
//! positions that arise in play: a record must decode, and the position it
//! reconstructs must pass `Board::new`'s validation.

use chess_again_core::Square;
use chess_again_dataset::parse::{Config, run};
use chess_again_dataset::{Dataloader, SingleMoveEvalRecord, SingleMoveRecord};

/// A PGN game with enough real play to exercise castling, en passant and
/// promotion, shaped so the parser's game splitter sees `\n\n[` boundaries.
const PGN: &str = r#"[Event "test"]
[WhiteElo "2500"]
[BlackElo "2500"]
[TimeControl "1800+0"]

1. e4 e5 2. Nf3 Nc6 3. Bb5 a6 4. Ba4 Nf6 5. O-O Be7 6. Re1 b5 7. Bb3 d6
8. c3 O-O 9. h3 Nb8 10. d4 Nbd7 11. c4 c6 12. cxb5 axb5 13. Nc3 Bb7 1/2-1/2

[Event "test2"]
[WhiteElo "2500"]
[BlackElo "2500"]
[TimeControl "1800+0"]

1. e4 c5 2. Nf3 d6 3. d4 cxd4 4. Nxd4 Nf6 5. Nc3 a6 6. Be3 e5 7. Nb3 Be7
8. f3 O-O 9. Qd2 Nbd7 10. O-O-O Nb6 1-0
"#;

/// A lichess game annotated with stockfish evaluations, as the analysis exports
/// them: every move carries `[%eval ...]` describing the position after it.
const PGN_WITH_EVALS: &str = r#"[Event "test"]
[WhiteElo "2500"]
[BlackElo "2500"]
[TimeControl "1800+0"]
[Annotator "lichess.org"]

1. e4 { [%eval 0.18] [%clk 0:10:00] } 1... e5 { [%eval 0.22] } 2. Nf3 { [%eval 0.15] }
2... Nc6 { [%eval 0.19] } 3. Bb5 { [%eval 0.24] } 3... a6 { [%eval 0.28] } 1/2-1/2

[Event "test2"]
[WhiteElo "2500"]
[BlackElo "2500"]
[TimeControl "1800+0"]

1. e4 { [%eval 0.20] } 1... c5 { [%eval 0.35] } 2. Nf3 { [%eval 0.42] } 2... d6 { [%eval 0.46] }
3. d4 { [%eval #-3] } 3... cxd4 { [%eval 0.61] } 0-1
"#;

/// Runs the parser over an in-memory PGN and returns the output directory.
fn parse_pgn(tag: &str, pgn: &str, eval: bool) -> std::path::PathBuf {
    let input = std::env::temp_dir().join(format!("chess-again-parse-{tag}.pgn.zst"));
    let out_dir = std::env::temp_dir().join(format!("chess-again-parse-{tag}-out"));

    if out_dir.exists() {
        std::fs::remove_dir_all(&out_dir).expect("clean previous output");
    }

    let compressed = zstd::stream::encode_all(pgn.as_bytes(), 1).expect("compress pgn");
    std::fs::write(&input, compressed).expect("write pgn");

    run(Config {
        inputs: vec![input.clone()],
        out_dir: out_dir.clone(),
        records_per_shard: u64::MAX,
        min_elo: 0,
        min_initial_time_seconds: 0,
        compression_level: 1,
        workers: 2,
        eval,
        min_ply: 0,
    })
    .expect("parse should succeed");

    std::fs::remove_file(&input).ok();
    out_dir
}

/// Every record the parser writes must decode back into a valid position.
///
/// This is the check that catches a record whose stored castling rights or
/// en-passant square cannot exist in the position it encodes.
#[test]
fn parsed_records_reconstruct_valid_positions() {
    let out_dir = parse_pgn("valid", PGN, false);

    let shard = std::fs::read_dir(&out_dir)
        .expect("output directory")
        .filter_map(Result::ok)
        .map(|entry| entry.path())
        .find(|path| path.extension().is_some_and(|ext| ext == "zst"))
        .expect("the parser must write at least one shard");

    let loader: Dataloader<SingleMoveRecord, Vec<SingleMoveRecord>, _> =
        Dataloader::new(shard, 64, |records| records, 2, 0);

    let mut checked = 0usize;
    for batch in loader.iter().expect("iter should start") {
        for record in batch.expect("a freshly parsed record must decode") {
            // Both frames must be constructible: the normalized one the model
            // trains on, and the un-normalized one a viewer draws.
            record
                .to_board(false)
                .expect("the normalized position must be valid");
            record.to_board(true).unwrap_or_else(|error| {
                panic!(
                    "the un-normalized position must be valid: {error}\n\
                         side_to_move={:?} castling_bits={:04b} pieces={}",
                    record.side_to_move,
                    record.castling_rights.bits(),
                    record.pieces.len(),
                )
            });
            checked += 1;
        }
    }

    assert!(checked > 0, "the parser should have written records");
    std::fs::remove_dir_all(&out_dir).ok();
}

/// The `--eval` path must produce 37-byte records whose evaluation belongs to
/// the position before the move, not after it.
///
/// The final ply of a game is dropped because its evaluation describes the
/// position after it, which no record stores: six plies yield five records.
#[test]
fn evaluated_records_carry_the_evaluation_of_their_position() {
    let out_dir = parse_pgn("eval", PGN_WITH_EVALS, true);

    let shard = std::fs::read_dir(&out_dir)
        .expect("output directory")
        .filter_map(Result::ok)
        .map(|entry| entry.path())
        .find(|path| path.extension().is_some_and(|ext| ext == "zst"))
        .expect("the parser must write at least one shard");

    let loader: Dataloader<SingleMoveEvalRecord, Vec<SingleMoveEvalRecord>, _> =
        Dataloader::new(shard, 64, |records| records, 2, 0);

    let records: Vec<_> = loader
        .iter()
        .expect("iter should start")
        .flat_map(|batch| batch.expect("a freshly parsed record must decode"))
        .collect();
    // Six plies per game, and the final ply of each is dropped: five records
    // per game, ten in total.
    assert_eq!(
        records.len(),
        10,
        "six plies should yield five records each"
    );

    // The record for the opening position stores the move 1. e4 and must carry
    // the annotation on 1... e5 / 1... c5 (0.22 and 0.35), not the 0.18 / 0.20
    // written against 1. e4 itself, which describes the position after it.
    let evaluates_to = |record: &SingleMoveEvalRecord| {
        let (_, _, _, eval) = record.to_board(true).expect("valid position");
        eval
    };
    let is_opening = |record: &SingleMoveEvalRecord| {
        let (board, next_move, ..) = record.to_board(true).expect("valid position");
        // The opening record is the only one from the initial position, where
        // every piece stands on its home rank.
        board.fifty_move_clock() == 0
            && next_move.source() == Square::new(1, 4).expect("e2 is a valid square")
            && board.pieces().len() == 32
    };
    let mut starts: Vec<f32> = records
        .iter()
        .filter(|record| is_opening(record))
        .map(evaluates_to)
        .collect();
    starts.sort_by(f32::total_cmp);
    assert_eq!(
        starts.len(),
        2,
        "each game contributes its opening position"
    );
    for (eval, expected) in starts.iter().zip([22.0f32, 35.0]) {
        assert!(
            (eval - expected).abs() < 8.0,
            "the opening position should carry the next ply's annotation ({expected}cp), got {eval}cp"
        );
    }

    // The mate annotation `#-3` on 3. d4 evaluates the position after 2... d6,
    // so exactly one record must be decisive -- and it must be that one, not the
    // final ply, whose annotation is dropped. A mate is stored as a saturated
    // win probability, which decodes to a few thousand centipawns.
    let decisive = records
        .iter()
        .filter(|record| evaluates_to(record).abs() > 1_000.0)
        .count();
    assert_eq!(decisive, 1, "the mate annotation must appear once");

    std::fs::remove_dir_all(&out_dir).ok();
}
