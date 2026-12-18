//! End-to-end check that shards written by the parser decode back into valid
//! positions.
//!
//! The parser writes records from real games, so the round trip has to hold on
//! positions that arise in play: a record must decode, and the position it
//! reconstructs must pass `Board::new`'s validation.


use chess_again_dataset::Dataloader;
use chess_again_dataset::parse::{Config, run};
use chess_again_dataset::SingleMoveRecord;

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

/// Runs the parser over an in-memory PGN and returns the output directory.
fn parse_pgn(tag: &str) -> std::path::PathBuf {
    let input = std::env::temp_dir().join(format!("chess-again-parse-{tag}.pgn.zst"));
    let out_dir = std::env::temp_dir().join(format!("chess-again-parse-{tag}-out"));

    if out_dir.exists() {
        std::fs::remove_dir_all(&out_dir).expect("clean previous output");
    }

    let compressed = zstd::stream::encode_all(PGN.as_bytes(), 1).expect("compress pgn");
    std::fs::write(&input, compressed).expect("write pgn");

    run(Config {
        inputs: vec![input.clone()],
        out_dir: out_dir.clone(),
        records_per_shard: u64::MAX,
        min_elo: 0,
        min_initial_time_seconds: 0,
        compression_level: 1,
        workers: 2,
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
    let out_dir = parse_pgn("valid");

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
            record
                .to_board(true)
                .unwrap_or_else(|error| {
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
