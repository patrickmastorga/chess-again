//! End-to-end checks for the shard dataloader: records written by the encoder
//! must stream back out through the real worker threads, exactly once each.

use std::collections::HashSet;

use chess_again_core::Board;
use chess_again_dataset::Dataloader;
use chess_again_dataset::{
    Encodeable, SINGLE_MOVE_RECORD_SIZE, SingleMoveRecord, encode_move,
};

/// Builds a shard of exactly `n` records by playing legal moves, and returns
/// the raw bytes together with the move codes the loader should hand back.
///
/// Records are stored normalized to White to move, so a move made by Black is
/// stored mirrored. The expected codes must be mirrored to match.
fn build_shard(n: usize) -> (Vec<u8>, Vec<usize>) {
    let mut raw = Vec::with_capacity(n * SINGLE_MOVE_RECORD_SIZE);
    let mut codes = Vec::with_capacity(n);
    let mut board = Board::starting();

    while codes.len() < n {
        let Some(mv) = board.legal_moves().first().copied() else {
            break;
        };
        let record = SingleMoveRecord::from_board(&board, mv, chess_again_core::GameResult::Draw);
        let mut buf = [0u8; SINGLE_MOVE_RECORD_SIZE];
        let written = record
            .encode(&mut buf)
            .expect("the buffer is one record wide");
        raw.extend_from_slice(&buf[..written]);
        // `next_move` is the normalized (mirrored where needed) form.
        codes.push(encode_move(record.next_move));
        board.make_move_unchecked(mv);
    }
    (raw, codes)
}

/// Writes a zstd-compressed shard to a temp path and returns it.
fn write_shard(tag: &str, raw: &[u8]) -> std::path::PathBuf {
    let path = std::env::temp_dir().join(format!(
        "chess-again-dl-{tag}-{}.zst",
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .expect("clock after epoch")
            .as_nanos()
    ));
    let compressed = zstd::stream::encode_all(raw, 1).expect("compress");
    std::fs::write(&path, compressed).expect("write shard");
    path
}

/// Guards that every record is delivered exactly once for many combinations of
/// record count, batch size and worker count. Batch sizes are chosen to divide
/// the record count evenly and to leave a ragged tail, since both paths differ.
#[test]
fn delivers_every_record_exactly_once() {
    for n in [1, 2, 5, 9, 10, 11, 17, 64, 100] {
        for batch_size in [1, 2, 3, 4, 8, 16, 64, 512] {
            for workers in [1, 3, 8] {
                let (raw, expected_codes) = build_shard(n);
                let expected = expected_codes.len();
                let path = write_shard(&format!("{n}-{batch_size}-{workers}"), &raw);

                let loader: Dataloader<SingleMoveRecord, Vec<SingleMoveRecord>, _> =
                    Dataloader::new(
                        path.clone(),
                        batch_size,
                        |records: Vec<SingleMoveRecord>| records,
                        workers,
                        1234,
                    );

                let mut seen: Vec<usize> = Vec::new();
                for batch in loader.iter().expect("iter should start") {
                    let batch = batch.expect("a valid shard must not produce decode errors");
                    assert!(
                        !batch.is_empty(),
                        "the loader must not emit an empty batch (n={n} batch={batch_size})"
                    );
                    for record in batch {
                        seen.push(encode_move(record.next_move));
                    }
                }

                assert_eq!(
                    seen.len(),
                    expected,
                    "n={n} batch={batch_size} workers={workers}: wrong record count"
                );

                // Every record position must appear exactly once.
                let unique: HashSet<usize> = seen.iter().copied().collect();
                let expected_set: HashSet<usize> = expected_codes.iter().copied().collect();
                assert_eq!(
                    unique, expected_set,
                    "n={n} batch={batch_size} workers={workers}: records differ"
                );

                std::fs::remove_file(&path).expect("cleanup shard");
            }
        }
    }
}

/// A record whose packed result field is invalid must surface an error rather
/// than panicking inside a worker thread.
#[test]
fn surfaces_a_corrupt_record_as_an_error() {
    let (mut raw, _) = build_shard(8);
    // Byte 33 holds the result in its low two bits; 3 is not a valid result.
    raw[33] |= 0b11;
    let path = write_shard("corrupt", &raw);

    let loader: Dataloader<SingleMoveRecord, Vec<SingleMoveRecord>, _> = Dataloader::new(
        path.clone(),
        2,
        |records: Vec<SingleMoveRecord>| records,
        2,
        5,
    );

    let results: Vec<_> = loader.iter().expect("iter should start").collect();
    assert!(
        results.iter().any(|result| result.is_err()),
        "a corrupt shard must surface at least one error"
    );

    std::fs::remove_file(&path).expect("cleanup shard");
}

/// A missing shard must fail during `iter`, not in a worker thread.
#[test]
fn reports_a_missing_shard() {
    let loader: Dataloader<SingleMoveRecord, Vec<SingleMoveRecord>, _> = Dataloader::new(
        std::path::PathBuf::from("/definitely/not/a/real/shard.zst"),
        4,
        |records: Vec<SingleMoveRecord>| records,
        2,
        0,
    );

    assert!(loader.iter().is_err(), "a missing shard must be reported");
}

/// Dropping an iterator whose queue is full must not deadlock.
///
/// Workers block in `send` once the bounded queue fills, so a `Drop` that
/// joins before disconnecting the channel waits forever.
#[test]
fn dropping_a_saturated_iterator_does_not_hang() {
    // Enough records to overflow QUEUE_CAPACITY (32) several times over, so
    // every worker is parked in `send` when the iterator goes away.
    let (raw, _) = build_shard(20_000);
    let path = write_shard("drop", &raw);

    let loader: Dataloader<SingleMoveRecord, Vec<SingleMoveRecord>, _> =
        Dataloader::new(path.clone(), 1, |records: Vec<SingleMoveRecord>| records, 8, 3);

    // Take a couple of batches, then drop while the queue is still full.
    let mut iter = loader.iter().expect("iter should start");
    assert!(iter.next().is_some());
    assert!(iter.next().is_some());
    drop(iter);

    std::fs::remove_file(&path).expect("cleanup shard");
}
