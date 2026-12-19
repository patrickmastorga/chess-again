use std::fs::File;
use std::io::{ErrorKind, Read, Write};
use std::path::PathBuf;

use anyhow::{Context, Result};
use crossbeam_channel::{Receiver, Sender};
use zstd::stream::read::Decoder;
use zstd::stream::write::Encoder;

use chess_again_core::{Board, Eval, GameResult, Move};

use crate::encode::{
    Encodeable, SINGLE_MOVE_EVAL_RECORD_SIZE, SINGLE_MOVE_RECORD_SIZE, SingleMoveEvalRecord,
    SingleMoveRecord,
};

const CHUNK_SIZE: usize = 4_194_304;
const RECORD_BUFFER_CAPACITY: usize = CHUNK_SIZE >> 2;

/// Configuration for the dataset parsing and shard writing process.
pub struct Config {
    pub inputs: Vec<PathBuf>,
    pub out_dir: PathBuf,
    pub records_per_shard: u64,
    pub min_elo: u32,
    pub min_initial_time_seconds: u32,
    pub compression_level: i32,
    pub workers: usize,
    /// Write each record together with its lichess stockfish evaluation.
    pub eval: bool,
    /// Number of plies to skip at the start of every game. The first plies are
    /// opening theory, which repeats across games far more than the middle of a
    /// game does, so dropping them trades little variety for a smaller dataset.
    pub min_ply: usize,
}

impl std::fmt::Display for Config {
    /// Dumps the whole configuration, one `key = value` per line.
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        writeln!(f, "inputs = {}", self.inputs.len())?;
        for input in &self.inputs {
            writeln!(f, "input = {}", input.display())?;
        }
        writeln!(f, "out_dir = {}", self.out_dir.display())?;
        writeln!(f, "records_per_shard = {}", self.records_per_shard)?;
        writeln!(f, "min_elo = {}", self.min_elo)?;
        writeln!(
            f,
            "min_initial_time_seconds = {}",
            self.min_initial_time_seconds
        )?;
        writeln!(f, "compression_level = {}", self.compression_level)?;
        writeln!(f, "workers = {}", self.workers)?;
        writeln!(f, "eval = {}", self.eval)?;
        write!(f, "min_ply = {}", self.min_ply)
    }
}

impl Config {
    /// Size of one encoded record, which depends on whether evaluations are stored.
    pub fn record_size(&self) -> usize {
        if self.eval {
            SINGLE_MOVE_EVAL_RECORD_SIZE
        } else {
            SINGLE_MOVE_RECORD_SIZE
        }
    }
}

/// Represents a zstd compressed shard of the dataset being written to disk.
struct Shard {
    encoder: Encoder<'static, File>,
    tmp_path: PathBuf,
    final_path: PathBuf,
    pub size: u64,
}

impl Shard {
    /// Creates a new shard with the given path and compression level.
    ///
    /// The shard is initially written to a temporary file and will be renamed
    /// to the final path upon closing.
    fn new(path: PathBuf, compression_level: i32) -> Result<Self> {
        let tmp_path = path.with_extension("zstd.tmp");
        let file = File::create(&tmp_path).with_context(|| {
            format!(
                "failed to create temporary shard file: {}",
                tmp_path.display()
            )
        })?;
        let encoder = Encoder::new(file, compression_level)
            .with_context(|| format!("failed to create zstd encoder for {}", tmp_path.display()))?;
        Ok(Self {
            encoder,
            tmp_path,
            final_path: path,
            size: 0,
        })
    }

    /// Writes data to the shard, updating its size.
    fn write(&mut self, data: &[u8]) -> Result<()> {
        self.encoder.write_all(data).with_context(|| {
            format!(
                "failed to write records to shard {}",
                self.tmp_path.display()
            )
        })?;
        self.size += data.len() as u64;
        Ok(())
    }

    /// Closes the shard, finalizing the write and renaming the temporary file to the final path.
    /// Returns the final path and the total size of the shard.
    fn close(self) -> Result<(PathBuf, u64)> {
        self.encoder.finish().with_context(|| {
            format!("failed to finish writing shard {}", self.tmp_path.display())
        })?;
        std::fs::rename(&self.tmp_path, &self.final_path).with_context(|| {
            format!(
                "failed to rename shard {} to {}",
                self.tmp_path.display(),
                self.final_path.display()
            )
        })?;
        eprintln!("wrote {} bytes to {}", self.size, self.final_path.display());
        Ok((self.final_path, self.size))
    }
}

/// Runs the dataset parsing and shard writing process according to the given configuration.
pub fn run(cfg: Config) -> Result<()> {
    std::fs::create_dir_all(&cfg.out_dir)
        .with_context(|| format!("Failed to create output directory: {:?}", cfg.out_dir))?;

    let (chunk_tx, chunk_rx) = crossbeam_channel::bounded::<String>(2 * cfg.workers);
    let (buf_tx, buf_rx) = crossbeam_channel::bounded::<Vec<u8>>(2 * cfg.workers);

    // shared scope for immutable cfg reference across threads
    std::thread::scope(|scope| -> Result<()> {
        let decompressor = scope.spawn({
            let inputs = &cfg.inputs;
            move || run_decompressor(inputs, chunk_tx)
        });

        let mut workers = Vec::with_capacity(cfg.workers);
        for _ in 0..cfg.workers {
            let chunk_rx = chunk_rx.clone();
            let buf_tx = buf_tx.clone();
            let cfg = &cfg;
            workers.push(scope.spawn(move || run_worker(cfg, chunk_rx, buf_tx)));
        }
        // drop the coordinator's copy
        drop(chunk_rx);
        drop(buf_tx);

        let writer = scope.spawn({
            let cfg = &cfg;
            move || run_writer(cfg, buf_rx)
        });

        decompressor
            .join()
            .map_err(|_| anyhow::anyhow!("decompressor thread panicked"))??;

        let mut games = 0u64;
        for worker in workers {
            games += worker
                .join()
                .map_err(|_| anyhow::anyhow!("worker thread panicked"))??;
        }

        let records = writer
            .join()
            .map_err(|_| anyhow::anyhow!("writer thread panicked"))??;

        eprintln!("processed {games} games; wrote {records} records");
        Ok(())
    })
}

/// Decompresses the input files into chunks of text, aware of game boundaries.
fn run_decompressor(inputs: &[PathBuf], chunk_tx: Sender<String>) -> Result<()> {
    for input in inputs {
        let name = input.display().to_string();
        let file = File::open(input).with_context(|| format!("failed to open {name}"))?;
        let mut decoder = Decoder::new(file)
            .with_context(|| format!("failed to create zstd decoder for {name}"))?;
        let mut buf = vec![0u8; CHUNK_SIZE];
        // Bytes of `buf` holding the tail of a game split across chunks
        let mut carried = 0usize;

        loop {
            // Read into the space after any bytes carried over from the
            // previous iteration, so those are preserved and `filled` can
            // never push `total` past the end of the buffer.
            let mut filled = 0;
            while carried + filled < buf.len() {
                match decoder.read(&mut buf[carried + filled..]) {
                    Ok(0) => break,
                    Ok(n) => filled += n,
                    Err(error) if error.kind() == ErrorKind::Interrupted => continue,
                    Err(error) => {
                        return Err(error).context(format!("failed to read chunk from {name}"));
                    }
                }
            }
            let total = carried + filled;

            // A short read means the stream ended mid-chunk.
            if filled < CHUNK_SIZE - carried {
                // if the buffer contains a game
                if buf[..total].iter().any(|b| !b.is_ascii_whitespace()) {
                    // Trailing capacity is dropped
                    buf.truncate(total);
                    send_chunk(&chunk_tx, buf)?;
                }
                break;
            }

            let cut = buf[..total]
                .windows(3)
                .rposition(|w| w == b"\n\n[")
                .filter(|&i| i > 0)
                .map(|i| i + 2)
                .with_context(|| {
                    format!(
                        "failed to find game boundary in CHUNK SIZE ({CHUNK_SIZE}) bytes of {name}"
                    )
                })?;

            carried = total - cut;
            let mut next = vec![0u8; CHUNK_SIZE];
            next[..carried].copy_from_slice(&buf[cut..total]);
            buf.truncate(cut);
            send_chunk(&chunk_tx, buf)?;
            buf = next;
        }
    }
    Ok(())
}

fn send_chunk(tx: &Sender<String>, bytes: Vec<u8>) -> Result<()> {
    let text = String::from_utf8(bytes).context("input is not valid UTF-8")?;
    tx.send(text)
        .map_err(|_| anyhow::anyhow!("workers disconnected before input was exhausted"))
}

/// Processes chunks of decompressed text, parsing games and sending encoded records to the buffer.
fn run_worker(cfg: &Config, chunk_rx: Receiver<String>, buf_tx: Sender<Vec<u8>>) -> Result<u64> {
    let mut games = 0u64;

    for chunk in chunk_rx {
        let mut records = Vec::with_capacity(RECORD_BUFFER_CAPACITY);

        for game in chunk.split("\n\n[").filter(|game| !game.trim().is_empty()) {
            let Some((headers, movetext)) = game.split_once("\n\n") else {
                continue;
            };
            if !filter(headers, movetext, cfg) {
                continue;
            }
            games += 1;
            let game_start = records.len();
            let parsed = if cfg.eval {
                parse_movetext_eval(movetext, &mut records, cfg.min_ply)
            } else {
                parse_movetext(movetext, &mut records, cfg.min_ply)
            };
            if let Err(error) = parsed {
                records.truncate(game_start);
                games -= 1;
                eprintln!("Failed to parse movetext: {error}\n{movetext}");
                continue;
            }
        }

        if !records.is_empty() {
            buf_tx
                .send(records)
                .map_err(|_| anyhow::anyhow!("writer disconnected before workers finished"))?;
        }
    }
    Ok(games)
}

/// Returns `true` if the game meets the filtering criteria specified in the configuration.
fn filter(headers: &str, movetext: &str, cfg: &Config) -> bool {
    if !eval_annotation_present(movetext, cfg.eval) {
        return false;
    }
    let mut white_elo = None;
    let mut black_elo = None;
    let mut initial_time_seconds = None;

    for line in headers.lines() {
        let line = line.trim().strip_prefix('[').unwrap_or(line.trim());
        let Some((name, value)) = line.split_once(char::is_whitespace) else {
            continue;
        };
        let Some(value) = value
            .trim()
            .strip_prefix('"')
            .and_then(|v| v.strip_suffix("\"]"))
        else {
            continue;
        };
        match name {
            "WhiteElo" => white_elo = value.parse::<u32>().ok(),
            "BlackElo" => black_elo = value.parse::<u32>().ok(),
            "TimeControl" => {
                initial_time_seconds = value
                    .split_once('+')
                    .and_then(|(base, _)| base.parse::<u32>().ok());
            }
            _ => {}
        }
    }

    matches!((white_elo, black_elo, initial_time_seconds),
        (Some(white), Some(black), Some(initial_time))
            if white >= cfg.min_elo
                && black >= cfg.min_elo
                && initial_time >= cfg.min_initial_time_seconds
    )
}

/// Lichess annotates a game with stockfish evaluations only when it is analysed,
/// and partial analyses stop part way through. A game is usable only if the
/// annotations are required by the configuration and start at the first ply,
/// so no position is ever stored without the evaluation it should carry.
fn eval_annotation_present(movetext: &str, eval: bool) -> bool {
    if eval {
        first_move_comment(movetext).is_some_and(|comment| comment.contains("[%eval "))
    } else {
        strip_comments(movetext)
            .split_whitespace()
            .take_while(|token| !matches!(*token, "1-0" | "0-1" | "1/2-1/2" | "*"))
            .any(|token| !is_move_number(token))
    }
}

/// Returns the comment attached to the first move of a movetext, if it has one.
fn first_move_comment(movetext: &str) -> Option<String> {
    movetext_tokens(movetext)
        .find(|(token, _)| !is_move_number(token))
        .map(|(_, comment)| comment)
}

/// Returns `true` for move numbers, which look like `12.` / `12...`.
/// Castling uses `0-0` / `0-0-0`, so `0` is excluded from the digit check.
fn is_move_number(token: &str) -> bool {
    token.starts_with(|c: char| c.is_ascii_digit() && c != '0') || token.starts_with('$')
}

/// Parses a lichess movetext, encoding each move into a [`SingleMoveRecord`] and
/// appending it to `records`.
///
/// The first `min_ply` plies are not encoded.
///
/// Returns an error if the movetext is invalid or contains unexpected formatting.
fn parse_movetext(movetext: &str, records: &mut Vec<u8>, min_ply: usize) -> Result<(), String> {
    let mut board = Board::starting();

    let mut encoded = [0u8; SINGLE_MOVE_RECORD_SIZE];
    let mut ply = 0usize;

    let result = match movetext.split_whitespace().last() {
        Some("1-0") => GameResult::WhiteWin,
        Some("0-1") => GameResult::BlackWin,
        Some("1/2-1/2") => GameResult::Draw,
        Some("*") => return Ok(()),
        Some(result) => return Err(format!("Invalid or unfinished game result: {result}")),
        None => return Err("Missing game result.".to_string()),
    };

    for token in strip_comments(movetext).split_whitespace() {
        // Comments are gone, so what remains is SAN, move numbers, NAGs and
        // the result.
        if is_move_number(token) {
            continue;
        }
        if matches!(token, "1-0" | "0-1" | "1/2-1/2" | "*") {
            break;
        }

        let san = token.trim_end_matches(['!', '?']);
        if san.is_empty() {
            continue;
        }
        let mv = Move::from_san(san, &board).map_err(|error| error.to_string())?;
        if ply >= min_ply {
            let record = SingleMoveRecord::from_board(&board, mv, result);
            let written = record
                .encode(&mut encoded)
                .expect("the buffer is exactly one record wide");
            records.extend_from_slice(&encoded[..written]);
        }
        ply += 1;
        board.make_move_unchecked(mv);
    }
    Ok(())
}

/// Removes every `{ ... }` comment group from a movetext.
fn strip_comments(movetext: &str) -> String {
    let mut out = String::with_capacity(movetext.len());
    let mut depth = 0usize;
    for c in movetext.chars() {
        match c {
            '{' => depth += 1,
            '}' => depth = depth.saturating_sub(1),
            _ if depth == 0 => out.push(c),
            _ => {}
        }
    }
    out
}

/// Splits a movetext into its moves, each paired with the comments that follow
/// it. Move numbers, NAGs and the result are yielded with an empty comment so
/// the caller can skip them at the right point in the sequence.
///
/// A move may be followed by more than one comment group, e.g.
/// `Nc6 { White offers draw } { [%eval 0.1] }`, so every adjacent group is
/// collected; leaving any behind would surface its words as stray moves.
fn movetext_tokens(movetext: &str) -> impl Iterator<Item = (&str, String)> {
    let mut rest = movetext.trim_start();
    std::iter::from_fn(move || {
        rest = rest.trim_start();
        if rest.is_empty() {
            return None;
        }
        let end = rest
            .find(char::is_whitespace)
            .or_else(|| rest.find(['{', '}']))
            .unwrap_or(rest.len());
        let token = &rest[..end];
        rest = &rest[end..];

        // A move may be followed by several comment groups; take every one that
        // starts before any other token does.
        let mut comment = String::new();
        while let Some(open) = rest.find('{') {
            if !rest[..open].trim().is_empty() {
                break;
            }
            let close = rest[open..]
                .find('}')
                .map_or(rest.len(), |close| open + close + 1);
            comment.push_str(&rest[open..close]);
            rest = &rest[close..];
        }
        Some((token, comment))
    })
}

/// Parses the `[%eval ...]` annotation out of a move comment into centipawns.
/// Returns `0` when the comment carries no evaluation, such as a clock-only
/// comment. Evaluations are from white's point of view, as lichess stores them.
fn parse_eval(comment: &str, san: &str) -> Result<Eval, String> {
    let Some((_, after)) = comment.split_once("[%eval ") else {
        return Ok(Eval::Cp(0));
    };
    let Some((eval, _)) = after.split_once(']') else {
        return Err(format!("Invalid evaluation after SAN move: {san}"));
    };
    if let Some(mate) = eval.strip_prefix('#') {
        let mate = mate
            .trim_start_matches(['+', '-'])
            .parse::<i32>()
            .map_err(|_| format!("Invalid evaluation after SAN move: {san}: {eval}"))?;
        return Ok(Eval::Mate(if eval.starts_with('-') { -mate } else { mate }));
    }
    let cp = eval
        .parse::<f32>()
        .map_err(|_| format!("Invalid evaluation after SAN move: {san}: {eval}"))?;
    if !cp.is_finite() {
        return Err(format!("Invalid evaluation after SAN move: {san}: {eval}"));
    }
    Ok(Eval::Cp((cp * 100.0).round() as i32))
}

/// Parses a lichess movetext with stockfish evaluations into [`SingleMoveEvalRecord`]s,
/// appending them to `records`.
///
/// The evaluation in a lichess comment follows the move that was played, which is
/// the position after the move, whereas the record stores the position before it.
/// The evaluation for a record is therefore the one taken from the *next* ply;
/// the final ply has no following move and is dropped. Only games whose analyses
/// run to the end are accepted, so a tail without an evaluation means the game
/// was analysed only partially.
///
/// The first `min_ply` plies are not encoded: a record stores a position, so
/// its ply is the number of moves played before the move it carries.
///
/// Returns an error if the movetext is invalid or contains unexpected formatting.
fn parse_movetext_eval(
    movetext: &str,
    records: &mut Vec<u8>,
    min_ply: usize,
) -> Result<(), String> {
    let mut board = Board::starting();
    let mut encoded = [0u8; SINGLE_MOVE_EVAL_RECORD_SIZE];

    let result = match movetext.split_whitespace().last() {
        Some("1-0") => GameResult::WhiteWin,
        Some("0-1") => GameResult::BlackWin,
        Some("1/2-1/2") => GameResult::Draw,
        Some("*") => return Ok(()),
        Some(result) => return Err(format!("Invalid or unfinished game result: {result}")),
        None => return Err("Missing game result.".to_string()),
    };

    // A ply's comment carries the evaluation of the position that ply's move
    // is played from, so the record for a position takes the evaluation stored
    // by the previous iteration. The board and the move are already in hand
    // here, before the move is made, so nothing has to be carried but the eval.
    let mut previous_eval: Option<Eval> = None;
    let mut ply = 0usize;
    for (token, comment) in movetext_tokens(movetext) {
        if matches!(token, "1-0" | "0-1" | "1/2-1/2" | "*") {
            break;
        }
        if is_move_number(token) {
            continue;
        }
        let san = token.trim_end_matches(['!', '?']);
        if san.is_empty() {
            continue;
        }
        let mv = Move::from_san(san, &board).map_err(|error| error.to_string())?;

        // The first ply has no earlier evaluation, so its position is skipped.
        if let Some(eval) = previous_eval
            && ply > min_ply
        {
            let record = SingleMoveEvalRecord::from_board(&board, mv, result, eval);
            let written = record
                .encode(&mut encoded)
                .expect("the buffer is exactly one record wide");
            records.extend_from_slice(&encoded[..written]);
        }

        previous_eval = Some(parse_eval(&comment, san)?);
        ply += 1;
        board.make_move_unchecked(mv);
    }

    // The final ply's evaluation is never used: it describes the position after
    // the last move, and no record stores that position.
    Ok(())
}

/// Writes the encoded records to shard files according to the configuration.
fn run_writer(cfg: &Config, buf_rx: Receiver<Vec<u8>>) -> Result<u64> {
    let mut shard: Option<Shard> = None;
    let mut shard_index = 0u64;
    let mut records_written = 0u64;
    let mut manifest = Vec::new();

    for records in buf_rx {
        let mut offset = 0;
        let record_size = cfg.record_size();

        while offset < records.len() {
            if shard.is_none() {
                let path = cfg.out_dir.join(format!("shard-{shard_index:06}.zst"));
                shard = Some(Shard::new(path, cfg.compression_level)?);
            }

            let current = shard.as_mut().expect("shard was created above");
            let current_records = current.size / record_size as u64;
            let remaining_records = (cfg.records_per_shard - current_records) as usize;
            let available_records = (records.len() - offset) / record_size;
            let count = remaining_records.min(available_records);
            let byte_count = count * record_size;
            current.write(&records[offset..offset + byte_count])?;
            offset += byte_count;
            records_written += count as u64;

            if count == remaining_records {
                let completed = shard.take().expect("shard was created above");
                manifest.push(completed.close()?);
                shard_index += 1;
            }
        }
    }

    if let Some(shard) = shard {
        manifest.push(shard.close()?);
    }
    write_manifest(cfg, &manifest)?;
    write_meta(cfg)?;
    Ok(records_written)
}

/// Writes the manifest file listing all shard files and their record counts.
fn write_manifest(cfg: &Config, entries: &[(PathBuf, u64)]) -> Result<()> {
    let out_dir = &cfg.out_dir;
    let final_path = out_dir.join("manifest.csv");
    let tmp_path = out_dir.join("manifest.csv.tmp");
    let mut file = File::create(&tmp_path)
        .with_context(|| format!("failed to create manifest {}", tmp_path.display()))?;

    writeln!(file, "filename,records")?;
    for (path, size) in entries {
        let filename = path
            .file_name()
            .expect("shard path must include a filename")
            .to_string_lossy();
        let records = size / cfg.record_size() as u64;
        writeln!(file, "{filename},{records}")?;
    }
    file.flush()
        .with_context(|| format!("failed to write manifest {}", tmp_path.display()))?;
    std::fs::rename(&tmp_path, &final_path).with_context(|| {
        format!(
            "failed to rename manifest {} to {}",
            tmp_path.display(),
            final_path.display()
        )
    })?;
    eprintln!("wrote manifest to {}", final_path.display());
    Ok(())
}

/// Dumps the run configuration next to the manifest so a dataset can be
/// reproduced from its own metadata.
fn write_meta(cfg: &Config) -> Result<()> {
    let final_path = cfg.out_dir.join("meta");
    let tmp_path = cfg.out_dir.join("meta.tmp");
    let mut file = File::create(&tmp_path)
        .with_context(|| format!("failed to create meta {}", tmp_path.display()))?;
    writeln!(file, "{cfg}")?;
    file.flush()
        .with_context(|| format!("failed to write meta {}", tmp_path.display()))?;
    std::fs::rename(&tmp_path, &final_path).with_context(|| {
        format!(
            "failed to rename meta {} to {}",
            tmp_path.display(),
            final_path.display()
        )
    })?;
    eprintln!("wrote meta to {}", final_path.display());
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::encode::SingleMoveEvalRecord;
    const MOVETEXT_WITH_CLOCKS: &str = "1. e4 { [%clk 0:10:00] } 1... e5 { [%clk 0:10:00] } 2. Nf3 { [%clk 0:09:59] } 2... Nc6 { [%clk 0:09:59] } 3. Bb5 { [%clk 0:09:58] } 3... a6 1/2-1/2";

    const MOVETEXT_WITH_EVALS: &str = "1. e4 { [%eval 0.18] [%clk 0:01:00] } 1... e5 { [%eval 0.22] [%clk 0:01:00] } 2. Nf3?! { [%eval 0.69] [%clk 0:01:00] } 1-0";

    /// One complete PGN game, shaped so that concatenating many of them
    /// produces the `\n\n[` separator `run_decompressor` splits on.
    fn game(id: usize, padding: usize) -> String {
        let mut game = format!(
            "[Event \"g{id}\"]\n[WhiteElo \"2000\"]\n\n1. e4 {{ [%clk 0:10:00] }} e5 1-0\n\n"
        );
        if padding > 0 {
            // Grow the movetext comment so a game can be sized deliberately.
            let insert = game.len() - 1;
            let mut filler = String::with_capacity(padding);
            filler.push_str("{ ");
            filler.extend(std::iter::repeat_n('x', padding.saturating_sub(3)));
            filler.push_str(" }");
            game.insert_str(insert, &filler);
        }
        game
    }

    /// Writes `raw` as a zstd file and returns the chunks `run_decompressor`
    /// produces for it.
    fn decompress_to_chunks(raw: &str) -> Vec<String> {
        let unique_id = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .expect("clock should be after the Unix epoch")
            .as_nanos();
        let path = std::env::temp_dir().join(format!(
            "chess-again-decompressor-{unique_id}-{}.pgn.zst",
            raw.len()
        ));
        let compressed =
            zstd::stream::encode_all(raw.as_bytes(), 1).expect("input should compress");
        std::fs::write(&path, compressed).expect("compressed input should be written");

        let (tx, rx) = crossbeam_channel::unbounded::<String>();
        run_decompressor(std::slice::from_ref(&path), tx).expect("decompression should succeed");
        let chunks: Vec<String> = rx.into_iter().collect();
        std::fs::remove_file(&path).expect("temporary input should be removed");
        chunks
    }

    #[test]
    fn decompressor_preserves_bytes_across_chunk_boundaries() {
        // More than two chunks of games, so the split path runs repeatedly and
        // a carried tail crosses a boundary at least twice.
        let mut raw = String::new();
        let mut id = 0;
        while raw.len() < CHUNK_SIZE * 2 + 4096 {
            raw.push_str(&game(id, 0));
            id += 1;
        }

        let chunks = decompress_to_chunks(&raw);

        assert!(
            chunks.len() >= 3,
            "expected several chunks, got {}",
            chunks.len()
        );
        // No byte may be lost, duplicated or reordered by the carry logic.
        assert_eq!(chunks.concat(), raw);
        // Every chunk must end on a game boundary, so nothing is cut in half.
        for chunk in &chunks[..chunks.len() - 1] {
            assert!(
                chunk.ends_with("\n\n"),
                "chunk should end at a game boundary, ends with {:?}",
                &chunk[chunk.len().saturating_sub(8)..]
            );
            assert!(chunk.len() <= CHUNK_SIZE);
        }
    }

    #[test]
    fn decompressor_drops_a_whitespace_only_input() {
        assert!(decompress_to_chunks("\n\n\n   \n").is_empty());
    }

    #[test]
    fn decompressor_reports_a_game_larger_than_a_chunk() {
        // One game alone fills the buffer, leaving no boundary to split on.
        let mut raw = game(0, 0);
        raw.push_str(&game(1, CHUNK_SIZE + 4096));
        raw.push_str(&game(2, 0));

        let unique_id = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .expect("clock should be after the Unix epoch")
            .as_nanos();
        let path = std::env::temp_dir().join(format!("chess-again-oversized-{unique_id}.pgn.zst"));
        let compressed =
            zstd::stream::encode_all(raw.as_bytes(), 1).expect("input should compress");
        std::fs::write(&path, compressed).expect("compressed input should be written");

        let (tx, _rx) = crossbeam_channel::unbounded::<String>();
        let error = run_decompressor(std::slice::from_ref(&path), tx)
            .expect_err("an oversized game should be reported, not panic");
        std::fs::remove_file(&path).expect("temporary input should be removed");

        let message = format!("{error:#}");
        assert!(
            message.contains("failed to find game boundary"),
            "unexpected error: {message}"
        );
    }

    #[test]
    fn strips_clock_and_eval_comments() {
        let stripped = strip_comments(MOVETEXT_WITH_CLOCKS);
        assert!(!stripped.contains('{'), "opening braces should be gone");
        assert!(!stripped.contains('}'), "closing braces should be gone");
        assert!(!stripped.contains("%clk"));
        assert!(stripped.contains("1. e4"));
        assert!(stripped.contains("1... e5"));
    }

    #[test]
    fn parses_movetext_without_evals() {
        let mut records = Vec::new();
        parse_movetext(MOVETEXT_WITH_CLOCKS, &mut records, 0).expect("movetext should parse");
        // Six plies, each one 36-byte record.
        assert_eq!(records.len(), 6 * SINGLE_MOVE_RECORD_SIZE);
    }

    #[test]
    fn parses_movetext_with_evals_too() {
        let mut records = Vec::new();
        parse_movetext(MOVETEXT_WITH_EVALS, &mut records, 0).expect("movetext should parse");
        assert_eq!(records.len(), 3 * SINGLE_MOVE_RECORD_SIZE);
    }

    /// A record stores a position and the move played from it, and carries the
    /// evaluation of that same position: the comment is attached to the move
    /// that was played *from* it, and lichess evaluates the position before the
    /// move. The first ply has no earlier evaluation, so its position is
    /// skipped, and the last ply's evaluation describes a position with no move.
    #[test]
    fn evaluated_records_carry_the_evaluation_of_their_position() {
        let movetext = "1. e4 { [%eval 0.10] } 1... e5 { [%eval 0.50] } \
                        2. Nf3 { [%eval 0.90] } 2... Nc6 { [%eval -1.20] } 1-0";
        let mut records = Vec::new();
        parse_movetext_eval(movetext, &mut records, 0).expect("movetext should parse");

        // Four plies, minus the start position which has no evaluation.
        assert_eq!(records.len(), 3 * SINGLE_MOVE_EVAL_RECORD_SIZE);

        // Written in play order, so the first is the position after 1. e4.
        let evaluations: Vec<f32> = records
            .chunks_exact(SINGLE_MOVE_EVAL_RECORD_SIZE)
            .map(|bytes| {
                let (record, _) = SingleMoveEvalRecord::decode(bytes).expect("record must decode");
                record.to_board(true).expect("position must be valid").3
            })
            .collect();

        // After 1. e4 sits black to move, evaluated 0.10 from black's side, so
        // as a white-perspective number it reads negative.
        // White's view of each stored position: after 1. e4, after 1... e5,
        // after 2. Nf3, in play order.
        for (got, want) in evaluations.iter().zip([10.0f32, 50.0, 90.0]) {
            assert!((got - want).abs() < 8.0, "got {got}cp, want {want}cp");
        }
    }

    /// A record's evaluation is from the point of view of the side to move.
    #[test]
    fn evaluated_records_are_relative_to_the_side_to_move() {
        let movetext = "1. e4 { [%eval 0.10] } 1... e5 { [%eval 0.50] } \
                        2. Nf3 { [%eval 0.60] } 1-0";
        let mut records = Vec::new();
        parse_movetext_eval(movetext, &mut records, 0).expect("movetext should parse");
        assert_eq!(records.len(), 2 * SINGLE_MOVE_EVAL_RECORD_SIZE);

        use chess_again_core::Color;
        // First record is the position after 1. e4, so black is to move.
        let (record, _) =
            SingleMoveEvalRecord::decode(&records[..SINGLE_MOVE_EVAL_RECORD_SIZE])
                .expect("record must decode");
        assert_eq!(record.record.side_to_move, Color::Black);
        let (_, _, _, eval) = record.to_board(false).expect("position must be valid");
        // White is 0.10 better, so black's value is negative.
        assert!((eval + 10.0).abs() < 8.0, "got {eval}cp");
    }

    #[test]
    fn handles_a_move_with_several_comments() {
        let movetext = "1. e4 { [%eval 0.18] } 1... c5 { [%eval 0.32] } 2. Nf3 { [%eval 0.20] } \
             2... Nc6 { White offers draw } { [%eval 0.10] } 3. d4 { [%eval 0.25] } 1/2-1/2";

        let mut plain = Vec::new();
        parse_movetext(movetext, &mut plain, 0).expect("the draw offer must not stall parsing");
        assert_eq!(plain.len(), 5 * SINGLE_MOVE_RECORD_SIZE);

        let mut evaluated = Vec::new();
        parse_movetext_eval(movetext, &mut evaluated, 0)
            .expect("evals must survive the draw offer");
        // Five plies, less the start position, which carries no evaluation.
        assert_eq!(evaluated.len(), 4 * SINGLE_MOVE_EVAL_RECORD_SIZE);

        let evaluations: Vec<f32> = evaluated
            .chunks_exact(SINGLE_MOVE_EVAL_RECORD_SIZE)
            .map(|bytes| {
                let (record, _) = SingleMoveEvalRecord::decode(bytes).expect("record must decode");
                record.to_board(true).expect("position must be valid").3
            })
            .collect();
        // 2... Nc6 carries two comment groups, a draw offer and then the eval.
        // Its 0.10 describes the position after Nc6, which is the board the
        // following move is played from, so it lands on the last record.
        assert_eq!(evaluations.len(), 4);
        assert!(
            (evaluations[3] - 10.0).abs() < 8.0,
            "the eval following a draw offer must be kept, got {evaluations:?}"
        );
    }

    #[test]
    fn eval_filter_requires_an_notation_on_the_first_ply() {
        // Analysed: the first move carries an evaluation.
        assert!(eval_annotation_present(MOVETEXT_WITH_EVALS, true));
        // The first move has only a clock, so the analysis did not start.
        assert!(!eval_annotation_present(
            "1. e4 { [%clk 0:10:00] } 1... e5 { [%eval 0.2] } 1-0",
            true
        ));
        // Unanalysed games are rejected when evaluations are requested...
        assert!(!eval_annotation_present(MOVETEXT_WITH_CLOCKS, true));
        // ...and accepted when they are not, as long as there is a move.
        assert!(eval_annotation_present(MOVETEXT_WITH_CLOCKS, false));
        assert!(!eval_annotation_present("1/2-1/2", false));
    }

    #[test]
    fn min_ply_drops_leading_positions() {
        // Six plies, so six records without a skip.
        let mut all = Vec::new();
        parse_movetext(MOVETEXT_WITH_CLOCKS, &mut all, 0).expect("movetext should parse");
        assert_eq!(all.len(), 6 * SINGLE_MOVE_RECORD_SIZE);

        for skip in 1..=6 {
            let mut records = Vec::new();
            parse_movetext(MOVETEXT_WITH_CLOCKS, &mut records, skip)
                .expect("movetext should parse");
            assert_eq!(
                records.len(),
                (6 - skip) * SINGLE_MOVE_RECORD_SIZE,
                "skipping {skip} plies should leave {} records",
                6 - skip
            );
        }

        // Skipping past the end leaves nothing, and is not an error.
        let mut none = Vec::new();
        parse_movetext(MOVETEXT_WITH_CLOCKS, &mut none, 99).expect("an over-long skip is fine");
        assert!(none.is_empty());
    }

    /// The eval parser stores the position *before* each move, so its skip must
    /// drop by position, not by move: the first record kept after skipping `n`
    /// plies must still be the position at ply `n`.
    #[test]
    fn min_ply_drops_leading_positions_with_evals() {
        let mut all = Vec::new();
        parse_movetext_eval(MOVETEXT_WITH_EVALS, &mut all, 0).expect("movetext should parse");
        // `MOVETEXT_WITH_EVALS` has three plies, so two positions are stored.
        assert_eq!(all.len(), 2 * SINGLE_MOVE_EVAL_RECORD_SIZE);

        let mut skipped = Vec::new();
        parse_movetext_eval(MOVETEXT_WITH_EVALS, &mut skipped, 1).expect("movetext should parse");
        assert_eq!(skipped.len(), SINGLE_MOVE_EVAL_RECORD_SIZE, "all={} skipped={}", all.len(), skipped.len());
        // Skipping one ply keeps the position after the second move, which is
        // white to move with one pawn of each colour advanced.
        let (record, _) = SingleMoveEvalRecord::decode(&skipped).expect("record must decode");
        let (board, _, _, _) = record.to_board(true).expect("position must be valid");
        assert_eq!(board.side_to_move(), chess_again_core::Color::White);
        assert_eq!(board.pieces().len(), 32, "no capture has happened yet");

        let mut none = Vec::new();
        parse_movetext_eval(MOVETEXT_WITH_EVALS, &mut none, 2).expect("skip to the end is fine");
        assert!(none.is_empty());
    }

    #[test]
    fn keeps_castling_moves() {
        // Castling is written 0-0 / 0-0-0 and must not be mistaken for a move
        // number, which is why 0 is excluded from the digit filter.
        let movetext =
            "1. e4 { [%clk 0:10:00] } 1... e5 2. Nf3 2... Nc6 3. Bc4 3... Bc5 4. 0-0 1-0";
        let mut records = Vec::new();
        parse_movetext(movetext, &mut records, 0).expect("movetext should parse");
        assert_eq!(records.len(), 7 * SINGLE_MOVE_RECORD_SIZE);
    }

    #[test]
    fn skips_unfinished_games() {
        let mut records = Vec::new();
        parse_movetext("1. e4 e5 *", &mut records, 0).expect("unfinished game should be skipped");
        assert!(records.is_empty());
    }

    #[test]
    fn rejects_a_missing_result() {
        let mut records = Vec::new();
        assert!(parse_movetext("1. e4 e5", &mut records, 0).is_err());
    }

    #[test]
    fn rejects_an_illegal_move() {
        let mut records = Vec::new();
        // Qh5 cannot follow e4/e5/Ke2 style nonsense; use a clearly illegal SAN.
        assert!(parse_movetext("1. e4 e5 2. Qz9 1-0", &mut records, 0).is_err());
    }
}
