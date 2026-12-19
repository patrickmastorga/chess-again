use std::path::PathBuf;

use anyhow::{Context, Result};
use clap::Parser;
use eframe::egui::{self, Color32};

use chess_again_core::{Board, GameResult, Move};
use chess_again_dataset::Dataloader;
use chess_again_dataset::{SingleMoveEvalRecord, SingleMoveRecord};
use chess_again_gui::GuiBoard;

const SOURCE_HIGHLIGHT_COLOR: Color32 = Color32::from_rgba_premultiplied(16, 75, 35, 150);
const DEST_HIGHLIGHT_COLOR: Color32 = Color32::from_rgba_premultiplied(35, 140, 60, 150);

#[derive(Parser)]
struct Args {
    /// One shard written by `parse-lichess`.
    #[arg(default_value = "data/validate/shard-000064.zst")]
    shard: PathBuf,
    /// Whether the shard contains evaluations.
    #[arg(long)]
    eval: bool,
}

/// One position to draw, with its evaluation when the shard stores one.
type Example = (Board, Move, GameResult, Option<f32>);

fn batch_fn(records: Vec<SingleMoveRecord>) -> Vec<Example> {
    records
        .into_iter()
        .map(|record| {
            let (board, next_move, result) = record
                .to_board(true)
                .expect("training records must decode successfully");
            (board, next_move, result, None)
        })
        .collect()
}

fn batch_fn_eval(records: Vec<SingleMoveEvalRecord>) -> Vec<Example> {
    records
        .into_iter()
        .map(|record| {
            let (board, next_move, result, eval) = record
                .to_board(true)
                .expect("training records must decode successfully");
            (board, next_move, result, Some(eval))
        })
        .collect()
}

/// Streams the shard as the record type its `--eval` flag says it holds.
///
/// The records are decoded lazily: a full shard is millions of positions, so
/// materialising them all would cost gigabytes.
fn examples(shard: PathBuf, eval: bool) -> Result<Box<dyn Iterator<Item = Example>>> {
    if eval {
        Ok(Box::new(
            Dataloader::new(shard, 1, batch_fn_eval, 1, 0)
                .iter()?
                .flat_map(|batch| batch.unwrap_or_default()),
        ))
    } else {
        Ok(Box::new(
            Dataloader::new(shard, 1, batch_fn, 1, 0)
                .iter()?
                .flat_map(|batch| batch.unwrap_or_default()),
        ))
    }
}

fn main() -> Result<()> {
    let args = Args::parse();

    // `iter` blocks while the shard is decompressed, then decodes in the
    // background.
    let mut examples = examples(args.shard.clone(), args.eval)?.peekable();

    let mut current = examples
        .next()
        .with_context(|| format!("shard {} has no records", args.shard.display()))?;

    let mut board = GuiBoard::new();
    let native_options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default().with_inner_size([760.0, 800.0]),
        ..Default::default()
    };

    eframe::run_ui_native("Dataset visualizer", native_options, move |ui, _frame| {
        egui::CentralPanel::default().show(ui, |ui| {
            ui.label(format!("FEN: {}", current.0.to_fen()));
            ui.horizontal(|ui| {
                ui.label(format!(
                    "Result: {}",
                    match current.2 {
                        GameResult::WhiteWin => "White win",
                        GameResult::BlackWin => "Black win",
                        GameResult::Draw => "Draw",
                    }
                ));
                ui.separator();
                ui.label(format!("Move: {}", current.1));
                if let Some(eval) = current.3 {
                    ui.separator();
                    // Pawns for readability, matching lichess's own annotation.
                    ui.label(format!("Eval: {:+0.2}", eval / 100.0));
                }
            });

            board.set_pieces(&current.0.pieces());
            board.clear_highlights();
            board.set_highlight(current.1.source(), SOURCE_HIGHLIGHT_COLOR);
            board.set_highlight(current.1.dest(), DEST_HIGHLIGHT_COLOR);
            if board.show(ui).clicked() {
                if let Some(next) = examples.next() {
                    current = next;
                    ui.ctx().request_repaint();
                }
            }
        });
    })
    .map_err(|error| anyhow::anyhow!("eframe: {error}"))
}
