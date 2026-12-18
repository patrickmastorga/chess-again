use std::path::PathBuf;

use anyhow::{Context, Result};
use clap::Parser;
use eframe::egui::{self, Color32};

use chess_again_core::{Board, GameResult, Move};
use chess_again_dataset::Dataloader;
use chess_again_dataset::SingleMoveRecord;
use chess_again_gui::GuiBoard;

const SOURCE_HIGHLIGHT_COLOR: Color32 = Color32::from_rgba_premultiplied(16, 75, 35, 150);
const DEST_HIGHLIGHT_COLOR: Color32 = Color32::from_rgba_premultiplied(35, 140, 60, 150);

#[derive(Parser)]
struct Args {
    /// One shard written by `parse-lichess`.
    #[arg(default_value = "data/validate/shard-000064.zst")]
    shard: PathBuf,
}

fn batch_fn(records: Vec<SingleMoveRecord>) -> Vec<(Board, Move, GameResult)> {
    records
        .into_iter()
        .map(|record| {
            record
                .to_board(true)
                .expect("training records must decode successfully")
        })
        .collect()
}

fn main() -> Result<()> {
    let args = Args::parse();

    let loader = Dataloader::new(args.shard.clone(), 1, batch_fn, 1, 0);

    // `iter` blocks while the shard is decompressed, then decodes in the
    // background. Flatten the batches into one stream of examples.
    let mut examples = loader
        .iter()?
        .flat_map(|batch| batch.unwrap_or_default())
        .peekable();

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
