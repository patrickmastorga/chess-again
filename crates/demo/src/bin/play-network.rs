use std::path::PathBuf;

use anyhow::Context as _;
use chess_again_core::{Color, Game, GameResult};
use chess_again_gui::InteractiveGuiBoard;
use chess_again_mcts::Predictor;
use chess_again_network::model::V1_5M_CONFIG;
use chess_again_network::{default_device, load_model};
use clap::Parser;
use eframe::egui;
use egui::Color32;

#[derive(Parser)]
struct Args {
    #[arg(long, default_value = "models/v1_5m_pretrained.pth")]
    model: PathBuf,
}

fn main() -> anyhow::Result<()> {
    let args = Args::parse();
    let device = default_device();
    println!("Using device: {:?}", device);
    let model = load_model(&args.model, &V1_5M_CONFIG, &device)
        .with_context(|| format!("loading {}", args.model.display()))?;
    let native_options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default().with_inner_size([720.0, 750.0]),
        ..Default::default()
    };

    let mut board = InteractiveGuiBoard::new();
    let mut status = String::new();

    let result = eframe::run_ui_native("engine demo", native_options, move |ui, _frame| {
        egui::CentralPanel::default().show(ui, |ui| {
            let mut restart = false;
            ui.horizontal(|ui| {
                restart |= ui.button("New game").clicked();
                if ui.button("Flip board").clicked() {
                    board.flip();
                    restart = true;
                }
                if restart {
                    board.game = Game::new();
                    status = if board.flipped() {
                        "New game — you play White.".to_owned()
                    } else {
                        "New game — you play Black.".to_owned()
                    };
                }

                if let Some(result) = board.game.result() {
                    ui.colored_label(
                        match (result, engine_color(&board)) {
                            (GameResult::WhiteWin, Color::White) => Color32::RED,
                            (GameResult::WhiteWin, Color::Black) => Color32::GREEN,
                            (GameResult::BlackWin, Color::White) => Color32::GREEN,
                            (GameResult::BlackWin, Color::Black) => Color32::RED,
                            (GameResult::Draw, _) => Color32::YELLOW,
                        },
                        match result {
                            GameResult::WhiteWin => "White wins",
                            GameResult::BlackWin => "Black wins",
                            GameResult::Draw => "Draw",
                        },
                    );
                } else {
                    ui.label(format!(
                        "{} to move",
                        match board.game.board().side_to_move() {
                            Color::White => "White",
                            Color::Black => "Black",
                        }
                    ));
                }
                ui.separator();
                ui.weak(&status);
            });

            if is_engine_turn(&board) {
                let (_, moves) = model.predict(board.game.board());
                if let Some((mv, _)) = moves.iter().max_by(|a, b| a.1.total_cmp(&b.1)) {
                    let mv = *mv;
                    if let Err(error) = board.game.make_move(mv) {
                        status = error.to_string();
                    }
                }
                ui.ctx().request_repaint();
            }

            board.enabled = !is_engine_turn(&board);
            let interaction = board.show(ui);
            if interaction.moved.is_some()
                && board.game.result().is_none()
                && !board.game.legal_moves().is_empty()
            {
                board.enabled = false;
                ui.ctx().request_repaint();
            }
        });
    });
    result.map_err(|error| anyhow::anyhow!("eframe: {error}"))
}

/// The side the engine plays: the one at the top of the board.
fn engine_color(board: &InteractiveGuiBoard) -> Color {
    if board.flipped() {
        Color::White
    } else {
        Color::Black
    }
}

fn is_engine_turn(board: &InteractiveGuiBoard) -> bool {
    board.game.result().is_none() && board.game.board().side_to_move() == engine_color(board)
}
