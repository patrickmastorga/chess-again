use chrono::Local;

use crate::board::{Board, Color, Move, PieceType, Square};
use crate::fen::{FenError, STARTING_FEN};
use crate::movegen::IllegalMove;

/// Represents the result of a chess game.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GameResult {
    WhiteWin,
    BlackWin,
    Draw,
}

impl GameResult {
    /// Returns the mirrored result (e.g., WhiteWin becomes BlackWin and vice versa).
    pub fn mirrored(self) -> Self {
        match self {
            GameResult::WhiteWin => GameResult::BlackWin,
            GameResult::BlackWin => GameResult::WhiteWin,
            GameResult::Draw => GameResult::Draw,
        }
    }
}

/// Represents the PGN tags of a chess game, including the Seven Tag Roster and any additional tags.
#[derive(Debug, Clone)]
struct PgnTags {
    event: String,
    site: String,
    date: String,
    round: String,
    white: String,
    black: String,
    additional: Vec<(String, String)>,
}

/// Represents a chess game, convertable to PGN.
#[derive(Debug, Clone)]
pub struct Game {
    board: Board,
    legal_moves: Vec<Move>,
    result: Option<GameResult>,
    san_moves: Vec<String>,
    pgn_tags: PgnTags,
}

impl Game {
    /// Creates a new Game in the starting position.
    pub fn new() -> Self {
        Self::starting_at_fen(STARTING_FEN).expect("Starting FEN is valid")
    }

    /// Creates a new Game starting from the given FEN string.
    pub fn starting_at_fen(fen: &str) -> Result<Self, FenError> {
        let mut game = Self {
            board: Board::from_fen(fen)?,
            legal_moves: Vec::new(),
            result: None,
            san_moves: Vec::new(),
            pgn_tags: PgnTags {
                event: "?".to_string(),
                site: "?".to_string(),
                date: Local::now().format("%Y.%m.%d").to_string(),
                round: "?".to_string(),
                white: "?".to_string(),
                black: "?".to_string(),
                additional: Vec::new(),
            },
        };
        if fen != STARTING_FEN {
            game.pgn_tags
                .additional
                .push(("SetUp".to_string(), "1".to_string()));
            game.pgn_tags
                .additional
                .push(("FEN".to_string(), fen.to_string()));
        }
        game.update_legal_moves();
        Ok(game)
    }

    /// Returns the result of the game, if it has ended.
    pub fn result(&self) -> Option<GameResult> {
        self.result
    }

    /// Returns the current list of legal moves in the game.
    pub fn legal_moves(&self) -> &Vec<Move> {
        &self.legal_moves
    }

    /// Returns the current board state of the game.
    pub fn board(&self) -> &Board {
        &self.board
    }

    pub fn make_move(&mut self, mv: Move) -> Result<Option<PieceType>, IllegalMove> {
        if !self.legal_moves.contains(&mv) {
            return Err(IllegalMove);
        }
        self.san_moves
            .push(mv.to_san(&self.board).expect("move is legal."));
        let captured_piece = self.board.make_move_unchecked(mv);
        self.update_legal_moves();
        if self.board.in_check() {
            let last = self
                .san_moves
                .last_mut()
                .expect("There must be a last move.");
            if self.legal_moves.is_empty() {
                *last = format!("{}#", last);
            } else {
                *last = format!("{}+", last);
            }
        }
        Ok(captured_piece)
    }

    /// Forfeits the game for the specified color. If the game already has a result, returns an error.
    pub fn forfeit(&mut self, color: Color) -> Result<(), IllegalMove> {
        if self.result.is_some() {
            return Err(IllegalMove);
        }
        self.result = Some(match color {
            Color::White => GameResult::BlackWin,
            Color::Black => GameResult::WhiteWin,
        });
        self.legal_moves.clear();
        Ok(())
    }

    /// Declares the game as a draw. If the game already has a result, returns an error.
    pub fn draw(&mut self) -> Result<(), IllegalMove> {
        if self.result.is_some() {
            return Err(IllegalMove);
        }
        self.result = Some(GameResult::Draw);
        self.legal_moves.clear();
        Ok(())
    }

    /// Sets the PGN tag for the event name.
    pub fn set_event(&mut self, event: impl Into<String>) {
        self.pgn_tags.event = event.into();
    }

    /// Sets the PGN tag for the site name.
    pub fn set_site(&mut self, site: impl Into<String>) {
        self.pgn_tags.site = site.into();
    }

    /// Sets the PGN tag for the date of the game.
    pub fn set_date(&mut self, date: impl Into<String>) {
        self.pgn_tags.date = date.into();
    }

    /// Sets the PGN tag for the round of the game.
    pub fn set_round(&mut self, round: impl Into<String>) {
        self.pgn_tags.round = round.into();
    }

    /// Sets the PGN tag for the name of the player with the white pieces.
    pub fn set_white(&mut self, white: impl Into<String>) {
        self.pgn_tags.white = white.into();
    }

    /// Sets the PGN tag for the name of the player with the black pieces.
    pub fn set_black(&mut self, black: impl Into<String>) {
        self.pgn_tags.black = black.into();
    }

    /// Sets a PGN tag, replacing any existing tag with the same name.
    /// Setting the `"Result"` tag has no effect, as the result is determined by the game state.
    pub fn set_tag(&mut self, name: impl Into<String>, value: impl Into<String>) {
        let name = name.into();
        let value = value.into();

        match name.as_str() {
            "Event" => self.pgn_tags.event = value,
            "Site" => self.pgn_tags.site = value,
            "Date" => self.pgn_tags.date = value,
            "Round" => self.pgn_tags.round = value,
            "White" => self.pgn_tags.white = value,
            "Black" => self.pgn_tags.black = value,
            "Result" => {}
            _ => {
                if let Some((_, existing_value)) = self
                    .pgn_tags
                    .additional
                    .iter_mut()
                    .find(|(tag, _)| tag == &name)
                {
                    *existing_value = value;
                } else {
                    self.pgn_tags.additional.push((name, value));
                }
            }
        }
    }

    /// Converts the game to a PGN string representation.
    pub fn to_pgn(&self) -> String {
        let result_text = match self.result {
            Some(GameResult::WhiteWin) => "1-0",
            Some(GameResult::BlackWin) => "0-1",
            Some(GameResult::Draw) => "1/2-1/2",
            None => "*",
        };

        let mut pgn = String::new();
        for (name, value) in [
            ("Event", self.pgn_tags.event.as_str()),
            ("Site", self.pgn_tags.site.as_str()),
            ("Date", self.pgn_tags.date.as_str()),
            ("Round", self.pgn_tags.round.as_str()),
            ("White", self.pgn_tags.white.as_str()),
            ("Black", self.pgn_tags.black.as_str()),
            ("Result", result_text),
        ] {
            pgn.push_str(&format!("[{name} \"{}\"]\n", escape_pgn_value(value)));
        }
        for (name, value) in &self.pgn_tags.additional {
            pgn.push_str(&format!("[{name} \"{}\"]\n", escape_pgn_value(value)));
        }
        pgn.push('\n');

        let mut move_number = 1;
        let white_to_move = match self.board.side_to_move() {
            Color::White => self.san_moves.len() % 2 == 0,
            Color::Black => self.san_moves.len() % 2 == 1,
        };
        if !white_to_move && !self.san_moves.is_empty() {
            pgn.push_str(&format!("{move_number}... "));
        }
        for (index, san) in self.san_moves.iter().enumerate() {
            let white_move = white_to_move == (index % 2 == 0);
            if white_move {
                pgn.push_str(&format!("{move_number}. {san} "));
            } else {
                pgn.push_str(&format!("{san} "));
                move_number += 1;
            }
        }
        pgn.push_str(result_text);
        pgn
    }

    fn update_legal_moves(&mut self) {
        if self.board.is_threefold_repetition() || self.board.is_insufficient_material() {
            self.legal_moves.clear();
            self.result = Some(GameResult::Draw);
            return;
        }
        self.legal_moves = self.board.legal_moves();
        if self.legal_moves.is_empty() {
            if self.board.in_check() {
                self.result = Some(match self.board.side_to_move() {
                    Color::White => GameResult::BlackWin,
                    Color::Black => GameResult::WhiteWin,
                });
            } else {
                self.result = Some(GameResult::Draw);
            }
        } else {
            self.result = None;
        }
    }
}

/// Why a SAN string did not resolve to a move.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SanError {
    /// The SAN string is not valid in form.
    Invalid,
    /// The SAN names a move that is not legal in this position.
    Illegal,
    /// The SAN is legal in form but matches more than one move.
    Ambiguous,
}

impl std::fmt::Display for SanError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Invalid => write!(f, "SAN string is not valid in form"),
            Self::Illegal => write!(f, "SAN names a move that is not legal in this position"),
            Self::Ambiguous => write!(f, "SAN is legal in form but matches more than one move"),
        }
    }
}

impl std::error::Error for SanError {}

impl Move {
    /// Parses a SAN string and returns the corresponding Move if it is valid and legal on the given board.
    /// Returns an error if the SAN is invalid or illegal.
    pub fn from_san(san: &str, board: &Board) -> Result<Self, SanError> {
        let mut san = san.trim();
        if san.is_empty() {
            return Err(SanError::Invalid);
        }
        san = san.trim_end_matches(['+', '#']);

        // Castling moves are consructed directly and checked for legality
        if let Some(kingside) = match san {
            "O-O" | "0-0" => Some(true),
            "O-O-O" | "0-0-0" => Some(false),
            _ => None,
        } {
            let king_index = board.king_index(board.side_to_move());
            let destination = if kingside {
                king_index + 2
            } else {
                king_index - 2
            };
            let mv = Move::new(
                Square::from_index_unchecked(king_index),
                Square::from_index_unchecked(destination),
                None,
            );
            return match board.legal_moves().contains(&mv) {
                true => Ok(mv),
                false => Err(SanError::Illegal),
            };
        }

        // parse an optional promotion suffix, e.g. "e8=Q".
        let mut promotion = None;
        if let Some((body, promo)) = san.split_once('=') {
            let mut chars = promo.chars();
            match (chars.next(), chars.next()) {
                (Some(c), None) => {
                    promotion = Some(match c {
                        'Q' => PieceType::Queen,
                        'R' => PieceType::Rook,
                        'B' => PieceType::Bishop,
                        'N' => PieceType::Knight,
                        _ => return Err(SanError::Invalid),
                    })
                }
                _ => return Err(SanError::Invalid),
            }
            san = body;
        }

        // the last two characters must be the destination square.
        if san.len() < 2 {
            return Err(SanError::Invalid);
        }
        let (head, destination) = san.split_at(san.len() - 2);
        let to = Square::from_algebraic(destination).map_err(|_| SanError::Invalid)?;

        // the remaining head consists of an optional piece letter,
        // optional disambiguation (file and/or rank of the origin square),
        // and an optional 'x' capture marker.
        let bytes = head.as_bytes();
        let mut index = 0;

        let piece_type = match bytes.first() {
            Some(b'K') => {
                index += 1;
                PieceType::King
            }
            Some(b'Q') => {
                index += 1;
                PieceType::Queen
            }
            Some(b'R') => {
                index += 1;
                PieceType::Rook
            }
            Some(b'B') => {
                index += 1;
                PieceType::Bishop
            }
            Some(b'N') => {
                index += 1;
                PieceType::Knight
            }
            _ => PieceType::Pawn,
        };

        let mut from_file = None;
        let mut from_rank = None;
        for &b in &bytes[index..] {
            match b {
                b'x' => {} // capture marker; it carries no information we need
                b'a'..=b'h' if from_file.is_none() => from_file = Some(b - b'a'),
                b'1'..=b'8' if from_rank.is_none() => from_rank = Some(b - b'1'),
                _ => return Err(SanError::Invalid),
            }
        }

        // Disambiguation
        let candidates: Vec<Move> = movers_to(board, piece_type, to)
            .into_iter()
            .filter(|mv| mv.promotion() == promotion)
            .filter(|mv| from_file.is_none_or(|f| mv.source().file() == f))
            .filter(|mv| from_rank.is_none_or(|r| mv.source().rank() == r))
            .collect();

        match candidates.as_slice() {
            [mv] => Ok(*mv),
            [] => Err(SanError::Illegal),
            _ => Err(SanError::Ambiguous),
        }
    }

    /// Converts a Move to its proper SAN string representation.
    /// Returns an error if the move is illegal on the given board.
    pub fn to_san(&self, board: &Board) -> Result<String, IllegalMove> {
        if !board.legal_moves().contains(self) {
            return Err(IllegalMove);
        }

        let piece_type = board
            .piece_at(self.source())
            .expect("There must be a piece here.")
            .piece_type;
        let capture = board
            .piece_at(self.dest())
            .is_some_and(|piece| piece.color != board.side_to_move());

        // Castling moves
        if piece_type == PieceType::King && self.source().index().abs_diff(self.dest().index()) == 2
        {
            return Ok(match self.dest().index() > self.source().index() {
                true => "O-O",
                false => "O-O-O",
            }
            .to_string());
        }

        let mut notation = String::new();

        if piece_type != PieceType::Pawn {
            notation.push(piece_letter(piece_type));

            // Disambiguation
            let alternatives: Vec<Move> = movers_to(board, piece_type, self.dest())
                .into_iter()
                .filter(|mv| mv.source() != self.source())
                .collect();
            if !alternatives.is_empty() {
                let same_file = alternatives
                    .iter()
                    .any(|mv| mv.source().file() == self.source().file());
                let same_rank = alternatives
                    .iter()
                    .any(|mv| mv.source().rank() == self.source().rank());
                if !same_file {
                    notation.push((b'a' + self.source().file()) as char);
                } else if !same_rank {
                    notation.push((b'1' + self.source().rank()) as char);
                } else {
                    notation.push_str(&self.source().algebraic());
                }
            }
        } else if capture {
            notation.push((b'a' + self.source().file()) as char);
        }

        if capture {
            notation.push('x');
        }
        notation.push_str(&self.dest().algebraic());
        if let Some(promoted_to) = self.promotion() {
            notation.push('=');
            notation.push(piece_letter(promoted_to));
        }
        Ok(notation)
    }
}

/// Every legal move of `piece_type` that arrives on `dest`.
fn movers_to(board: &Board, piece_type: PieceType, dest: Square) -> Vec<Move> {
    board
        .legal_moves()
        .into_iter()
        .filter(|mv| mv.dest() == dest)
        .filter(|mv| {
            board
                .piece_at(mv.source())
                .is_some_and(|piece| piece.piece_type == piece_type)
        })
        .collect()
}

const fn piece_letter(piece_type: PieceType) -> char {
    match piece_type {
        PieceType::King => 'K',
        PieceType::Queen => 'Q',
        PieceType::Rook => 'R',
        PieceType::Bishop => 'B',
        PieceType::Knight => 'N',
        PieceType::Pawn => 'P',
    }
}

fn escape_pgn_value(value: &str) -> String {
    // PGN tag values are quoted strings. Escape the two characters that can
    // otherwise change the meaning of the value or terminate the string.
    value.replace('\\', "\\\\").replace('"', "\\\"")
}
