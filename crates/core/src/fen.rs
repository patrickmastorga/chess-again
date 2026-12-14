use std::fmt::Display;

use crate::board::{Board, BoardError, CastlingRights, Color, Piece, PieceType, Square};

/// The starting position in Forsyth-Edwards Notation (FEN).
pub const STARTING_FEN: &'static str = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";

/// Why a FEN string could not be turned into a position.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FenError {
    /// The string does not have exactly six space-separated fields.
    FieldCount,
    /// The piece placement is not eight ranks of exactly eight files each.
    PiecePlacement,
    /// The active color is not `w` or `b`.
    SideToMove,
    /// The castling rights contain an unknown or duplicated letter.
    CastlingRights,
    /// The en passant field is neither `-` nor an algebraic square.
    EnPassant,
    /// The fifty-move clock is not a number.
    FiftyMoveClock,
    /// The fullmove number is not a number greater than zero.
    FullmoveNumber,
    /// Every field was well-formed, but the position they describe is illegal.
    Illegal(BoardError),
}

impl std::fmt::Display for FenError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::FieldCount => write!(f, "FEN string must have 6 space-separated fields"),
            Self::PiecePlacement => {
                write!(f, "FEN piece placement must be 8 ranks of exactly 8 files")
            }
            Self::SideToMove => write!(f, "FEN active color must be 'w' or 'b'"),
            Self::CastlingRights => write!(
                f,
                "FEN castling rights contain an invalid or duplicate letter"
            ),
            Self::EnPassant => write!(f, "FEN en passant field must be '-' or an algebraic square"),
            Self::FiftyMoveClock => write!(f, "FEN fifty-move clock must be a number"),
            Self::FullmoveNumber => {
                write!(f, "FEN fullmove number must be a number greater than zero")
            }
            Self::Illegal(error) => write!(f, "FEN position is illegal: {error}"),
        }
    }
}

impl std::error::Error for FenError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Illegal(error) => Some(error),
            _ => None,
        }
    }
}

impl From<BoardError> for FenError {
    fn from(error: BoardError) -> Self {
        Self::Illegal(error)
    }
}

/// Represents a chess position in Forsyth-Edwards Notation (FEN).
///
/// This is a thin holder for the six fields of a FEN string. It performs no
/// validation of its own: each accessor parses and validates the field it
/// reads, returning a [`FenError`] if the text was malformed.
struct Fen {
    piece_placement: String,
    side_to_move: String,
    castling_rights: String,
    en_passant: String,
    fifty_move_clock: String,
    fullmove_number: String,
}

impl Fen {
    /// Splits a FEN string into its six fields. The fields are not validated here
    pub fn from_str(fen_string: &str) -> Result<Self, FenError> {
        let parts: Vec<&str> = fen_string.split_whitespace().collect();
        if parts.len() != 6 {
            return Err(FenError::FieldCount);
        }

        Ok(Fen {
            piece_placement: parts[0].to_string(),
            side_to_move: parts[1].to_string(),
            castling_rights: parts[2].to_string(),
            en_passant: parts[3].to_string(),
            fifty_move_clock: parts[4].to_string(),
            fullmove_number: parts[5].to_string(),
        })
    }

    /// Parses the piece placement part of the FEN into a vector of (Square, Piece) tuples.
    pub fn piece_placement(&self) -> Result<Vec<(Square, Piece)>, FenError> {
        let ranks: Vec<&str> = self.piece_placement.split('/').collect();
        if ranks.len() != 8 {
            return Err(FenError::PiecePlacement);
        }

        let mut pieces = Vec::new();
        for (rank_index, rank) in ranks.iter().enumerate() {
            let mut file_count = 0;
            for character in rank.chars() {
                match character {
                    '1'..='8' => file_count += character.to_digit(10).expect("matched 1..=8"),
                    'p' | 'n' | 'b' | 'r' | 'q' | 'k' | 'P' | 'N' | 'B' | 'R' | 'Q' | 'K' => {
                        let color = if character.is_uppercase() {
                            Color::White
                        } else {
                            Color::Black
                        };
                        let piece_type = match character.to_ascii_lowercase() {
                            'p' => PieceType::Pawn,
                            'n' => PieceType::Knight,
                            'b' => PieceType::Bishop,
                            'r' => PieceType::Rook,
                            'q' => PieceType::Queen,
                            'k' => PieceType::King,
                            _ => unreachable!("matched a piece letter above"),
                        };
                        let square =
                            Square::new_unchecked((7 - rank_index) as u8, file_count as u8);
                        pieces.push((square, Piece::new(piece_type, color)));
                        file_count += 1;
                    }
                    _ => return Err(FenError::PiecePlacement),
                }
            }
            if file_count != 8 {
                return Err(FenError::PiecePlacement);
            }
        }
        Ok(pieces)
    }

    /// Parses the side to move part of the FEN into a Color enum.
    pub fn side_to_move(&self) -> Result<Color, FenError> {
        match self.side_to_move.as_str() {
            "w" => Ok(Color::White),
            "b" => Ok(Color::Black),
            _ => Err(FenError::SideToMove),
        }
    }

    /// Parses the castling rights part of the FEN into a CastlingRights struct.
    pub fn castling_rights(&self) -> Result<CastlingRights, FenError> {
        if self.castling_rights == "-" {
            return Ok(CastlingRights::empty());
        }

        let mut rights = CastlingRights::empty();
        let mut seen = 0u8;
        for character in self.castling_rights.chars() {
            let flag = match character {
                'K' => 0b0001,
                'Q' => 0b0010,
                'k' => 0b0100,
                'q' => 0b1000,
                _ => return Err(FenError::CastlingRights),
            };
            if seen & flag != 0 {
                return Err(FenError::CastlingRights);
            }
            seen |= flag;

            match character {
                'K' => rights.set_kingside(Color::White, true),
                'Q' => rights.set_queenside(Color::White, true),
                'k' => rights.set_kingside(Color::Black, true),
                'q' => rights.set_queenside(Color::Black, true),
                _ => unreachable!("matched a castling letter above"),
            }
        }
        Ok(rights)
    }

    /// Parses the en passant square part of the FEN into an Option<Square>.
    pub fn en_passant_square(&self) -> Result<Option<Square>, FenError> {
        match self.en_passant.as_str() {
            "-" => Ok(None),
            square => Square::from_algebraic(square)
                .map(Some)
                .map_err(|_| FenError::EnPassant),
        }
    }

    /// Parses the fifty-move clock part of the FEN into a u32.
    pub fn fifty_move_clock(&self) -> Result<u32, FenError> {
        self.fifty_move_clock
            .parse()
            .map_err(|_| FenError::FiftyMoveClock)
    }

    /// Parses the fullmove number part of the FEN into a u32.
    #[allow(dead_code)]
    pub fn fullmove_number(&self) -> Result<u32, FenError> {
        match self.fullmove_number.parse::<u32>() {
            Ok(0) | Err(_) => Err(FenError::FullmoveNumber),
            Ok(number) => Ok(number),
        }
    }
}

impl Display for Fen {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "{} {} {} {} {} {}",
            self.piece_placement,
            self.side_to_move,
            self.castling_rights,
            self.en_passant,
            self.fifty_move_clock,
            self.fullmove_number
        )
    }
}

impl Board {
    /// Creates a new Board in the starting position.
    pub fn starting() -> Self {
        Self::from_fen(STARTING_FEN).expect("starting FEN is valid!")
    }

    /// Creates a new Board from a FEN string.
    pub fn from_fen(fen: &str) -> Result<Self, FenError> {
        let fen = Fen::from_str(fen)?;
        let pieces = fen.piece_placement()?;
        let board = Board::new(
            &pieces,
            fen.side_to_move()?,
            fen.castling_rights()?,
            fen.en_passant_square()?,
            fen.fifty_move_clock()? as u8,
        )?;
        Ok(board)
    }

    /// Returns the FEN string representation of the current board position.
    pub fn to_fen(&self) -> String {
        let mut fen = String::new();
        for rank in (0..8).rev() {
            let mut empty_count = 0;
            for file in 0..8 {
                match self.piece_at(Square::new_unchecked(rank, file)) {
                    Some(piece) => {
                        if empty_count > 0 {
                            fen.push_str(&empty_count.to_string());
                            empty_count = 0;
                        }
                        let c = match piece.piece_type {
                            PieceType::Pawn => 'p',
                            PieceType::Knight => 'n',
                            PieceType::Bishop => 'b',
                            PieceType::Rook => 'r',
                            PieceType::Queen => 'q',
                            PieceType::King => 'k',
                        };
                        fen.push(if piece.color == Color::White {
                            c.to_ascii_uppercase()
                        } else {
                            c
                        });
                    }
                    None => {
                        empty_count += 1;
                    }
                }
            }
            if empty_count > 0 {
                fen.push_str(&empty_count.to_string());
            }
            if rank > 0 {
                fen.push('/');
            }
        }
        fen.push(' ');
        fen.push(if self.side_to_move() == Color::White {
            'w'
        } else {
            'b'
        });
        fen.push(' ');
        if self.castling_rights() == CastlingRights::empty() {
            fen.push('-');
        } else {
            if self.castling_rights().kingside(Color::White) {
                fen.push('K');
            }
            if self.castling_rights().queenside(Color::White) {
                fen.push('Q');
            }
            if self.castling_rights().kingside(Color::Black) {
                fen.push('k');
            }
            if self.castling_rights().queenside(Color::Black) {
                fen.push('q');
            }
        }
        fen.push(' ');
        match self.en_passant_square() {
            Some(square) => {
                fen.push_str(&square.algebraic());
            }
            None => {
                fen.push('-');
            }
        }
        fen.push_str(&format!(
            " {} {}",
            self.fifty_move_clock(),
            self.moves().len() / 2 + 1
        )); // halfmove and fullmove clocks
        fen
    }
}
