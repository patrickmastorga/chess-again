use std::fmt::{Display, Formatter};

use crate::bitboard::Bitboard;

/// The six piece types, with values matching array indices.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PieceType {
    Pawn = 0,
    Knight = 1,
    Bishop = 2,
    Rook = 3,
    Queen = 4,
    King = 5,
}

/// The two chess colors, with values matching array indices.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Color {
    White = 0,
    Black = 1,
}

impl Color {
    /// Returns the opposite color
    pub fn opposite(self) -> Color {
        match self {
            Color::White => Color::Black,
            Color::Black => Color::White,
        }
    }
}

/// A colored chess piece.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Piece {
    pub piece_type: PieceType,
    pub color: Color,
}

impl Piece {
    pub const fn new(piece_type: PieceType, color: Color) -> Self {
        Self { piece_type, color }
    }

    /// Returns a piece with the same type but the opposite color.
    pub fn mirrored(&self) -> Self {
        Self {
            piece_type: self.piece_type,
            color: self.color.opposite(),
        }
    }
}

/// Why a [`Square`] could not be constructed.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SquareError {
    /// A rank or file outside `0..8`.
    OutOfRange,
    /// The algebraic notation of the square that was invalid.
    InvalidAlgebraic { notation: String },
}

impl std::fmt::Display for SquareError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::OutOfRange => write!(f, "square index must be in 0..64"),
            Self::InvalidAlgebraic { notation } => {
                write!(f, "invalid algebraic square: {}", notation)
            }
        }
    }
}

impl std::error::Error for SquareError {}

/// A board square using `rank * 8 + file`, with `a1 = 0` and `h8 = 63`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Square(u8);

impl Square {
    /// Creates a square from zero-based rank and file coordinates.
    pub fn new(rank: u8, file: u8) -> Result<Self, SquareError> {
        if rank >= 8 || file >= 8 {
            return Err(SquareError::OutOfRange);
        }
        Ok(Self(rank * 8 + file))
    }

    /// Creates a square from a `rank * 8 + file` index.
    pub fn from_index(index: u8) -> Result<Self, SquareError> {
        if index >= 64 {
            return Err(SquareError::OutOfRange);
        }
        Ok(Self(index))
    }

    /// Creates a square from a `rank * 8 + file` index without checking.
    pub const fn from_index_unchecked(index: usize) -> Self {
        Self(index as u8)
    }

    /// Creates a square from zero-based rank and file coordinates without checking.
    pub const fn new_unchecked(rank: u8, file: u8) -> Self {
        Self(rank * 8 + file)
    }

    /// Parses an algebraic square name such as `"e4"`.
    pub fn from_algebraic(notation: &str) -> Result<Self, SquareError> {
        let bytes = notation.as_bytes();
        if bytes.len() != 2 {
            return Err(SquareError::InvalidAlgebraic {
                notation: notation.to_string(),
            });
        }
        let file = bytes[0].checked_sub(b'a').filter(|file| *file < 8).ok_or(
            SquareError::InvalidAlgebraic {
                notation: notation.to_string(),
            },
        )?;
        let rank = bytes[1].checked_sub(b'1').filter(|rank| *rank < 8).ok_or(
            SquareError::InvalidAlgebraic {
                notation: notation.to_string(),
            },
        )?;
        Self::new(rank, file)
    }

    /// Zero-based rank, with rank 1 represented by zero.
    pub const fn rank(self) -> u8 {
        self.0 / 8
    }

    /// Zero-based file, with file a represented by zero.
    pub const fn file(self) -> u8 {
        self.0 % 8
    }

    /// The `rank * 8 + file` index.
    pub const fn index(self) -> usize {
        self.0 as usize
    }

    /// The algebraic name, e.g. `"e4"`.
    pub fn algebraic(self) -> String {
        format!(
            "{}{}",
            (b'a' + self.file()) as char,
            (b'1' + self.rank()) as char
        )
    }

    /// Whether this is a light square (`a1` is dark).
    pub const fn is_light(self) -> bool {
        (self.rank() + self.file()) % 2 == 1
    }

    /// Returns a new square that is the mirror of this square across the horizontal axis of the board.
    pub const fn mirrored(self) -> Self {
        Self(self.0 ^ 0b111000)
    }
}

/// An error that can occur when parsing algebraic notation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum UciMoveError {
    InvalidLength,
    /// A string that is not a valid algebraic notation
    InvalidSquare {
        notation: String,
    },
    /// A promotion piece that is not valid.
    InvalidPromotion {
        piece: char,
    },
}

impl std::fmt::Display for UciMoveError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::InvalidLength => write!(f, "invalid move length"),
            Self::InvalidSquare { notation } => {
                write!(f, "invalid algebraic notation: {}", notation)
            }
            Self::InvalidPromotion { piece } => write!(f, "invalid promotion piece: {}", piece),
        }
    }
}

impl std::error::Error for UciMoveError {}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Move {
    pub source: Square,
    pub dest: Square,
    pub promotion: Option<PieceType>,
}

impl Move {
    /// A null move, used to represent no move.
    pub const NULL: Self = Self {
        source: Square::from_index_unchecked(0),
        dest: Square::from_index_unchecked(0),
        promotion: None,
    };

    pub const fn new(source: Square, dest: Square, promotion: Option<PieceType>) -> Self {
        Self {
            source,
            dest,
            promotion,
        }
    }

    /// The source square of the move.
    pub const fn source(&self) -> Square {
        self.source
    }

    /// The destination square of the move.
    pub const fn dest(&self) -> Square {
        self.dest
    }

    /// The piece type to which a pawn promotes, if this is a promotion move.
    pub const fn promotion(&self) -> Option<PieceType> {
        self.promotion
    }

    /// Returns a new move that is the mirror of this move across the horizontal axis of the board.
    pub fn mirrored(&self) -> Self {
        Self {
            source: self.source.mirrored(),
            dest: self.dest.mirrored(),
            promotion: self.promotion,
        }
    }

    /// Parses a move from a UCI string, e.g. `"e2e4"` or `"e7e8q"`.
    pub fn from_uci_str(s: &str) -> Result<Self, UciMoveError> {
        let input = s.trim().to_ascii_lowercase();
        if input == "0000" {
            return Ok(Self::NULL);
        }
        let input_bytes = input.as_bytes();
        if input_bytes.len() != 4 && input_bytes.len() != 5 {
            return Err(UciMoveError::InvalidLength);
        }

        let from =
            Square::from_algebraic(&input[0..2]).map_err(|_| UciMoveError::InvalidSquare {
                notation: input[0..2].to_string(),
            })?;
        let to = Square::from_algebraic(&input[2..4]).map_err(|_| UciMoveError::InvalidSquare {
            notation: input[2..4].to_string(),
        })?;
        let promotion = match input_bytes.get(4) {
            None => None,
            Some(b'n') => Some(PieceType::Knight),
            Some(b'b') => Some(PieceType::Bishop),
            Some(b'r') => Some(PieceType::Rook),
            Some(b'q') => Some(PieceType::Queen),
            Some(_) => {
                return Err(UciMoveError::InvalidPromotion {
                    piece: input_bytes[4] as char,
                });
            }
        };
        Ok(Self::new(from, to, promotion))
    }
}

impl Display for Move {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        if self == &Move::NULL {
            return write!(f, "0000");
        }

        write!(
            f,
            "{}{}",
            self.source().algebraic(),
            self.dest().algebraic()
        )?;

        if let Some(piece_type) = self.promotion() {
            let promotion = match piece_type {
                PieceType::Pawn => 'p',
                PieceType::Knight => 'n',
                PieceType::Bishop => 'b',
                PieceType::Rook => 'r',
                PieceType::Queen => 'q',
                PieceType::King => 'k',
            };
            write!(f, "{promotion}")?;
        }
        Ok(())
    }
}

/// Represents the castling rights for both sides in a chess game.
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CastlingRights(u8);

impl CastlingRights {
    /// Creates a new `CastlingRights` with no castling rights for either side.
    pub fn empty() -> Self {
        Self(0u8)
    }

    /// Returns the bit representation of the castling rights.
    /// The bits are interpreted as follows:
    /// - Bit 0: White kingside castling right
    /// - Bit 1: White queenside castling right
    /// - Bit 2: Black kingside castling right
    /// - Bit 3: Black queenside castling right
    pub fn bits(&self) -> u8 {
        self.0
    }

    /// Creates a new `CastlingRights` from the given bit representation.
    /// The bits are interpreted as follows:
    /// - Bit 0: White kingside castling right
    /// - Bit 1: White queenside castling right
    /// - Bit 2: Black kingside castling right
    /// - Bit 3: Black queenside castling right
    pub fn from_bits(bits: u8) -> Self {
        Self(bits)
    }

    /// Sets the kingside castling right for the given color.
    pub fn set_kingside(&mut self, color: Color, can_castle: bool) {
        match color {
            Color::White => {
                if can_castle {
                    self.0 |= 0b0001;
                } else {
                    self.0 &= !0b0001;
                }
            }
            Color::Black => {
                if can_castle {
                    self.0 |= 0b0100;
                } else {
                    self.0 &= !0b0100;
                }
            }
        }
    }

    /// Sets the queenside castling right for the given color.
    pub fn set_queenside(&mut self, color: Color, can_castle: bool) {
        match color {
            Color::White => {
                if can_castle {
                    self.0 |= 0b0010;
                } else {
                    self.0 &= !0b0010;
                }
            }
            Color::Black => {
                if can_castle {
                    self.0 |= 0b1000;
                } else {
                    self.0 &= !0b1000;
                }
            }
        }
    }

    /// Returns true if the given color has kingside castling rights, false otherwise.
    pub fn kingside(&self, color: Color) -> bool {
        match color {
            Color::White => self.0 & 0b0001 != 0,
            Color::Black => self.0 & 0b0100 != 0,
        }
    }

    /// Returns true if the given color has queenside castling rights, false otherwise.
    pub fn queenside(&self, color: Color) -> bool {
        match color {
            Color::White => self.0 & 0b0010 != 0,
            Color::Black => self.0 & 0b1000 != 0,
        }
    }

    /// Returns a new `CastlingRights`, swapping the castling rights of white and black.
    pub fn mirrored(&self) -> Self {
        let black = self.0 >> 2;
        let white = self.0 & 0b0011;
        Self((white << 2) | black)
    }
}

/// Board metadata not deduceable when undoing moves
#[derive(Debug, Clone, Copy)]
struct BoardMetadata {
    castling_rights: CastlingRights,
    en_passant_square: Option<Square>, // square that a pawn has just double-jumped over, if any
    fifty_move_clock: u8,
    zobrist: u64,
}

/// Why a [`Board`] could not be constructed.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BoardError {
    /// A side does not have exactly one king.
    KingCount { color: Color },
    /// A castling right names a king or rook that is not on its original square.
    InvalidCastlingRight { color: Color, kingside: bool },
    /// The en-passant square could not have arisen from a legal double jump.
    EnPassant,
}

impl std::fmt::Display for BoardError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            BoardError::KingCount { color } => {
                write!(f, "Invalid number of kings for color {:?}", color)
            }
            BoardError::InvalidCastlingRight { color, kingside } => write!(
                f,
                "Invalid castling right for color {:?}, kingside: {}",
                color, kingside
            ),
            BoardError::EnPassant => write!(f, "Invalid en-passant square"),
        }
    }
}

impl std::error::Error for BoardError {}

/// Primary structure for representing and manipulating a chess board state
#[derive(Debug, Clone)]
pub struct Board {
    colors: [Bitboard; 2], // indexed by Color
    pieces: [Bitboard; 6], // indexed by PieceType
    side_to_move: Color,
    metadata: Vec<BoardMetadata>,
    moves: Vec<(Move, Option<PieceType>)>,
}
impl Board {
    /// Creates a new `Board` from the given pieces, side to move, castling rights, en passant square, and fifty-move clock.
    pub fn new(
        pieces: &[(Square, Piece)],
        side_to_move: Color,
        castling_rights: CastlingRights,
        en_passant_square: Option<Square>,
        fifty_move_clock: u8,
    ) -> Result<Self, BoardError> {
        // Set board fields and initialize zobrist hash

        let fifty_move_clock = fifty_move_clock.min(100);
        let mut board = Board {
            colors: [Bitboard::EMPTY; 2],
            pieces: [Bitboard::EMPTY; 6],
            side_to_move,
            metadata: vec![BoardMetadata {
                castling_rights,
                en_passant_square,
                fifty_move_clock: fifty_move_clock,
                zobrist: 0,
            }],
            moves: Vec::new(),
        };

        for &(square, piece) in pieces {
            board.put_piece(piece.piece_type, piece.color, square.index());
        }

        if side_to_move == Color::Black {
            *board.zobrist_mut() ^= zobrist::color();
        }

        if castling_rights.kingside(Color::White) {
            *board.zobrist_mut() ^= zobrist::kingside_castling(Color::White);
        }
        if castling_rights.queenside(Color::White) {
            *board.zobrist_mut() ^= zobrist::queenside_castling(Color::White);
        }
        if castling_rights.kingside(Color::Black) {
            *board.zobrist_mut() ^= zobrist::kingside_castling(Color::Black);
        }
        if castling_rights.queenside(Color::Black) {
            *board.zobrist_mut() ^= zobrist::queenside_castling(Color::Black);
        }

        if let Some(en_passant_square) = en_passant_square {
            *board.zobrist_mut() ^= zobrist::en_passant(en_passant_square.index());
        }

        // validate board

        // one king of each color
        if board.kings(Color::White).count() != 1 {
            return Err(BoardError::KingCount {
                color: Color::White,
            });
        }
        if board.kings(Color::Black).count() != 1 {
            return Err(BoardError::KingCount {
                color: Color::Black,
            });
        }
        let white_king_index = board
            .kings(Color::White)
            .lsb_index()
            .expect("validated above.");
        let black_king_index = board
            .kings(Color::Black)
            .lsb_index()
            .expect("validated above.");

        // castling rights are valid
        if board.castling_rights().kingside(Color::White)
            && (white_king_index != 4 || !board.rooks(Color::White).contains(7))
        {
            return Err(BoardError::InvalidCastlingRight {
                color: Color::White,
                kingside: true,
            });
        }
        if board.castling_rights().queenside(Color::White)
            && (white_king_index != 4 || !board.rooks(Color::White).contains(0))
        {
            return Err(BoardError::InvalidCastlingRight {
                color: Color::White,
                kingside: false,
            });
        }
        if board.castling_rights().kingside(Color::Black)
            && (black_king_index != 60 || !board.rooks(Color::Black).contains(63))
        {
            return Err(BoardError::InvalidCastlingRight {
                color: Color::Black,
                kingside: true,
            });
        }
        if board.castling_rights().queenside(Color::Black)
            && (black_king_index != 60 || !board.rooks(Color::Black).contains(56))
        {
            return Err(BoardError::InvalidCastlingRight {
                color: Color::Black,
                kingside: false,
            });
        }

        // en passant square is valid
        if let Some(en_passant_square) = board.en_passant_square() {
            let en_passant_index = en_passant_square.index();
            // compute the source and destination squares and color of the pawn double jump
            let (source, destination, color) = match en_passant_index >> 3 {
                2 => {
                    let source = 1 * 8 + (en_passant_index & 0b111);
                    let destination = 3 * 8 + (en_passant_index & 0b111);
                    (source, destination, Color::Black)
                }
                5 => {
                    let source = 6 * 8 + (en_passant_index & 0b111);
                    let destination = 4 * 8 + (en_passant_index & 0b111);
                    (source, destination, Color::White)
                }
                _ => {
                    return Err(BoardError::EnPassant);
                }
            };
            // validate that the pawn double jump could have occured on the last move
            if board.side_to_move() != color
                || board.all_pieces().contains(source)
                || board.all_pieces().contains(en_passant_index)
                || !board.pawns(color.opposite()).contains(destination)
            {
                return Err(BoardError::EnPassant);
            }
        }

        Ok(board)
    }

    // public getters

    /// Returns the piece on the given square, if any.
    pub fn piece_at(&self, square: Square) -> Option<Piece> {
        self.piece_at_index(square.index())
    }

    /// Total material on the board for both sides, counting a pawn as one and
    /// knights and bishops as three, rooks as five and queens as nine.
    ///
    /// This is the quantity Stockfish's win-draw-loss model is parameterised by.
    /// It is computed from the per-piece bitboards with a population count each,
    /// which is a single instruction per piece type, and the bitboards already
    /// hold both colors together, so there is no need to split by color.
    ///
    /// Kings are not counted, as they are always present and carry no weight.
    pub fn material(&self) -> u32 {
        // (piece type, its value), skipping the king, which is always present
        // and carries no weight.
        const VALUES: [(PieceType, u32); 5] = [
            (PieceType::Pawn, 1),
            (PieceType::Knight, 3),
            (PieceType::Bishop, 3),
            (PieceType::Rook, 5),
            (PieceType::Queen, 9),
        ];
        VALUES
            .iter()
            .map(|&(piece_type, value)| self.pieces[piece_type as usize].count() as u32 * value)
            .sum()
    }

    /// All pieces on the board with their squares, in no particular order.
    pub fn pieces(&self) -> Vec<(Square, Piece)> {
        let mut pieces = Vec::with_capacity(32);
        for piece_type in [
            PieceType::Pawn,
            PieceType::Knight,
            PieceType::Bishop,
            PieceType::Rook,
            PieceType::Queen,
            PieceType::King,
        ] {
            for color in [Color::Black, Color::White] {
                for square in
                    (self.pieces[piece_type as usize] & self.colors[color as usize]).iter_indices()
                {
                    if self.pieces_of_color(color).contains(square) {
                        pieces.push((
                            Square::from_index_unchecked(square),
                            Piece::new(piece_type, color),
                        ));
                    }
                }
            }
        }
        pieces
    }

    /// Returns the piece on the given square index, if any.
    pub(crate) fn piece_at_index(&self, square: usize) -> Option<Piece> {
        for piece_type in [
            PieceType::Pawn,
            PieceType::Knight,
            PieceType::Bishop,
            PieceType::Rook,
            PieceType::Queen,
            PieceType::King,
        ] {
            if self.pieces[piece_type as usize].contains(square) {
                let color = if self.pieces_of_color(Color::Black).contains(square) {
                    Color::Black
                } else {
                    Color::White
                };
                return Some(Piece::new(piece_type, color));
            }
        }
        None
    }

    /// Returns the color of the player whose turn it is to move.
    pub fn side_to_move(&self) -> Color {
        self.side_to_move
    }

    /// Returns the struct containing the castling rights for both sides.
    pub fn castling_rights(&self) -> CastlingRights {
        self.metadata
            .last()
            .expect("Metadata should always be available.")
            .castling_rights
    }

    /// Returns the square that a pawn has just double-jumped over, if any.
    pub fn en_passant_square(&self) -> Option<Square> {
        self.metadata
            .last()
            .expect("Metadata should always be available.")
            .en_passant_square
    }

    /// Returns the number of halfmoves since the last pawn advance or capture, for the fifty-move rule.
    pub fn fifty_move_clock(&self) -> u8 {
        self.metadata
            .last()
            .expect("Metadata should always be available.")
            .fifty_move_clock
    }

    /// Returns the Zobrist hash of the current board state
    pub fn zobrist(&self) -> u64 {
        self.metadata
            .last()
            .expect("Metadata should always be available.")
            .zobrist
    }

    /// Returns the list of moves that have been made on this board, in order.
    pub fn moves(&self) -> &[(Move, Option<PieceType>)] {
        &self.moves
    }

    /// Returns true if the position is a draw due to threefold repetition, false otherwise.
    pub fn is_threefold_repetition(&self) -> bool {
        self.repetition_count() >= 3
    }

    /// Returns the number of times the current position is recorded in the board's history
    pub fn repetition_count(&self) -> usize {
        let current_zobrist = self.zobrist();
        let history_length = (self.fifty_move_clock() as usize + 1).min(self.metadata.len());
        self.metadata
            .iter()
            .rev()
            .take(history_length)
            .filter(|metadata| metadata.zobrist == current_zobrist)
            .count()
    }

    /// Returns true if the position is a draw due to insufficient material, false otherwise.
    pub fn is_insufficient_material(&self) -> bool {
        // Any pawn, rook, or queen means that a checkmate is possible.
        if !(self.pawns(Color::White) | self.pawns(Color::Black)).is_empty()
            || !(self.rooks(Color::White) | self.rooks(Color::Black)).is_empty()
            || !(self.queens(Color::White) | self.queens(Color::Black)).is_empty()
        {
            return false;
        }

        let white_knights = self.knights(Color::White).count();
        let black_knights = self.knights(Color::Black).count();
        let total_knights = white_knights + black_knights;
        let total_bishops = self.bishops(Color::White).count() + self.bishops(Color::Black).count();

        // Two knights can provide mating material, as can a knight against
        // any other minor piece (including another knight).
        if total_knights >= 2 || (total_knights > 0 && total_bishops > 0) {
            return false;
        }

        if total_bishops == 0 {
            // King versus king, or king and one knight versus king.
            return true;
        }

        // Bishops can mate only when bishops of both square colours are
        // present. Square 0 is a dark square with this board's indexing.
        let bishops = self.bishops(Color::White) | self.bishops(Color::Black);
        let has_dark_square_bishop = bishops
            .iter_indices()
            .any(|square| (square / 8 + square % 8) % 2 == 0);
        let has_light_square_bishop = bishops
            .iter_indices()
            .any(|square| (square / 8 + square % 8) % 2 != 0);

        !(has_dark_square_bishop && has_light_square_bishop)
    }

    /// Bitboard gettrs

    pub fn all_pieces(&self) -> Bitboard {
        self.colors[0] | self.colors[1]
    }

    pub fn pieces_of_color(&self, color: Color) -> Bitboard {
        self.colors[color as usize]
    }

    pub fn pawns(&self, color: Color) -> Bitboard {
        self.pieces[PieceType::Pawn as usize] & self.pieces_of_color(color)
    }

    pub fn knights(&self, color: Color) -> Bitboard {
        self.pieces[PieceType::Knight as usize] & self.pieces_of_color(color)
    }

    pub fn bishops(&self, color: Color) -> Bitboard {
        self.pieces[PieceType::Bishop as usize] & self.pieces_of_color(color)
    }

    pub fn rooks(&self, color: Color) -> Bitboard {
        self.pieces[PieceType::Rook as usize] & self.pieces_of_color(color)
    }

    pub fn queens(&self, color: Color) -> Bitboard {
        self.pieces[PieceType::Queen as usize] & self.pieces_of_color(color)
    }

    pub fn kings(&self, color: Color) -> Bitboard {
        self.pieces[PieceType::King as usize] & self.pieces_of_color(color)
    }

    // public mutable methods

    /// Makes the given move on the board. Returns the captured piece type, if any.
    ///
    /// **Unsafe**: does not check for existence of a piece on the source square, legality of the move, or any other invariants. Use with caution.
    pub fn make_move_unchecked(&mut self, mv: Move) -> Option<PieceType> {
        let source = mv.source().index();
        let destination = mv.dest().index();
        let friendly_color = self.side_to_move();
        let opponent_color = friendly_color.opposite();
        let moving_piece = self
            .piece_at_index(source)
            .map(|piece| piece.piece_type)
            .expect("Source square should have a piece.");
        // Advance the metedata
        self.metadata.push(
            *self
                .metadata
                .last()
                .expect("Metadata should always be available."),
        );
        *self.fifty_move_clock_mut() = self.fifty_move_clock().saturating_add(1).min(100);
        let en_passant_square = self.en_passant_square();
        *self.en_passant_square_mut() = None;
        self.flip_color();
        // Handle the move
        let captured_piece = match (moving_piece, mv.promotion()) {
            // Promotion move
            (PieceType::Pawn, Some(promoted_to))
                if !matches!(promoted_to, PieceType::Pawn | PieceType::King) =>
            {
                *self.fifty_move_clock_mut() = 0;
                let captured_piece = self
                    .piece_at_index(destination)
                    .map(|piece| piece.piece_type);
                if let Some(captured_piece) = captured_piece {
                    self.remove_piece(captured_piece, opponent_color, destination);
                    self.revoke_castling_rights_for_piece(
                        captured_piece,
                        opponent_color,
                        destination,
                    );
                }
                self.remove_piece(PieceType::Pawn, friendly_color, source);
                self.put_piece(promoted_to, friendly_color, destination);
                captured_piece
            }
            // Castling move
            (PieceType::King, _) if source.abs_diff(destination) == 2 => {
                let kingside = destination > source;
                self.set_kingside_castling(friendly_color, false);
                self.set_queenside_castling(friendly_color, false);
                let (rook_source, rook_destination) = if kingside {
                    (source + 3, source + 1)
                } else {
                    (source - 4, source - 1)
                };
                self.remove_piece(PieceType::Rook, friendly_color, rook_source);
                self.put_piece(PieceType::Rook, friendly_color, rook_destination);
                self.remove_piece(PieceType::King, friendly_color, source);
                self.put_piece(PieceType::King, friendly_color, destination);
                None
            }
            // En passant capture
            (PieceType::Pawn, _) if Some(mv.dest()) == en_passant_square => {
                *self.fifty_move_clock_mut() = 0;
                let target = source / 8 * 8 + destination % 8;
                self.remove_piece(PieceType::Pawn, opponent_color, target);
                self.remove_piece(PieceType::Pawn, friendly_color, source);
                self.put_piece(PieceType::Pawn, friendly_color, destination);
                Some(PieceType::Pawn)
            }
            // Regular move
            _ => {
                self.revoke_castling_rights_for_piece(moving_piece, friendly_color, source);
                let captured_piece = self
                    .piece_at_index(destination)
                    .map(|piece| piece.piece_type);
                if moving_piece == PieceType::Pawn {
                    *self.fifty_move_clock_mut() = 0;
                    if source.abs_diff(destination) == 16 {
                        self.put_en_passant((source + destination) / 2);
                    }
                }
                if let Some(captured_piece) = captured_piece {
                    *self.fifty_move_clock_mut() = 0;
                    self.remove_piece(captured_piece, opponent_color, destination);
                    self.revoke_castling_rights_for_piece(
                        captured_piece,
                        opponent_color,
                        destination,
                    );
                }
                self.remove_piece(moving_piece, friendly_color, source);
                self.put_piece(moving_piece, friendly_color, destination);
                captured_piece
            }
        };
        self.moves.push((mv, captured_piece));
        captured_piece
    }

    /// Undoes the last move made on the board, returning it. Panics if no moves have been made.
    pub fn unmake_move(&mut self) -> Move {
        let (mv, captured_piece) = self.moves.pop().expect("Move stack should not be empty.");
        let source = mv.source().index();
        let destination = mv.dest().index();
        let opponent_color = self.side_to_move();
        let friendly_color = opponent_color.opposite();
        let moving_piece = self
            .piece_at_index(destination)
            .map(|piece| piece.piece_type)
            .expect("Destination square should have a piece.");
        // Revert the metadata.
        self.metadata.pop();
        self.side_to_move = self.side_to_move.opposite();
        // Revert the move
        match (moving_piece, mv.promotion()) {
            // Promotion move
            (_, Some(promoted_to)) => {
                self.remove_piece_no_zobrist(promoted_to, friendly_color, destination);
                self.put_piece_no_zobrist(PieceType::Pawn, friendly_color, source);
                if let Some(captured_piece) = captured_piece {
                    self.put_piece_no_zobrist(captured_piece, opponent_color, destination);
                }
            }
            // Castling move
            (PieceType::King, _) if source.abs_diff(destination) == 2 => {
                let kingside = destination > source;
                let (rook_source, rook_destination) = if kingside {
                    (source + 3, source + 1)
                } else {
                    (source - 4, source - 1)
                };
                self.remove_piece_no_zobrist(PieceType::Rook, friendly_color, rook_destination);
                self.put_piece_no_zobrist(PieceType::Rook, friendly_color, rook_source);
                self.remove_piece_no_zobrist(PieceType::King, friendly_color, destination);
                self.put_piece_no_zobrist(PieceType::King, friendly_color, source);
            }
            // En passant capture
            (PieceType::Pawn, _) if Some(mv.dest()) == self.en_passant_square() => {
                let target = source / 8 * 8 + destination % 8;
                self.remove_piece_no_zobrist(PieceType::Pawn, friendly_color, destination);
                self.put_piece_no_zobrist(PieceType::Pawn, friendly_color, source);
                self.put_piece_no_zobrist(PieceType::Pawn, opponent_color, target);
            }
            // Regular move
            _ => {
                self.remove_piece_no_zobrist(moving_piece, friendly_color, destination);
                self.put_piece_no_zobrist(moving_piece, friendly_color, source);
                if let Some(captured_piece) = captured_piece {
                    self.put_piece_no_zobrist(captured_piece, opponent_color, destination);
                }
            }
        }
        mv
    }

    // private mutable getters

    fn fifty_move_clock_mut(&mut self) -> &mut u8 {
        &mut self
            .metadata
            .last_mut()
            .expect("Metadata should always be available.")
            .fifty_move_clock
    }

    fn en_passant_square_mut(&mut self) -> &mut Option<Square> {
        &mut self
            .metadata
            .last_mut()
            .expect("Metadata should always be available.")
            .en_passant_square
    }

    fn zobrist_mut(&mut self) -> &mut u64 {
        &mut self
            .metadata
            .last_mut()
            .expect("Metadata should always be available.")
            .zobrist
    }

    fn castling_rights_mut(&mut self) -> &mut CastlingRights {
        &mut self
            .metadata
            .last_mut()
            .expect("Metadata should always be available.")
            .castling_rights
    }

    // private mutable methods

    fn flip_color(&mut self) {
        self.side_to_move = self.side_to_move.opposite();
        *self.zobrist_mut() ^= zobrist::color();
    }

    fn set_kingside_castling(&mut self, color: Color, value: bool) {
        if self.castling_rights().kingside(color) != value {
            self.castling_rights_mut().set_kingside(color, value);
            *self.zobrist_mut() ^= zobrist::kingside_castling(color);
        }
    }

    fn set_queenside_castling(&mut self, color: Color, value: bool) {
        if self.castling_rights().queenside(color) != value {
            self.castling_rights_mut().set_queenside(color, value);
            *self.zobrist_mut() ^= zobrist::queenside_castling(color);
        }
    }

    /// Revokes the castling rights a piece's departure or capture removes.
    fn revoke_castling_rights_for_piece(
        &mut self,
        piece_type: PieceType,
        color: Color,
        index: usize,
    ) {
        match (piece_type, color, index) {
            (PieceType::King, Color::White, 4) => {
                self.set_kingside_castling(Color::White, false);
                self.set_queenside_castling(Color::White, false);
            }
            (PieceType::King, Color::Black, 60) => {
                self.set_kingside_castling(Color::Black, false);
                self.set_queenside_castling(Color::Black, false);
            }
            (PieceType::Rook, Color::White, 0) => self.set_queenside_castling(Color::White, false),
            (PieceType::Rook, Color::White, 7) => self.set_kingside_castling(Color::White, false),
            (PieceType::Rook, Color::Black, 56) => self.set_queenside_castling(Color::Black, false),
            (PieceType::Rook, Color::Black, 63) => self.set_kingside_castling(Color::Black, false),
            _ => {}
        }
    }

    /// **Unsafe**: does not check for existing pieces on the square
    fn put_piece(&mut self, piece_type: PieceType, color: Color, square: usize) {
        self.pieces[piece_type as usize].set(square);
        self.colors[color as usize].set(square);
        *self.zobrist_mut() ^= zobrist::piece_square(piece_type, color, square);
    }

    /// **Unsafe**: does not check for existing pieces on the square
    fn put_piece_no_zobrist(&mut self, piece_type: PieceType, color: Color, square: usize) {
        self.pieces[piece_type as usize].set(square);
        self.colors[color as usize].set(square);
    }

    /// **Unsafe**: assumes piece is present on the square
    fn remove_piece(&mut self, piece_type: PieceType, color: Color, square: usize) {
        self.pieces[piece_type as usize].clear(square);
        self.colors[color as usize].clear(square);
        *self.zobrist_mut() ^= zobrist::piece_square(piece_type, color, square);
    }

    /// **Unsafe**: assumes piece is present on the square
    fn remove_piece_no_zobrist(&mut self, piece_type: PieceType, color: Color, square: usize) {
        self.pieces[piece_type as usize].clear(square);
        self.colors[color as usize].clear(square);
    }

    /// **Unsafe**: assumes en passant square is unset
    fn put_en_passant(&mut self, square: usize) {
        *self.en_passant_square_mut() = Some(Square::from_index_unchecked(square));
        *self.zobrist_mut() ^= zobrist::en_passant(square);
    }
}

impl Display for Board {
    /// Stockfish-style board representation
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Board: {}\n", self.to_fen())?;
        for rank in (0..8).rev() {
            write!(f, " +---+---+---+---+---+---+---+---+\n")?;
            for file in 0..8 {
                let square = rank * 8 + file;
                let piece_char = match self.piece_at_index(square) {
                    Some(piece) => {
                        let c = match piece.piece_type {
                            PieceType::Pawn => 'P',
                            PieceType::Knight => 'N',
                            PieceType::Bishop => 'B',
                            PieceType::Rook => 'R',
                            PieceType::Queen => 'Q',
                            PieceType::King => 'K',
                        };
                        if piece.color == Color::Black {
                            c.to_ascii_lowercase()
                        } else {
                            c
                        }
                    }
                    None => ' ',
                };
                write!(f, " | {}", piece_char)?;
            }
            writeln!(f, " |")?;
        }
        write!(f, " +---+---+---+---+---+---+---+---+\n")
    }
}

/// Module for storing Zobrist hash values for pieces, colors, castling rights, and en passant squares.
mod zobrist {
    use crate::{Color, PieceType};

    const fn splitmix64_next(state: &mut u64) -> u64 {
        // increment the state
        *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);

        // apply MurmurHash3 mixer to state
        let mut z = *state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);

        z ^ (z >> 31)
    }

    struct ZobristTables {
        pieces: [u64; 12 * 64],
        en_passant: [u64; 64],
        castling: [u64; 4],
        color: u64,
    }
    const fn generate_zobrist_tables(seed: u64) -> ZobristTables {
        let mut state = seed;
        let mut pieces = [0u64; 12 * 64];
        let mut en_passant = [0u64; 64];
        let mut castling = [0u64; 4];

        let mut i: usize = 0;
        while i < 12 * 64 {
            pieces[i] = splitmix64_next(&mut state);
            i += 1;
        }
        i = 0;
        while i < 64 {
            en_passant[i] = splitmix64_next(&mut state);
            i += 1;
        }
        i = 0;
        while i < 4 {
            castling[i] = splitmix64_next(&mut state);
            i += 1;
        }
        let color = splitmix64_next(&mut state);

        ZobristTables {
            pieces,
            en_passant,
            castling,
            color,
        }
    }

    const ZOBRIST_TABLES: ZobristTables = generate_zobrist_tables(0x9E3779B97F4A7C15u64);

    pub const fn piece_square(piece_type: PieceType, color: Color, square: usize) -> u64 {
        let piece = (color as usize) * 6 + (piece_type as usize);
        ZOBRIST_TABLES.pieces[(piece << 6) | square]
    }

    pub const fn color() -> u64 {
        ZOBRIST_TABLES.color
    }

    pub const fn kingside_castling(color: Color) -> u64 {
        ZOBRIST_TABLES.castling[color as usize]
    }

    pub const fn queenside_castling(color: Color) -> u64 {
        ZOBRIST_TABLES.castling[color as usize + 2]
    }

    pub const fn en_passant(square: usize) -> u64 {
        ZOBRIST_TABLES.en_passant[square]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn square_indexing_and_colors() {
        let a1 = Square::new(0, 0).expect("a1 is valid");
        let h8 = Square::new(7, 7).expect("h8 is valid");
        let h1 = Square::new(0, 7).expect("h1 is valid");
        let e4 = Square::new(3, 4).expect("e4 is valid");
        assert_eq!(a1.index(), 0);
        assert_eq!(h8.index(), 63);
        assert!(!a1.is_light());
        assert!(h1.is_light());
        assert!(e4.is_light());
        assert_eq!(Square::from_algebraic("e4"), Ok(e4));
        assert_eq!(e4.algebraic(), "e4");
        assert!(Square::new(8, 0).is_err());
        assert!(Square::from_algebraic("i9").is_err());
    }

    /// The start has 8 pawns, 4 minor pieces, 4 rooks and 2 queens a side.
    #[test]
    fn material_counts_the_starting_position() {
        // Per side: 8 pawns + (2N + 2B)*3 + 2R*5 + 1Q*9 = 8 + 12 + 10 + 9 = 39,
        // so 78 for both colors. This is exactly the upper end of the range
        // Stockfish's win-draw-loss model is fitted over, which is a good sign
        // the weights here are the ones it uses.
        assert_eq!(Board::starting().material(), 78);
    }

    /// Material must follow the pieces, not a cached counter: it is read
    /// straight from the bitboards, so it should agree with the piece list
    /// after moves that capture and promote.
    #[test]
    fn material_follows_actual_pieces() {
        let mut board = Board::starting();
        let moves = ["e4", "d5", "exd5", "Qxd5", "Nc3", "Qxd2", "Bxd2"];
        for san in moves {
            let mv = Move::from_san(san, &board).expect("test moves are legal");
            board.make_move_unchecked(mv);
        }

        // One white pawn traded for one black pawn, both queens gone, and a
        // white knight developed: recount from the piece list and compare.
        let expected: u32 = board
            .pieces()
            .iter()
            .map(|(_, piece)| match piece.piece_type {
                PieceType::Pawn => 1,
                PieceType::Knight | PieceType::Bishop => 3,
                PieceType::Rook => 5,
                PieceType::Queen => 9,
                PieceType::King => 0,
            })
            .sum();
        assert_eq!(board.material(), expected);
        // The line trades both queens and a pair of pawns, so material must
        // have dropped well below the starting 78.
        assert_eq!(board.material(), 66);
    }

    #[test]
    fn pieces_lists_starting_position() {
        let mut board = Board::starting();
        let pieces = board.pieces();
        assert_eq!(pieces.len(), 32);
        let e2 = Square::from_algebraic("e2").expect("e2 is valid");
        let e4 = Square::from_algebraic("e4").expect("e4 is valid");
        let e7 = Square::from_algebraic("e7").expect("e7 is valid");
        assert!(pieces.contains(&(e2, Piece::new(PieceType::Pawn, Color::White))));
        assert!(pieces.contains(&(e7, Piece::new(PieceType::Pawn, Color::Black))));

        // The list tracks moves.
        let mv = board
            .legal_moves()
            .iter()
            .find(|mv| mv.source() == e2 && mv.dest() == e4)
            .copied()
            .expect("e2e4 should be legal");
        board.make_move_unchecked(mv);
        let pieces = board.pieces();
        assert_eq!(pieces.len(), 32);
        assert!(!pieces.iter().any(|(square, _)| *square == e2));
        assert!(pieces.contains(&(e4, Piece::new(PieceType::Pawn, Color::White))));
    }
}
