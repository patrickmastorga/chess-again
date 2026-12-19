use chess_again_core::{
    Board, BoardError, CastlingRights, Color, Eval, GameResult, Move, Piece, PieceType, Square,
};

pub const SINGLE_MOVE_RECORD_SIZE: usize = 36;
pub const SINGLE_MOVE_EVAL_RECORD_SIZE: usize = 37;

/// Number of from/to move codes: one per `source * 64 + dest` pair.
pub const N_REGULAR_MOVE_CODES: usize = 64 * 64;
/// Number of promotion move codes: one per promotion cell and piece.
pub const N_PROMOTION_MOVE_CODES: usize = 8 * 8 * 4;
/// Total number of move codes a record can store.
pub const N_MOVE_CODES: usize = N_REGULAR_MOVE_CODES + N_PROMOTION_MOVE_CODES;

/// Why a decoding operation could fail.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DecodeError {
    /// The byte slice ended before a complete value could be read.
    UnexpectedEndOfBytes,
    /// A packed field held an invalid value.
    InvalidField {
        field: &'static str,
        message: String,
    },
}

impl std::fmt::Display for DecodeError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::UnexpectedEndOfBytes => {
                write!(
                    f,
                    "the byte slice ended before a complete value could be read"
                )
            }
            Self::InvalidField { field, message } => {
                write!(f, "invalid {field}: {message}")
            }
        }
    }
}

impl std::error::Error for DecodeError {}

/// A type that can be encoded and decoded into a string of bytes.
pub trait Encodeable: Sized {
    /// Maximum number of bytes the type occupies when encoded.
    const MAX_SIZE: usize;

    /// Encodes the value into the given byte vector.
    /// Returns the number of bytes written on success, or `None` if there was not enough room.
    fn encode(&self, bytes: &mut [u8]) -> Option<usize>;

    /// Decodes the value from the given byte slice.
    /// Returns the decoded value and the number of bytes read on success.
    fn decode(bytes: &[u8]) -> Result<(Self, usize), DecodeError>;
}

/// A type that can be sliced into individual encoded values from a byte slice.
pub trait Sliceable {
    /// Slices the given byte slice into individual encoded values of this type.
    /// Returns a vector of byte slices, each representing one encoded value.
    fn offsets(bytes: &[u8]) -> Result<Vec<u32>, DecodeError>;
}

/// An encodeable type that has a fixed encoded size.
pub trait EncodeableFixedSize: Encodeable {
    /// Number of bytes the type occupies when encoded.
    const SIZE: usize;
}

impl<T: EncodeableFixedSize> Sliceable for T {
    fn offsets(bytes: &[u8]) -> Result<Vec<u32>, DecodeError> {
        if bytes.len() % T::SIZE != 0 {
            return Err(DecodeError::UnexpectedEndOfBytes);
        }
        Ok((0..bytes.len() as u32).step_by(T::SIZE).collect())
    }
}

pub struct SingleMoveRecord {
    // relevant board data normalized to always have the side to move playing as white
    pub pieces: Vec<(Square, Piece)>,
    pub castling_rights: CastlingRights,
    pub en_passant_square: Option<Square>,
    pub side_to_move: Color,
    pub fifty_move_clock: u8,
    pub repetition_count: u8,
    pub next_move: Move,
    pub result: GameResult,
}

impl SingleMoveRecord {
    pub fn from_board(board: &Board, next_move: Move, result: GameResult) -> Self {
        if board.side_to_move() == Color::Black {
            // mirror perspective
            Self {
                pieces: board
                    .pieces()
                    .into_iter()
                    .map(|(sq, piece)| (sq.mirrored(), piece.mirrored()))
                    .collect(),
                castling_rights: board.castling_rights().mirrored(),
                en_passant_square: board.en_passant_square().map(|sq| sq.mirrored()),
                side_to_move: board.side_to_move(),
                fifty_move_clock: board.fifty_move_clock(),
                repetition_count: board.repetition_count().min(3) as u8,
                next_move: next_move.mirrored(),
                result: result.mirrored(),
            }
        } else {
            Self {
                pieces: board.pieces(),
                castling_rights: board.castling_rights(),
                en_passant_square: board.en_passant_square(),
                side_to_move: board.side_to_move(),
                fifty_move_clock: board.fifty_move_clock(),
                repetition_count: board.repetition_count().min(3) as u8,
                next_move,
                result,
            }
        }
    }

    pub fn to_board(&self, unnormalize: bool) -> Result<(Board, Move, GameResult), BoardError> {
        if unnormalize && self.side_to_move == Color::Black {
            // unmirror perspective
            let pieces: Vec<_> = self
                .pieces
                .iter()
                .map(|(sq, piece)| (sq.mirrored(), piece.mirrored()))
                .collect();
            let board = Board::new(
                &pieces,
                self.side_to_move,
                self.castling_rights.mirrored(),
                self.en_passant_square.map(|sq| sq.mirrored()),
                self.fifty_move_clock,
            )?;
            Ok((board, self.next_move.mirrored(), self.result.mirrored()))
        } else {
            let board = Board::new(
                &self.pieces,
                Color::White,
                self.castling_rights,
                self.en_passant_square,
                self.fifty_move_clock,
            )?;
            Ok((board, self.next_move, self.result))
        }
    }
}

impl EncodeableFixedSize for SingleMoveRecord {
    const SIZE: usize = SINGLE_MOVE_RECORD_SIZE;
}

/// Training data record format, without the evaluation:
/// 32 bytes position data + en passant: 1-6 white pieces, 7-12 black pieces, 13 en passant square
/// 1 byte (1b side to move + 7b fifty_move_clock)
/// 1 byte (4b castling rights + 2b repetition flags + 2b result)
/// 2 bytes next move, storing its move code (13 bits used)
/// Total: 36 bytes.
impl Encodeable for SingleMoveRecord {
    const MAX_SIZE: usize = Self::SIZE;

    fn encode(&self, bytes: &mut [u8]) -> Option<usize> {
        if bytes.len() < Self::SIZE {
            return None;
        }
        bytes[..Self::SIZE].fill(0);
        for &(square, piece) in &self.pieces {
            let index = square.index();
            let value = piece_value(piece);
            if index % 2 == 0 {
                bytes[index / 2] |= value;
            } else {
                bytes[index / 2] |= value << 4;
            }
        }
        if let Some(en_passant_square) = self.en_passant_square {
            let en_passant_index = en_passant_square.index();
            if en_passant_index % 2 == 1 {
                bytes[en_passant_index / 2] |= 13 << 4;
            } else {
                bytes[en_passant_index / 2] |= 13;
            }
        }
        let result = match self.result {
            GameResult::WhiteWin => 0u8,
            GameResult::Draw => 1u8,
            GameResult::BlackWin => 2u8,
        };
        let castling_rights = self.castling_rights.bits();
        bytes[32] = (self.side_to_move as u8) << 7 | (self.fifty_move_clock as u8);
        bytes[33] = castling_rights << 4 | self.repetition_count.min(3) << 2 | result;
        bytes[34..36].copy_from_slice(&(encode_move(self.next_move) as u16).to_le_bytes());
        Some(Self::SIZE)
    }

    fn decode(bytes: &[u8]) -> Result<(Self, usize), DecodeError> {
        if bytes.len() < Self::SIZE {
            return Err(DecodeError::UnexpectedEndOfBytes);
        }
        let mut pieces = Vec::new();
        let mut en_passant_square = None;
        for i in 0..32 {
            for (offset, value) in [(0, bytes[i] & 0x0F), (1, bytes[i] >> 4)] {
                let square = Square::from_index_unchecked(i * 2 + offset);
                if value == 13 {
                    en_passant_square = Some(square);
                } else if value != 0 {
                    pieces.push((square, from_piece_value(value)?));
                }
            }
        }
        let side_to_move = if bytes[32] >> 7 == 0 {
            Color::White
        } else {
            Color::Black
        };
        let fifty_move_clock = bytes[32] & 0x7F;
        let castling_rights = CastlingRights::from_bits(bytes[33] >> 4);
        let repetition_count = (bytes[33] >> 2) & 0b11;
        let result = match bytes[33] & 0b11 {
            0 => GameResult::WhiteWin,
            1 => GameResult::Draw,
            2 => GameResult::BlackWin,
            result => {
                return Err(DecodeError::InvalidField {
                    field: "result",
                    message: format!("Invalid result value: {}", result),
                });
            }
        };
        let next_move = decode_move(u16::from_le_bytes([bytes[34], bytes[35]]) as usize)?;
        Ok((
            Self {
                pieces,
                side_to_move,
                castling_rights,
                en_passant_square,
                fifty_move_clock,
                repetition_count,
                result,
                next_move,
            },
            Self::SIZE,
        ))
    }
}

pub struct SingleMoveEvalRecord {
    pub record: SingleMoveRecord,
    pub eval: u8,
}

impl SingleMoveEvalRecord {
    pub fn from_board(board: &Board, next_move: Move, result: GameResult, eval: Eval) -> Self {
        Self {
            record: SingleMoveRecord::from_board(board, next_move, result),
            eval: match board.side_to_move() {
                Color::White => match eval {
                    Eval::Cp(cp) => encode_eval(cp),
                    Eval::Mate(n) => {
                        if n < 0 {
                            0
                        } else {
                            255
                        }
                    }
                },
                Color::Black => match eval {
                    Eval::Cp(cp) => encode_eval(-cp),
                    Eval::Mate(n) => {
                        if n > 0 {
                            0
                        } else {
                            255
                        }
                    }
                },
            },
        }
    }

    pub fn to_board(
        &self,
        unnormalize: bool,
    ) -> Result<(Board, Move, GameResult, f32), BoardError> {
        let (board, next_move, result) = self.record.to_board(unnormalize)?;
        let eval = if unnormalize && self.record.side_to_move == Color::Black {
            -decode_eval(self.eval)
        } else {
            decode_eval(self.eval)
        };
        Ok((board, next_move, result, eval))
    }
}

impl EncodeableFixedSize for SingleMoveEvalRecord {
    const SIZE: usize = SINGLE_MOVE_EVAL_RECORD_SIZE;
}

/// Training data record format, without the evaluation:
/// 32 bytes position data + en passant: 1-6 white pieces, 7-12 black pieces, 13 en passant square
/// 1 byte (1b side to move + 7b fifty_move_clock)
/// 1 byte (4b castling rights + 2b repetition flags + 2b result)
/// 2 bytes next move, storing its move code (13 bits used)
/// 1 byte evaluation (encoded as u8)
/// Total: 37 bytes.
impl Encodeable for SingleMoveEvalRecord {
    const MAX_SIZE: usize = Self::SIZE;

    fn encode(&self, buffer: &mut [u8]) -> Option<usize> {
        if buffer.len() < Self::SIZE {
            return None;
        }
        self.record.encode(buffer)?;
        buffer[Self::SIZE - 1] = self.eval;
        Some(Self::SIZE)
    }

    fn decode(buffer: &[u8]) -> Result<(Self, usize), DecodeError> {
        if buffer.len() < Self::SIZE {
            return Err(DecodeError::UnexpectedEndOfBytes);
        }
        let record = SingleMoveRecord::decode(&buffer[..Self::SIZE - 1])?.0;
        let eval = buffer[Self::SIZE - 1];
        Ok((Self { record, eval }, Self::SIZE))
    }
}

/// Returns the numeric value assigned to a piece
const fn piece_value(piece: Piece) -> u8 {
    piece.color as u8 * 6u8 + piece.piece_type as u8 + 1
}

/// Reconstructs a `Piece` from its numeric value
fn from_piece_value(value: u8) -> Result<Piece, DecodeError> {
    if !(1..=12).contains(&value) {
        return Err(DecodeError::InvalidField {
            field: "piece value",
            message: format!("Invalid piece value: {}", value),
        });
    }
    let value = value - 1;
    let color = if (value / 6) != 0 {
        Color::Black
    } else {
        Color::White
    };
    let piece_type = match value % 6 {
        0 => PieceType::Pawn,
        1 => PieceType::Knight,
        2 => PieceType::Bishop,
        3 => PieceType::Rook,
        4 => PieceType::Queen,
        5 => PieceType::King,
        _ => unreachable!(),
    };
    Ok(Piece::new(piece_type, color))
}

/// Packs a move into its move code.
pub fn encode_move(mv: Move) -> usize {
    match mv.promotion() {
        Some(piece_type) if !matches!(piece_type, PieceType::Pawn | PieceType::King) => {
            let piece = match piece_type {
                PieceType::Knight => 0,
                PieceType::Bishop => 1,
                PieceType::Rook => 2,
                PieceType::Queen => 3,
                // Not reachable: Move rejects pawn/king promotions.
                PieceType::Pawn | PieceType::King => 4,
            };
            N_REGULAR_MOVE_CODES
                + (mv.source().file() as usize * 8 + mv.dest().file() as usize) * 4
                + piece
        }
        _ => mv.source().index() * 64 + mv.dest().index(),
    }
}

/// Rebuilds a move from its move code.
pub fn decode_move(index: usize) -> Result<Move, DecodeError> {
    if index >= N_MOVE_CODES {
        return Err(DecodeError::InvalidField {
            field: "move index",
            message: format!("Move index out of range: {}", index),
        });
    }

    if index < N_REGULAR_MOVE_CODES {
        // The range check above guarantees both indices are in 0..64.
        let source = Square::from_index_unchecked(index / 64);
        let dest = Square::from_index_unchecked(index % 64);
        return Ok(Move::new(source, dest, None));
    }

    let promotion = index - N_REGULAR_MOVE_CODES;
    let piece = match promotion % 4 {
        0 => PieceType::Knight,
        1 => PieceType::Bishop,
        2 => PieceType::Rook,
        _ => PieceType::Queen,
    };
    // The promotion space is 8 * 8 * 4, so both coordinates are in 0..8.
    let source = Square::new_unchecked(6, (promotion / 4 / 8) as u8);
    let dest = Square::new_unchecked(7, (promotion / 4 % 8) as u8);
    Ok(Move::new(source, dest, Some(piece)))
}

/// Converts a centipawn evaluation to a win probability in the range 0..255.
fn encode_eval(cp: i32) -> u8 {
    (1.0 / (1.0 + (-0.00368208 * (cp as f64)).exp()) * 255.0).round() as u8
}

/// Converts a win probability in the range 0..255 back to a centipawn evaluation.
fn decode_eval(value: u8) -> f32 {
    -(1.0 / (value as f32 / 255.0).clamp(1e-6, 1.0 - 1e-6) - 1.0).ln() / 0.00368208
}

#[cfg(test)]
mod tests {
    use super::*;

    fn record(repetition_count: u8, rights: u8) -> SingleMoveRecord {
        SingleMoveRecord {
            pieces: vec![],
            castling_rights: CastlingRights::from_bits(rights),
            en_passant_square: None,
            side_to_move: Color::White,
            fifty_move_clock: 0,
            repetition_count,
            next_move: Move::new(
                Square::from_index_unchecked(0),
                Square::from_index_unchecked(1),
                None,
            ),
            result: GameResult::Draw,
        }
    }

    /// The repetition field is two bits wide, so a larger value must not bleed
    /// into the castling-rights nibble above it.
    #[test]
    fn repetition_count_never_corrupts_castling_rights() {
        for repetition_count in 0u8..=u8::MAX {
            for rights in 0u8..16 {
                let mut bytes = [0u8; SINGLE_MOVE_RECORD_SIZE];
                record(repetition_count, rights)
                    .encode(&mut bytes)
                    .expect("the buffer is exactly one record wide");
                let (decoded, _) =
                    SingleMoveRecord::decode(&bytes).expect("a just-encoded record must decode");

                assert_eq!(
                    decoded.castling_rights.bits(),
                    rights,
                    "rights {rights:04b} must survive repetition_count {repetition_count}"
                );
                assert!(
                    decoded.repetition_count <= 3,
                    "the field is two bits: got {}",
                    decoded.repetition_count
                );
            }
        }
    }
}
