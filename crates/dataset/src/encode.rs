use chess_again_core::{
    Board, BoardError, CastlingRights, Color, GameResult, Move, Piece, PieceType, Square,
};

pub const RECORD_RSM_SIZE: usize = 36;
pub const RECORD_ERSM_SIZE: usize = 37;

/// Number of from/to move codes: one per `source * 64 + dest` pair.
pub const N_QUIET_MOVE_CODES: usize = 64 * 64;
/// Number of promotion move codes: one per promotion cell and piece.
pub const N_PROMOTION_MOVE_CODES: usize = 8 * 8 * 4;
/// Total number of move codes a record can store.
pub const N_MOVE_CODES: usize = N_QUIET_MOVE_CODES + N_PROMOTION_MOVE_CODES;

/// Why a record's bytes could not be read as a well-formed position.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BytesError {
    /// A packed field held a value with no meaning in the format.
    InvalidField { field: &'static str, value: u8 },
    /// The record's move does not fit the move code space.
    MoveIndexOutOfRange { index: usize },
}

impl std::fmt::Display for BytesError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::InvalidField { field, value } => {
                write!(f, "invalid {field}: {value}")
            }
            Self::MoveIndexOutOfRange { index } => {
                write!(f, "move code out of range: {index}")
            }
        }
    }
}

impl std::error::Error for BytesError {}

/// Why a record could not be turned back into a position.
#[derive(Debug, Clone)]
pub enum RecordError {
    /// The record is malformed at the byte level.
    Bytes(BytesError),
    /// The bytes are well-formed but do not describe a legal position.
    IllegalPosition(BoardError),
    /// The record decoded, but not with the orientation the format promises.
    NotNormalized,
}

impl std::fmt::Display for RecordError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Bytes(error) => error.fmt(f),
            Self::IllegalPosition(error) => write!(f, "illegal position: {error}"),
            Self::NotNormalized => write!(f, "decoded board does not have White to move"),
        }
    }
}

impl std::error::Error for RecordError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Bytes(error) => Some(error),
            Self::IllegalPosition(error) => Some(error),
            _ => None,
        }
    }
}

impl From<BytesError> for RecordError {
    fn from(error: BytesError) -> Self {
        Self::Bytes(error)
    }
}

impl From<BoardError> for RecordError {
    fn from(error: BoardError) -> Self {
        Self::IllegalPosition(error)
    }
}

/// A type that can be decoded from a string of bytes.
pub trait Decodeable: Sized {
    /// Maximum number of bytes the type occupies when encoded.
    const MAX_SIZE: usize;

    /// Reads up to `max` values of this type from the beginning of the given byte slice,
    /// returning a vector of the values and the number of bytes read.
    fn read_from_bytes(bytes: &[u8], max: usize) -> Result<(Vec<Self>, usize), String>;
}

/// A type that can be decoded from a fixed-size byte array.
pub trait DecodeableFixedSize: Sized {
    /// Number of bytes the type occupies when encoded.
    const SIZE: usize;

    /// Decodes a value from the first [`Self::SIZE`] bytes of `bytes`.
    fn from_bytes(bytes: &[u8]) -> Self;

    /// Fully decodes the record and checks the invariants a valid record must
    /// hold, returning the first violation.
    fn validate(&self) -> Result<(), RecordError>;
}

impl<T: DecodeableFixedSize> Decodeable for T {
    const MAX_SIZE: usize = T::SIZE;

    fn read_from_bytes(bytes: &[u8], max: usize) -> Result<(Vec<Self>, usize), String> {
        let n = max.min(bytes.len() / T::SIZE);
        Ok((
            bytes
                .chunks_exact(T::SIZE)
                .take(n)
                .map(T::from_bytes)
                .collect(),
            T::SIZE * n,
        ))
    }
}

/// Training data record format, without the evaluation:
/// 32 bytes position data + en passant
/// 1 byte (1b side to move + 7b fifty_move_clock)
/// 1 byte (4b castling rights + 2b repetition flags + 2b result)
/// 2 bytes next move, storing its move code (13 bits used)
/// Total: 36 bytes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RecordRSM {
    pub bytes: [u8; RECORD_RSM_SIZE],
}

impl RecordRSM {
    // encodes the position, forcing the side to move to be at the bottom
    pub fn encode(
        pieces: &[(Square, Piece)],
        side_to_move: Color,
        castling_rights: CastlingRights,
        en_passant_square: Option<Square>,
        fifty_move_clock: u8,
        repetition_count: u32,
        next_move: Move,
        result: GameResult,
    ) -> Self {
        let mut bytes = [0u8; RECORD_RSM_SIZE];
        let repetition = repetition_count.clamp(2, 3) as u8;

        if side_to_move == Color::Black {
            for &(square, piece) in pieces {
                let index = square.mirrored().index();
                let value = piece_value(piece, true);
                if index % 2 == 0 {
                    bytes[index / 2] |= value;
                } else {
                    bytes[index / 2] |= value << 4;
                }
            }
            if let Some(en_passant_square) = en_passant_square {
                let en_passant_index = en_passant_square.mirrored().index();
                if en_passant_index % 2 == 1 {
                    bytes[en_passant_index / 2] |= 13 << 4;
                } else {
                    bytes[en_passant_index / 2] |= 13;
                }
            }
            // Results are always stored relative to the side to move
            // (0 = win, 1 = draw, 2 = loss) so records stay color symmetric.
            let result = match result {
                GameResult::BlackWin => 0u8,
                GameResult::Draw => 1u8,
                GameResult::WhiteWin => 2u8,
            };
            let castling_rights = castling_rights.mirrored().bits();
            bytes[32] = (side_to_move as u8) << 7 | (fifty_move_clock as u8);
            bytes[33] = castling_rights << 4 | repetition << 2 | result;
            bytes[34..36]
                .copy_from_slice(&(encode_move(next_move.mirrored()) as u16).to_le_bytes());
            Self { bytes }
        } else {
            for &(square, piece) in pieces {
                let index = square.index();
                let value = piece_value(piece, false);
                if index % 2 == 0 {
                    bytes[index / 2] |= value;
                } else {
                    bytes[index / 2] |= value << 4;
                }
            }
            if let Some(en_passant_square) = en_passant_square {
                let en_passant_index = en_passant_square.index();
                if en_passant_index % 2 == 1 {
                    bytes[en_passant_index / 2] |= 13 << 4;
                } else {
                    bytes[en_passant_index / 2] |= 13;
                }
            }
            let result = match result {
                GameResult::WhiteWin => 0u8,
                GameResult::Draw => 1u8,
                GameResult::BlackWin => 2u8,
            };
            let castling_rights = castling_rights.bits();
            bytes[32] = (side_to_move as u8) << 7 | (fifty_move_clock as u8);
            bytes[33] = castling_rights << 4 | repetition << 2 | result;
            bytes[34..36].copy_from_slice(&(encode_move(next_move) as u16).to_le_bytes());
            Self { bytes }
        }
    }

    /// Decodes the record unnormalized: the side to move is restored.
    pub fn decode(&self) -> Result<RecordRSMDecodeResult, BytesError> {
        self._decode(true)
    }

    pub fn from_board(board: &Board, next_move: Move, result: GameResult) -> Self {
        let pieces = board.pieces();
        Self::encode(
            &pieces,
            board.side_to_move(),
            board.castling_rights(),
            board.en_passant_square(),
            board.fifty_move_clock(),
            board.repetition_count(),
            next_move,
            result,
        )
    }

    pub fn to_board(&self) -> Result<(Board, Move, GameResult), RecordError> {
        let decoded = self.decode()?;
        Ok((
            Board::new(
                &decoded.pieces,
                decoded.side_to_move,
                decoded.castling_rights,
                decoded.en_passant_square,
                decoded.fifty_move_clock,
            )?,
            decoded.next_move,
            decoded.result,
        ))
    }

    // decodes the position, while keeping it normalized (white is to move)
    pub fn to_board_force_white(&self) -> Result<(Board, Color, Move, GameResult), RecordError> {
        let decoded = self._decode(false)?;
        Ok((
            Board::new(
                &decoded.pieces,
                // The pieces and castling rights are stored in the normalized
                // frame, so the decoded position has White to move regardless
                // of the stored color. `side_to_move` below still reports the
                // stored color so callers can un-normalize.
                Color::White,
                decoded.castling_rights,
                decoded.en_passant_square,
                decoded.fifty_move_clock,
            )?,
            decoded.side_to_move,
            decoded.next_move,
            decoded.result,
        ))
    }

    fn _decode(&self, unnormalize: bool) -> Result<RecordRSMDecodeResult, BytesError> {
        let bytes = self.bytes;
        let side_to_move = if bytes[32] >> 7 == 1 {
            Color::Black
        } else {
            Color::White
        };

        if unnormalize && side_to_move == Color::Black {
            // Flip the perspective of the board to normalize it to White's turn
            let mut pieces = Vec::new();
            let mut en_passant_square = None;
            for i in 0..32 {
                for (offset, value) in [(0, bytes[i] & 0x0F), (1, bytes[i] >> 4)] {
                    let square = Square::from_index((i * 2 + offset) as u8)
                        .expect("guaranteed valid square")
                        .mirrored();
                    if value == 13 {
                        en_passant_square = Some(square);
                    } else if value != 0 {
                        pieces.push((square, from_piece_value(value, true)?));
                    }
                }
            }
            let fifty_move_clock = (bytes[32] & 0x7F) as u32;
            let castling_rights = CastlingRights::from_bits(bytes[33] >> 4).mirrored();
            let repetition_count = (bytes[33] >> 2) & 0b11;
            let result = match bytes[33] & 0b11 {
                0 => GameResult::BlackWin,
                1 => GameResult::Draw,
                2 => GameResult::WhiteWin,
                result => {
                    return Err(BytesError::InvalidField {
                        field: "result",
                        value: result,
                    });
                }
            };
            let next_move =
                decode_move(u16::from_le_bytes([bytes[34], bytes[35]]) as usize)?.mirrored();
            Ok(RecordRSMDecodeResult {
                pieces,
                side_to_move,
                castling_rights,
                en_passant_square,
                fifty_move_clock: fifty_move_clock as u8,
                repetition_count: repetition_count as u32,
                next_move,
                result,
            })
        } else {
            // No need to flip the perspective
            let mut pieces = Vec::new();
            let mut en_passant_square = None;
            for i in 0..32 {
                for (offset, value) in [(0, bytes[i] & 0x0F), (1, bytes[i] >> 4)] {
                    let square = Square::from_index((i * 2 + offset) as u8)
                        .expect("guaranteed valid square");
                    if value == 13 {
                        en_passant_square = Some(square);
                    } else if value != 0 {
                        pieces.push((square, from_piece_value(value, false)?));
                    }
                }
            }
            let fifty_move_clock = (bytes[32] & 0x7F) as u32;
            let castling_rights = CastlingRights::from_bits(bytes[33] >> 4);
            let repetition_count = (bytes[33] >> 2) & 0b11;
            let result = match bytes[33] & 0b11 {
                0 => GameResult::WhiteWin,
                1 => GameResult::Draw,
                2 => GameResult::BlackWin,
                result => {
                    return Err(BytesError::InvalidField {
                        field: "result",
                        value: result,
                    });
                }
            };
            let next_move = decode_move(u16::from_le_bytes([bytes[34], bytes[35]]) as usize)?;
            Ok(RecordRSMDecodeResult {
                pieces,
                side_to_move,
                castling_rights,
                en_passant_square,
                fifty_move_clock: fifty_move_clock as u8,
                repetition_count: repetition_count as u32,
                next_move,
                result,
            })
        }
    }
}

impl DecodeableFixedSize for RecordRSM {
    const SIZE: usize = RECORD_RSM_SIZE;

    fn from_bytes(bytes: &[u8]) -> Self {
        let mut record = [0u8; RECORD_RSM_SIZE];
        record.copy_from_slice(&bytes[..RECORD_RSM_SIZE]);
        Self { bytes: record }
    }

    fn validate(&self) -> Result<(), RecordError> {
        // Full decode: every field must survive the round trip.
        self.decode()?;
        // And the record must decode to a position with White to move, which
        // is the normalization the encoder promises.
        let (board, ..) = self.to_board_force_white()?;
        if board.side_to_move() != Color::White {
            return Err(RecordError::NotNormalized);
        }
        Ok(())
    }
}

pub struct RecordRSMDecodeResult {
    pub pieces: Vec<(Square, Piece)>,
    pub side_to_move: Color,
    pub castling_rights: CastlingRights,
    pub en_passant_square: Option<Square>,
    pub fifty_move_clock: u8,
    pub repetition_count: u32,
    pub next_move: Move,
    pub result: GameResult,
}

/// Training data record format: a [`RecordRSM`] followed by the evaluation.
/// 36 bytes of position data and next move
/// 1 byte stockfish eval
/// Total: 37 bytes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RecordERSM {
    pub bytes: [u8; RECORD_ERSM_SIZE],
}

impl RecordERSM {
    // encodes the position, forcing the side to move to be at the bottom
    pub fn encode(
        pieces: &[(Square, Piece)],
        side_to_move: Color,
        castling_rights: CastlingRights,
        en_passant_square: Option<Square>,
        fifty_move_clock: u8,
        repetition_count: u32,
        next_move: Move,
        eval: f32,
        result: GameResult,
    ) -> Self {
        let rsm = RecordRSM::encode(
            pieces,
            side_to_move,
            castling_rights,
            en_passant_square,
            fifty_move_clock,
            repetition_count,
            next_move,
            result,
        );
        let eval = if side_to_move == Color::Black {
            encode_eval(-eval)
        } else {
            encode_eval(eval)
        };

        let mut bytes = [0u8; RECORD_ERSM_SIZE];
        bytes[..RECORD_RSM_SIZE].copy_from_slice(&rsm.bytes);
        bytes[RECORD_RSM_SIZE] = eval;
        Self { bytes }
    }

    /// The record without its evaluation.
    pub fn rsm(&self) -> RecordRSM {
        let mut bytes = [0u8; RECORD_RSM_SIZE];
        bytes.copy_from_slice(&self.bytes[..RECORD_RSM_SIZE]);
        RecordRSM { bytes }
    }

    /// Decodes the record unnormalized: the side to move is restored.
    pub fn decode(&self) -> Result<RecordERSMDecodeResult, BytesError> {
        self._decode(true)
    }

    pub fn from_board(board: &Board, next_move: Move, eval: f32, result: GameResult) -> Self {
        let pieces = board.pieces();
        Self::encode(
            &pieces,
            board.side_to_move(),
            board.castling_rights(),
            board.en_passant_square(),
            board.fifty_move_clock(),
            board.repetition_count(),
            next_move,
            eval,
            result,
        )
    }

    pub fn to_board(&self) -> Result<(Board, Move, f32, GameResult), RecordError> {
        let decoded = self.decode()?;
        Ok((
            Board::new(
                &decoded.pieces,
                decoded.side_to_move,
                decoded.castling_rights,
                decoded.en_passant_square,
                decoded.fifty_move_clock,
            )?,
            decoded.next_move,
            decoded.eval,
            decoded.result,
        ))
    }

    // decodes the position, while keeping it normalized (white is to move)
    pub fn to_board_force_white(
        &self,
    ) -> Result<(Board, Color, Move, f32, GameResult), RecordError> {
        let decoded = self._decode(false)?;
        Ok((
            Board::new(
                &decoded.pieces,
                // See RecordRSM::to_board_force_white: the decoded position is
                // always normalized to White to move, while the returned color
                // preserves the stored orientation.
                Color::White,
                decoded.castling_rights,
                decoded.en_passant_square,
                decoded.fifty_move_clock,
            )?,
            decoded.side_to_move,
            decoded.next_move,
            decoded.eval,
            decoded.result,
        ))
    }

    fn _decode(&self, unnormalize: bool) -> Result<RecordERSMDecodeResult, BytesError> {
        let decoded = self.rsm()._decode(unnormalize)?;
        let eval = decode_eval(self.bytes[RECORD_RSM_SIZE]);
        Ok(RecordERSMDecodeResult {
            pieces: decoded.pieces,
            side_to_move: decoded.side_to_move,
            castling_rights: decoded.castling_rights,
            en_passant_square: decoded.en_passant_square,
            fifty_move_clock: decoded.fifty_move_clock,
            repetition_count: decoded.repetition_count,
            next_move: decoded.next_move,
            eval: match decoded.side_to_move {
                Color::Black if unnormalize => -eval,
                _ => eval,
            },
            result: decoded.result,
        })
    }
}

impl DecodeableFixedSize for RecordERSM {
    const SIZE: usize = RECORD_ERSM_SIZE;

    fn from_bytes(bytes: &[u8]) -> Self {
        let mut record = [0u8; RECORD_ERSM_SIZE];
        record.copy_from_slice(&bytes[..RECORD_ERSM_SIZE]);
        Self { bytes: record }
    }

    fn validate(&self) -> Result<(), RecordError> {
        self.decode()?;
        let (board, ..) = self.to_board_force_white()?;
        if board.side_to_move() != Color::White {
            return Err(RecordError::NotNormalized);
        }
        Ok(())
    }
}

pub struct RecordERSMDecodeResult {
    pub pieces: Vec<(Square, Piece)>,
    pub side_to_move: Color,
    pub castling_rights: CastlingRights,
    pub en_passant_square: Option<Square>,
    pub fifty_move_clock: u8,
    pub repetition_count: u32,
    pub next_move: Move,
    pub eval: f32,
    pub result: GameResult,
}

/// Returns the numeric value assigned to a piece, taking into account its color and board flip.
const fn piece_value(piece: Piece, flip: bool) -> u8 {
    let friendly = match (piece.color, flip) {
        (Color::White, false) | (Color::Black, true) => true,
        (Color::Black, false) | (Color::White, true) => false,
    };
    friendly as u8 * 6u8 + piece.piece_type as u8 + 1
}

/// Reconstructs a `Piece` from its numeric value, taking into account its color and board flip.
fn from_piece_value(value: u8, flip: bool) -> Result<Piece, BytesError> {
    if !(1..=12).contains(&value) {
        return Err(BytesError::InvalidField {
            field: "piece value",
            value,
        });
    }
    let value = value - 1;
    let friendly = (value / 6) != 0;
    let piece_type = match value % 6 {
        0 => PieceType::Pawn,
        1 => PieceType::Knight,
        2 => PieceType::Bishop,
        3 => PieceType::Rook,
        4 => PieceType::Queen,
        5 => PieceType::King,
        _ => unreachable!(),
    };
    let color = match (friendly, flip) {
        (true, false) | (false, true) => Color::White,
        (false, false) | (true, true) => Color::Black,
    };
    Ok(Piece::new(piece_type, color))
}

/// Converts a centipawn evaluation to a win probability in the range 0..255.
fn encode_eval(cp: f32) -> u8 {
    (1.0 / (1.0 + (-0.00368208 * cp).exp()) * 255.0).round() as u8
}

/// Converts a win probability in the range 0..255 back to a centipawn evaluation.
fn decode_eval(value: u8) -> f32 {
    -(1.0 / (value as f32 / 255.0).clamp(1e-6, 1.0 - 1e-6) - 1.0).ln() / 0.00368208
}

/// Packs a move into its move code.
pub fn encode_move(mv: Move) -> usize {
    match mv.promotion() {
        None => mv.source().index() * 64 + mv.dest().index(),
        Some(piece_type) => {
            let piece = match piece_type {
                PieceType::Knight => 0,
                PieceType::Bishop => 1,
                PieceType::Rook => 2,
                PieceType::Queen => 3,
                // Not reachable: Move rejects pawn/king promotions.
                PieceType::Pawn | PieceType::King => 4,
            };
            N_QUIET_MOVE_CODES
                + (mv.source().file() as usize * 8 + mv.dest().file() as usize) * 4
                + piece
        }
    }
}

/// Rebuilds a move from its move code.
pub fn decode_move(index: usize) -> Result<Move, BytesError> {
    if index >= N_MOVE_CODES {
        return Err(BytesError::MoveIndexOutOfRange { index });
    }

    if index < N_QUIET_MOVE_CODES {
        // The range check above guarantees both indices are in 0..64.
        let source = Square::from_index_unchecked(index / 64);
        let dest = Square::from_index_unchecked(index % 64);
        return Ok(Move::new(source, dest, None));
    }

    let promotion = index - N_QUIET_MOVE_CODES;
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

#[cfg(test)]
mod tests {
    use super::*;
    use chess_again_core::Move;

    #[test]
    fn round_trips_black_to_move_record() {
        let board = Board::from_fen("rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1")
            .expect("test position should be valid");
        let mv = Move::from_san("e5", &board).expect("e5 should be legal");
        let record = RecordERSM::from_board(&board, mv.into(), 42.0, GameResult::WhiteWin);

        let (decoded_board, decoded_move, eval, result) =
            record.to_board().expect("record should decode");

        assert_eq!(decoded_board.to_fen(), board.to_fen());
        assert_eq!(decoded_move, Move::from(mv));
        assert_eq!(result, GameResult::WhiteWin);
        assert!((eval - 42.0).abs() < 5.0);
    }

    #[test]
    fn decodes_black_to_move_record_from_white_perspective() {
        let board = Board::from_fen("rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1")
            .expect("test position should be valid");
        let mv = Move::from_san("e5", &board).expect("e5 should be legal");
        let record = RecordERSM::from_board(&board, mv.into(), 42.0, GameResult::WhiteWin);

        let (decoded_board, side_to_move, decoded_move, white_view_eval, white_view_result) =
            record
                .to_board_force_white()
                .expect("record should decode normalized");

        assert_eq!(side_to_move, Color::Black);
        assert_eq!(
            decoded_board.to_fen(),
            "rnbqkbnr/pppp1ppp/8/4p3/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"
        );
        assert_eq!(decoded_move.mirrored(), Move::from(mv));
        assert!((white_view_eval + 42.0).abs() < 5.0);
        assert_eq!(white_view_result, GameResult::BlackWin);
    }

    #[test]
    fn repetition_count_does_not_overflow_into_castling_rights() {
        let mut board = Board::starting();
        for san in ["e4", "e5", "Ke2", "Ke7", "Ke1", "Ke8", "Nf3"] {
            let mv = Move::from_san(san, &board).expect("setup move should be legal");
            board.make_move_unchecked(mv);
        }
        for san in ["Nf6", "Ng1", "Ng8", "Nf3", "Nf6", "Ng1", "Ng8", "Nf3"] {
            let mv = Move::from_san(san, &board).expect("repetition move should be legal");
            board.make_move_unchecked(mv);
        }

        assert_eq!(board.side_to_move(), Color::Black);
        assert_eq!(board.castling_rights().bits(), 0);
        assert_eq!(board.repetition_count(), 3);

        // Complete one more loop to reach four occurrences of the same
        // black-to-move position; the record only has room for two bits.
        for san in ["Nf6", "Ng1", "Ng8", "Nf3"] {
            let mv = Move::from_san(san, &board).expect("repetition move should be legal");
            board.make_move_unchecked(mv);
        }
        assert_eq!(board.side_to_move(), Color::Black);
        assert_eq!(board.castling_rights().bits(), 0);
        assert_eq!(board.repetition_count(), 4);

        let target = Move::from_san("Nf6", &board).expect("target move should be legal");
        let record = RecordERSM::from_board(&board, target.into(), 0.0, GameResult::Draw);

        assert_eq!(record.bytes[33] >> 4, 0);
        assert_eq!((record.bytes[33] >> 2) & 0b11, 0b11);
        record.decode().expect("decoder should accept record");
        record
            .to_board_force_white()
            .expect("decoder should accept record");
    }

    #[test]
    fn every_legal_non_promotion_and_promotion_move_round_trips() {
        // Sweep real positions, including pawns about to promote, and check
        // that every legal move survives encode -> decode (in the normalized
        // frame) and that no two legal moves in a position share an index.
        let fens = [
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
            "4k3/7P/8/8/8/8/8/4K3 w - - 0 1",
            "4k3/8/8/8/8/8/7p/4K3 b - - 0 1",
            "8/PPPk4/8/8/8/8/4Kppp/8 w - - 0 1",
            "rnbqkbnr/ppppPppp/8/8/8/8/PPPP1PPP/RNBQKBNR w KQkq - 0 1",
        ];
        for fen in fens {
            let board = Board::from_fen(fen).expect("test position should be valid");
            let flip = board.side_to_move() == Color::Black;
            let mut seen = Vec::new();
            for mv in board.legal_moves() {
                // Sharing one index is only valid inside the normalized frame,
                // so normalize before encoding - exactly what record encoding
                // does - and expect decode to hand back that same move.
                let mv = Move::from(mv);
                let mv = if flip { mv.mirrored() } else { mv };
                let index = encode_move(mv);
                assert!(
                    index < N_MOVE_CODES,
                    "{fen}: {} index {index} in range",
                    mv.to_string()
                );
                assert!(
                    !seen.contains(&index),
                    "{fen}: move code {index} is not unique"
                );
                seen.push(index);
                assert_eq!(
                    decode_move(index).expect("index should decode"),
                    mv,
                    "{fen}: {} should round trip",
                    mv.to_string()
                );
            }
            assert!(!seen.is_empty(), "{fen} should have legal moves");
        }
    }

    #[test]
    fn rejects_move_indices_out_of_range() {
        assert_eq!(N_QUIET_MOVE_CODES, 4096);
        assert_eq!(N_PROMOTION_MOVE_CODES, 256);
        assert_eq!(N_MOVE_CODES, 4352);
        assert_eq!(
            decode_move(N_MOVE_CODES).unwrap_err(),
            BytesError::MoveIndexOutOfRange {
                index: N_MOVE_CODES
            }
        );
        assert_eq!(
            decode_move(usize::MAX).unwrap_err(),
            BytesError::MoveIndexOutOfRange { index: usize::MAX }
        );
    }

    #[test]
    fn from_bytes_reads_the_record_layout() {
        let board = Board::starting();
        let mv = Move::from_san("e4", &board).expect("e4 should be legal");
        let record = RecordERSM::from_board(&board, mv.into(), 25.0, GameResult::Draw);

        let decoded = RecordERSM::from_bytes(&record.bytes);
        assert_eq!(decoded, record);
        assert_eq!(RecordERSM::SIZE, RECORD_ERSM_SIZE);
        decoded.decode().expect("record should decode");
    }

    #[test]
    fn rsm_is_the_ersm_prefix_without_eval() {
        let board = Board::from_fen("rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1")
            .expect("test position should be valid");
        let mv = Move::from_san("e5", &board).expect("e5 should be legal");
        let uci = Move::from(mv);

        let rsm = RecordRSM::from_board(&board, uci, GameResult::WhiteWin);
        let ersm = RecordERSM::from_board(&board, uci, 42.0, GameResult::WhiteWin);

        // The eval is appended, so the first 36 bytes are identical.
        assert_eq!(&ersm.bytes[..RECORD_RSM_SIZE], &rsm.bytes[..]);
        assert_eq!(ersm.rsm(), rsm);

        // Both decode to the same position, move and result.
        let (rsm_board, rsm_move, rsm_result) = rsm.to_board().expect("rsm should decode");
        let (ersm_board, ersm_move, _, ersm_result) = ersm.to_board().expect("ersm should decode");
        assert_eq!(rsm_board.to_fen(), ersm_board.to_fen());
        assert_eq!(rsm_move, ersm_move);
        assert_eq!(rsm_result, ersm_result);

        let (rsm_norm, _, _, _) = rsm.to_board_force_white().expect("rsm should decode");
        let (ersm_norm, _, _, _, _) = ersm.to_board_force_white().expect("ersm should decode");
        assert_eq!(rsm_norm.to_fen(), ersm_norm.to_fen());
    }

    #[test]
    fn rsm_sizes_match_their_layouts() {
        assert_eq!(RecordRSM::SIZE, RECORD_RSM_SIZE);
        assert_eq!(RecordERSM::SIZE, RECORD_ERSM_SIZE);
        assert_eq!(RECORD_RSM_SIZE + 1, RECORD_ERSM_SIZE);
    }

    #[test]
    fn records_store_the_move_code() {
        let board = Board::from_fen("4k3/7P/8/8/8/8/8/4K3 w - - 0 1")
            .expect("test position should be valid");
        let mv = Move::from_san("h8=Q", &board).expect("h8=Q should be legal");
        let uci = Move::from(mv);
        let record = RecordERSM::from_board(&board, uci, 0.0, GameResult::Draw);

        // The move lives at the end of the RSM prefix, not the end of the
        // full record, because eval was moved to the last byte.
        let stored = u16::from_le_bytes([record.bytes[34], record.bytes[35]]) as usize;
        assert_eq!(stored, encode_move(uci));
        assert_eq!(record.to_board().expect("record should decode").1, uci);
    }
}
