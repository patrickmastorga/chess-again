mod dataloader;
mod encode;
pub mod parse;

pub use self::dataloader::{Dataloader, DataloaderIter, LoaderError};
pub use self::encode::{
    DecodeError, Encodeable, EncodeableFixedSize, N_MOVE_CODES, N_PROMOTION_MOVE_CODES,
    N_REGULAR_MOVE_CODES, SINGLE_MOVE_EVAL_RECORD_SIZE, SINGLE_MOVE_RECORD_SIZE,
    SingleMoveEvalRecord, SingleMoveRecord, Sliceable, decode_move, encode_move,
};
