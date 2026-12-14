use crate::board::Move;
use crate::fen::FenError;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Score {
    Cp(i64),   // centipawns, from the engine's point of view
    Mate(i64), // mate in N; negative means the engine is getting mated
}

/// What an engine returns for one completed search.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SearchResult {
    /// The best move found by the engine.
    pub best_move: Move,
    /// The evaluation of the position after the best move.
    pub eval: Option<Score>,
}

#[derive(Debug)]
#[non_exhaustive]
/// Errors that can occur during engine operation.
pub enum EngineError {
    /// The engine was terminated unexpectedly.
    Terminated,
    /// An I/O error occurred while communicating with the engine.
    Io(std::io::Error),
    /// The provided FEN string was invalid.
    InvalidFen(FenError),
}

impl std::fmt::Display for EngineError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            EngineError::Terminated => write!(f, "Engine terminated"),
            EngineError::Io(err) => write!(f, "IO error: {}", err),
            EngineError::InvalidFen(err) => write!(f, "Invalid FEN: {}", err),
        }
    }
}

impl std::error::Error for EngineError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            EngineError::Io(err) => Some(err),
            EngineError::InvalidFen(err) => Some(err),
            _ => None,
        }
    }
}

/// The minimal surface a playable asynchronous engine needs.
pub trait Engine {
    /// Starts a search on `fen`. `time` is milliseconds, `None` searches until
    /// stopped. Any previous search is discarded.
    fn start_search_async(&mut self, fen: &str, time: Option<u64>) -> Result<(), EngineError>;

    /// Returns the result if a search has finished since the last call.
    fn poll(&mut self) -> Result<Option<SearchResult>, EngineError>;

    /// Ends the running search, blocking until it is fully over, and returns
    /// its result. `Ok(None)` means no search was running.
    fn stop(&mut self) -> Result<Option<SearchResult>, EngineError>;
}
