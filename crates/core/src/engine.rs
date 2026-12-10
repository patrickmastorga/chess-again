use crate::board::Move;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Score {
    Cp(i64),   // centipawns, from the engine's point of view
    Mate(i64), // mate in N; negative means the engine is getting mated
}

/// What an engine returns for one completed search.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SearchResult {
    pub best_move: Move,
    pub eval: Option<Score>,
}

/// The minimal surface a playable engine needs.
pub trait Engine {
    /// Starts a search on `fen`. `time` is milliseconds, `None` searches until
    /// stopped. Any previous search is discarded.
    fn start_search_async(&mut self, fen: &str, time: Option<u64>) -> Result<(), String>;

    /// Returns the result if a search has finished since the last call.
    fn poll(&mut self) -> Result<Option<SearchResult>, String>;

    /// Ends the running search, blocking until it is fully over, and returns
    /// its result. `Ok(None)` means no search was running.
    fn stop(&mut self) -> Result<Option<SearchResult>, String>;
}
