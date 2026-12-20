use chess_again_core::{Board, Move};

pub trait Predictor {
    /// Predicts the value and policy for the given board.
    ///
    /// Returns a tuple where the first element is the predicted value (from the perspective of the side to move),
    /// and the second element is a vector of moves with their corresponding predicted logits.
    fn predict(&self, board: &Board) -> (f32, Vec<(Move, f32)>);
}

pub struct MonteCarloTree {
    root: MonteCarloTreeNode,
    children: Vec<MonteCarloTreeChild>,
}

pub struct MonteCarloTreeNode {
    n_visits: u32,
    sum_q: f32,
    first_child: u32,
    n_children: u32,
}

pub struct MonteCarloTreeChild {
    mv: Move,
    logit: f32,
    gumbel: f32,
    node: Option<MonteCarloTreeNode>,
}
