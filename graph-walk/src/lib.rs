//! 可暂停推进的图遍历器，只依赖底层图能力。
pub mod async_walker;
pub mod walker;

pub use async_walker::{AsyncBfs, AsyncDfs, AsyncWalker};
pub use walker::{Bfs, Dfs, Walker, WalkerIter};
