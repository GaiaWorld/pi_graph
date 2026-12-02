//! 有向图存储：SparseGraph、DenseGraph 和固定拓扑的 GridGraph。
//! SparseGraph/DenseGraph 支持自环和平行边；GridGraph 提供四/八方向方格与六方向六边形。
//! SparseGraph 使用代际键，DenseGraph 使用带代际的位置 ID；ID 仅属于创建它的图。
//! 普通分配失败沿用 Rust 容器行为；不捕获业务权重 Drop/查询闭包的 panic。
//!
//! ```
//! use graph_storage::SparseGraph;
//! use graph_core::{GraphInsert, Visitable};
//! use graph_query::{Bfs, Walker};
//!
//! let mut graph = SparseGraph::<&str, i32>::new();
//! let a = graph.insert_node("a")?;
//! let b = graph.insert_node("b")?;
//! graph.insert_edge(a, b, 1)?;
//! let order: Vec<_> = Bfs::with_visit_map(&graph, a, graph.visit_map())
//!     .iter(&graph).collect();
//! assert_eq!(order, vec![a, b]);
//! # Ok::<(), graph_storage::GraphError>(())
//! ```

#[macro_use]
mod common;
pub mod async_read;
mod batch;
pub use async_read::{SparseAsyncEdges, SparseAsyncMatches, SparseAsyncNeighbors, SparseAsyncRead};
pub mod dense;
pub mod grid;
pub mod port_graph;
pub mod sparse;
pub mod sparse_adjacent;
pub use sparse_adjacent::SparseAdjacentMatches;
mod sparse_identity;

pub use common::{GraphError, SlotVisitMap, VecVisitMap};
pub use dense::{DenseEdgeId, DenseGraph, DenseNodeId, DenseOrderError};
pub use grid::{
    Bidirectional, BorderId, EdgeMode, GridBuildError, GridCoord, GridGraph, GridIter, GridLink,
    GridMatches, GridTopology, Hex6, HexDir6, Shared, Square4, Square8, SquareDir4, SquareDir8,
};
pub use port_graph::{NodePortsView, PortEdge, PortEdgeView, PortGraph, PortGraphError};
pub use sparse::{SparseEdgeId, SparseGraph, SparseNodeId, SparseOrderError};
