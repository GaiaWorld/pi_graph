//! Higher-Level：Walker、只读 Project 与后端 Search 查询能力。
//! 默认 Walker 不持有图借用；索引优化入口借用图以映射 ID 到位图。
//! Project 在 graph-core 单源声明，这里提供高层使用入口。
//! 能力协议位于低层 crate 不代表消费者必须实现它，也不使 core 反向依赖查询层。
//! 同一 Walker 必须始终用于同一拓扑，起点必须是有效节点。
//! 两次 next 之间可在访问集合的借用约束内修改业务数据；拓扑变更后须重建 Walker。
pub use async_walker::{AsyncBfs, AsyncDfs, AsyncWalker};
pub use graph_core::async_query::{AsyncEdgeSearch, AsyncNodeSearch};
pub use graph_core::query::{EdgeSearch, NodeSearch};
pub use graph_core::Project;
pub use graph_walk::async_walker;
pub mod query_builder;
pub mod search;
pub mod traversal;
pub use query_builder::{query, QueryBuilder, QueryExt};
pub use sources::{all_edges, all_nodes, AllEdges, AllNodes};
pub use sources::{async_all_edges, async_all_nodes, AsyncAllEdges, AsyncAllNodes};
pub use sources::{async_edges_by_id, edges_by_id, AsyncEdgesById, EdgesById};
pub mod traversal_stream;
pub use elements::ProjectionRef;
pub use elements::{
    async_filter_edge, async_filter_node, filter_edge, filter_node, AsyncEdgeReadFilter,
    AsyncNodeReadFilter, EdgeReadFilter, NodeReadFilter,
};
pub use elements::{
    async_project_edge_context, async_project_node_context, project_edge_context,
    project_node_context, AsyncEdgeProjectContext, AsyncNodeProjectContext, EdgeProjectContext,
    NodeProjectContext,
};
pub use elements::{
    async_read_edge_context, async_read_node_context, read_edge_context, read_node_context,
    AsyncEdgeReadContext, AsyncNodeReadContext, EdgeReadContext, NodeReadContext,
};
pub use elements::{await_edge_context, await_node_context, AwaitEdgeContext, AwaitNodeContext};
pub use output::{async_try_values, try_values, AsyncTryValues, TryValues};
pub use output::{async_values, values, AsyncValues, Values};
pub use output::{await_values, AwaitValues};
pub use traversal_stream::{
    await_values_stream, traversal_stream, try_values_stream, values_stream, QueryStream,
};
pub mod traversal_adjacent;
pub use graph_core::adjacent_search::{AdjacentEdgeSearch, AsyncAdjacentEdgeSearch, EdgeDirection};
pub use traversal_adjacent::{
    async_edges, async_edges_with_error, edges, edges_with_error, AdjacentEdges, AsyncAdjacentEdges,
};
pub mod traversal_ext;
pub use traversal_ext::{AsyncTraversalExt, TraversalExt};
pub mod traversal_walk;
pub use sources::{
    async_edges_by_query, async_nodes_by_query, edges_by_query, nodes_by_query,
    AsyncEdgeSearchSource, AsyncNodeSearchSource, EdgeSearchSource, NodeSearchSource,
};
pub use traversal_walk::{async_walk, walk, AsyncWalkSource, WalkSource};
pub mod traversal_write;
pub use traversal_write::{
    async_write_batch, select_and_write, write_batch, AsyncWriteBatch, WriteFailure, WriteReport,
};
pub mod traversal_boxed;
pub use traversal_boxed::{boxed, boxed_async, BoxedAsyncTraversal, BoxedTraversal};
pub mod traversal_probe;
pub use traversal_probe::{async_debug_results, async_probe, debug_results, probe, Probe};
pub mod traversal_terminal;
pub use traversal_terminal::{
    collect, collect_async, first, first_async, fold, fold_async, reduce, reduce_async,
};
pub use traversal_terminal::{collect_into, collect_into_async};
pub use traversal_terminal::{count, count_async, CountError};
pub mod traversal_callback;
pub use traversal_callback::{await_filter_map, try_filter_map, AwaitFilterMap, TryFilterMap};
pub mod traversal_expand;
pub use traversal_expand::{async_expand, expand, Expand};
pub mod traversal_control;
pub use traversal_control::AwaitControlled;
pub use traversal_control::{
    async_control_results, control_results, Controlled, ExpandControl, ResultControl,
};
pub mod traversal_dedup;
pub use traversal_dedup::{async_dedup_by, dedup_by, DedupBy};
pub mod traversal_limit;
pub use traversal_limit::{
    async_seed, async_take, seed, take, traversal_iter, Seed, Take, TraversalIter,
};
pub mod traversal_branch;
pub use traversal_branch::{async_detour, detour, Detour};
pub use traversal_branch::{
    async_flat_map, async_where_exists, async_where_not_exists, flat_map, where_exists,
    where_not_exists, Exists, FlatMap,
};
pub mod traversal_adapt;
pub use traversal_adapt::{
    async_filter_results, async_map_context, async_map_execution_error, filter_results,
    map_context, map_execution_error, ContextMap, ErrorMap, Filter,
};
pub mod traversal_error;
pub mod traversal_item;
pub mod traversal_move;
mod traversal_select;
pub mod traversal_view;
pub use graph_walk::walker;
pub use search::{find_node, reachable, reachable_indexed};
pub use sources::{async_nodes_by_id, nodes_by_id, AsyncNodesById, NodesById};
pub use traversal::{AsyncTraversal, Traversal};
pub use traversal_error::TraversalError;
pub use traversal_item::{EdgePosition, NodePosition, Traverser};
pub use traversal_move::{
    async_in_edges, async_out_edges, async_source, async_target, in_edges, out_edges, source,
    target, AsyncEdges, AsyncEndpoint, Edges, Endpoint,
};
pub use traversal_move::{
    async_in_edges_with_error, async_out_edges_with_error, async_source_with_error,
    async_target_with_error,
};
pub use traversal_select::Selected;
pub use traversal_view::TraversalView;
pub use walker::{Bfs, Dfs, Walker, WalkerIter};
mod elements;
mod output;
mod sources;
