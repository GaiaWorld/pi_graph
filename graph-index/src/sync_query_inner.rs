//! 多字段查询配对入口；不改变已实现的单字段 Hash 查询。
use super::SyncIndexError;
use crate::{
    indexed::IndexedGraph,
    model_sets::{EdgeIndexes, NodeIndexes},
    schema::{ExecuteQuery, ModelIndexes},
};
use graph_storage::{SparseEdgeId, SparseGraph, SparseNodeId};
impl<M, E, NS, ES> IndexedGraph<SparseGraph<M, E>, NodeIndexes<M, NS>, EdgeIndexes<E, ES>>
where
    NS: ModelIndexes<M, SparseNodeId>,
    ES: ModelIndexes<E, SparseEdgeId>,
{
    pub(super) fn search_schema_nodes_inner<Q: ExecuteQuery<M, SparseNodeId, NS>>(
        &self,
        _: &Q,
    ) -> Result<std::vec::IntoIter<SparseNodeId>, SyncIndexError> {
        todo!("尚未实现通用节点查询")
    }
    pub(super) fn search_schema_edges_inner<Q: ExecuteQuery<E, SparseEdgeId, ES>>(
        &self,
        _: &Q,
    ) -> Result<std::vec::IntoIter<SparseEdgeId>, SyncIndexError> {
        todo!("尚未实现通用边查询")
    }
}
