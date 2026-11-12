//! 多字段受控写入入口，尚未实现。
use crate::{
    indexed::IndexedGraph,
    model_sets::{EdgeIndexes, NodeIndexes},
    schema::{ModelIndexes, PrepareField},
    sync_query::SyncIndexError,
};
use graph_core::PropertyReplace;
use graph_storage::{SparseEdgeId, SparseGraph, SparseNodeId};
impl<M, E, NS, ES> IndexedGraph<SparseGraph<M, E>, NodeIndexes<M, NS>, EdgeIndexes<E, ES>>
where
    NS: ModelIndexes<M, SparseNodeId>,
    ES: ModelIndexes<E, SparseEdgeId>,
{
    pub(super) fn insert_schema_node_inner(
        &mut self,
        _: M,
    ) -> Result<SparseNodeId, SyncIndexError> {
        todo!("尚未实现多字段节点插入")
    }
    pub(super) fn insert_schema_edge_inner(
        &mut self,
        _: SparseNodeId,
        _: SparseNodeId,
        _: E,
    ) -> Result<SparseEdgeId, SyncIndexError> {
        todo!("尚未实现多字段边插入")
    }
    pub(super) fn remove_schema_node_inner(
        &mut self,
        _: SparseNodeId,
    ) -> Result<bool, SyncIndexError> {
        todo!("尚未实现级联索引删除")
    }
    pub(super) fn remove_schema_edge_inner(
        &mut self,
        _: SparseEdgeId,
    ) -> Result<bool, SyncIndexError> {
        todo!("尚未实现边索引删除")
    }
    pub(super) fn set_schema_node_inner<K: PropertyReplace<Model = M>>(
        &mut self,
        _: SparseNodeId,
        _: K,
        _: K::Value,
    ) -> Result<(), SyncIndexError>
    where
        NS: PrepareField<K, SparseNodeId>,
    {
        todo!("尚未实现多字段节点更新")
    }
    pub(super) fn set_schema_edge_inner<K: PropertyReplace<Model = E>>(
        &mut self,
        _: SparseEdgeId,
        _: K,
        _: K::Value,
    ) -> Result<(), SyncIndexError>
    where
        ES: PrepareField<K, SparseEdgeId>,
    {
        todo!("尚未实现多字段边更新")
    }
}
