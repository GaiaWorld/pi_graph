//! 多字段集合的配对实现入口，尚未实现。
use super::{EdgeIndexes, NodeIndexes};
use crate::schema::{ModelIndexes, SchemaError};
use graph_storage::{SparseEdgeId, SparseGraph, SparseNodeId};
impl<M, S> NodeIndexes<M, S>
where
    S: ModelIndexes<M, SparseNodeId>,
{
    pub(super) fn build_nodes_inner<E>(
        _: &SparseGraph<M, E>,
        _: &S::Config,
    ) -> Result<Self, SchemaError> {
        todo!("尚未实现多字段节点索引构建")
    }
}
impl<E, S> EdgeIndexes<E, S>
where
    S: ModelIndexes<E, SparseEdgeId>,
{
    pub(super) fn build_edges_inner<M>(
        _: &SparseGraph<M, E>,
        _: &S::Config,
    ) -> Result<Self, SchemaError> {
        todo!("尚未实现多字段边索引构建")
    }
}
