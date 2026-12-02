//! 多字段集合的配对实现入口，尚未实现。
use super::{EdgeIndexes, NodeIndexes};
use crate::schema::{ModelIndexes, SchemaError};
use graph_storage::{SparseEdgeId, SparseGraph, SparseNodeId};
impl<M, S> NodeIndexes<M, S>
where
    S: ModelIndexes<M, SparseNodeId>,
{
    pub(super) fn build_nodes_inner<E>(
        graph: &SparseGraph<M, E>,
        config: &S::Config,
    ) -> Result<Self, SchemaError> {
        S::validate(config)?;
        let mut schema = S::empty(config)?;
        for id in graph_core::NodeIds::node_ids(graph) {
            let node = graph_core::NodeAccess::node(graph, id).expect("enumerated node must exist");
            schema.add(id, graph_core::NodeRef::weight(&node));
        }
        Ok(Self {
            schema,
            model: std::marker::PhantomData,
        })
    }
}
impl<E, S> EdgeIndexes<E, S>
where
    S: ModelIndexes<E, SparseEdgeId>,
{
    pub(super) fn build_edges_inner<M>(
        graph: &SparseGraph<M, E>,
        config: &S::Config,
    ) -> Result<Self, SchemaError> {
        S::validate(config)?;
        let mut schema = S::empty(config)?;
        for id in graph_core::EdgeIds::edge_ids(graph) {
            let edge = graph_core::EdgeAccess::edge(graph, id).expect("enumerated edge must exist");
            schema.add(id, graph_core::EdgeRef::weight(&edge));
        }
        Ok(Self {
            schema,
            model: std::marker::PhantomData,
        })
    }
}
