//! 多字段查询配对入口；不改变已实现的单字段 Hash 查询。
use super::SyncIndexError;
use crate::{
    indexed::IndexedGraph,
    model_sets::{EdgeIndexes, NodeIndexes},
    schema::{ExecuteQuery, ModelIndexes},
};
use graph_storage::{SparseEdgeId, SparseGraph, SparseNodeId};

impl<G, N, E> IndexedGraph<G, N, E>
where
    G: graph_core::GraphBase,
    N: crate::IndexCollection<G>,
    E: crate::IndexCollection<G>,
{
    pub(crate) fn require_ready(&self) -> Result<(), SyncIndexError> {
        if self.state == crate::IndexState::Ready {
            Ok(())
        } else {
            Err(SyncIndexError::InvalidIndexes)
        }
    }
}

impl<M, E, NS, ES> IndexedGraph<SparseGraph<M, E>, NodeIndexes<M, NS>, EdgeIndexes<E, ES>>
where
    NS: ModelIndexes<M, SparseNodeId>,
    ES: ModelIndexes<E, SparseEdgeId>,
{
    fn execute_edge_rows(
        &self,
        ids: impl Iterator<Item = SparseEdgeId>,
        query: &impl ExecuteQuery<E, SparseEdgeId, ES>,
    ) -> std::vec::IntoIter<SparseEdgeId> {
        use graph_core::{EdgeAccess, EdgeRef};
        let edges: Vec<_> = ids
            .map(|id| self.graph.edge(id).expect("enumerated edge must exist"))
            .collect();
        query
            .execute(
                edges.iter().map(|edge| (edge.id(), edge.weight())),
                &self.edge_indexes.schema,
            )
            .into_iter()
    }
}
impl<M, E, NS, ES> IndexedGraph<SparseGraph<M, E>, NodeIndexes<M, NS>, EdgeIndexes<E, ES>>
where
    NS: ModelIndexes<M, SparseNodeId>,
    ES: ModelIndexes<E, SparseEdgeId>,
{
    pub(super) fn search_schema_adjacent_inner<Q: ExecuteQuery<E, SparseEdgeId, ES>>(
        &self,
        anchor: SparseNodeId,
        direction: graph_core::EdgeDirection,
        query: &Q,
    ) -> Result<std::vec::IntoIter<SparseEdgeId>, SyncIndexError> {
        use graph_core::{EdgeDirection, InEdges, NodePresence, OutEdges};
        self.require_ready()?;
        if !self.graph.contains_node(anchor) {
            return Ok(Vec::new().into_iter());
        }
        match direction {
            EdgeDirection::Outgoing => {
                Ok(self.execute_edge_rows(self.graph.out_edges(anchor), query))
            }
            EdgeDirection::Incoming => {
                Ok(self.execute_edge_rows(self.graph.in_edges(anchor), query))
            }
            EdgeDirection::Both => {
                let mut seen = std::collections::HashSet::new();
                let ids = self
                    .graph
                    .out_edges(anchor)
                    .chain(self.graph.in_edges(anchor))
                    .filter(|id| seen.insert(*id));
                Ok(self.execute_edge_rows(ids, query))
            }
        }
    }
}
impl<M, E, NS, ES> IndexedGraph<SparseGraph<M, E>, NodeIndexes<M, NS>, EdgeIndexes<E, ES>>
where
    NS: ModelIndexes<M, SparseNodeId>,
    ES: ModelIndexes<E, SparseEdgeId>,
{
    pub(super) fn search_schema_nodes_inner<Q: ExecuteQuery<M, SparseNodeId, NS>>(
        &self,
        query: &Q,
    ) -> Result<std::vec::IntoIter<SparseNodeId>, SyncIndexError> {
        use graph_core::{NodeAccess, NodeIds, NodeRef};
        self.require_ready()?;
        let nodes: Vec<_> = self
            .graph
            .node_ids()
            .map(|id| self.graph.node(id).expect("enumerated node must exist"))
            .collect();
        Ok(query
            .execute(
                nodes.iter().map(|node| (node.id(), node.weight())),
                &self.node_indexes.schema,
            )
            .into_iter())
    }
    pub(super) fn search_schema_edges_inner<Q: ExecuteQuery<E, SparseEdgeId, ES>>(
        &self,
        query: &Q,
    ) -> Result<std::vec::IntoIter<SparseEdgeId>, SyncIndexError> {
        use graph_core::EdgeIds;
        self.require_ready()?;
        Ok(self.execute_edge_rows(self.graph.edge_ids(), query))
    }
}
