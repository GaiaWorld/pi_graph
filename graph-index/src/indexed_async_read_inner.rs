//! 索引异步读取设计桩；具体支持 Sparse 多字段索引。
use super::*;

impl<I, E> IndexedSearchCursor<I, E> {
    fn from_iter(iter: I) -> Self {
        Self {
            iter: Some(iter),
            error: std::marker::PhantomData,
        }
    }
}
impl<M, W, NS, ES>
    IndexedAsyncRead<
        '_,
        graph_storage::SparseGraph<M, W>,
        crate::NodeIndexes<M, NS>,
        crate::EdgeIndexes<W, ES>,
    >
where
    M: Sync,
    W: Sync,
    NS: crate::ModelIndexes<M, graph_storage::SparseNodeId> + Sync,
    ES: crate::ModelIndexes<W, graph_storage::SparseEdgeId> + Sync,
    NS::Config: Sync,
    ES::Config: Sync,
{
    pub(super) async fn all_node_ids_inner(
        &self,
    ) -> Result<
        IndexedSearchCursor<
            <graph_storage::SparseGraph<M, W> as graph_core::NodeIds>::NodeIds<'_>,
            std::convert::Infallible,
        >,
        std::convert::Infallible,
    > {
        Ok(IndexedSearchCursor::from_iter(
            graph_core::NodeIds::node_ids(self.indexed),
        ))
    }
}
impl<M, W, NS, ES>
    IndexedAsyncRead<
        '_,
        graph_storage::SparseGraph<M, W>,
        crate::NodeIndexes<M, NS>,
        crate::EdgeIndexes<W, ES>,
    >
where
    M: Sync,
    W: Sync,
    NS: crate::ModelIndexes<M, graph_storage::SparseNodeId> + Sync,
    ES: crate::ModelIndexes<W, graph_storage::SparseEdgeId> + Sync,
    NS::Config: Sync,
    ES::Config: Sync,
{
    pub(super) async fn all_edge_ids_inner(
        &self,
    ) -> Result<
        IndexedSearchCursor<
            <graph_storage::SparseGraph<M, W> as graph_core::EdgeIds>::EdgeIds<'_>,
            std::convert::Infallible,
        >,
        std::convert::Infallible,
    > {
        Ok(IndexedSearchCursor::from_iter(
            graph_core::EdgeIds::edge_ids(self.indexed),
        ))
    }
}

impl<'g, G, N, E> IndexedAsyncRead<'g, G, N, E>
where
    G: GraphBase + Sync,
    N: IndexCollection<G> + Sync,
    E: IndexCollection<G> + Sync,
    N::Config: Sync,
    E::Config: Sync,
{
    pub(super) fn new_inner(indexed: &'g IndexedGraph<G, N, E>) -> Self {
        Self { indexed }
    }
}
impl<M, W, NS, ES>
    IndexedAsyncRead<
        '_,
        graph_storage::SparseGraph<M, W>,
        crate::NodeIndexes<M, NS>,
        crate::EdgeIndexes<W, ES>,
    >
where
    M: Sync,
    W: Sync,
    NS: crate::ModelIndexes<M, graph_storage::SparseNodeId> + Sync,
    ES: crate::ModelIndexes<W, graph_storage::SparseEdgeId> + Sync,
    NS::Config: Sync,
    ES::Config: Sync,
{
    pub(super) async fn contains_node_inner(
        &self,
        id: graph_storage::SparseNodeId,
    ) -> Result<bool, std::convert::Infallible> {
        Ok(graph_core::NodePresence::contains_node(self.indexed, id))
    }
}
impl<M, W, NS, ES>
    IndexedAsyncRead<
        '_,
        graph_storage::SparseGraph<M, W>,
        crate::NodeIndexes<M, NS>,
        crate::EdgeIndexes<W, ES>,
    >
where
    M: Sync,
    W: Sync,
    NS: crate::ModelIndexes<M, graph_storage::SparseNodeId> + Sync,
    ES: crate::ModelIndexes<W, graph_storage::SparseEdgeId> + Sync,
    NS::Config: Sync,
    ES::Config: Sync,
{
    pub(super) async fn endpoints_inner(
        &self,
        id: graph_storage::SparseEdgeId,
    ) -> Result<
        Option<(graph_storage::SparseNodeId, graph_storage::SparseNodeId)>,
        std::convert::Infallible,
    > {
        Ok(graph_core::EdgeEndpoints::endpoints(self.indexed, id))
    }
}
impl<M, W, NS, ES>
    IndexedAsyncRead<
        '_,
        graph_storage::SparseGraph<M, W>,
        crate::NodeIndexes<M, NS>,
        crate::EdgeIndexes<W, ES>,
    >
where
    M: Sync,
    W: Sync,
    NS: crate::ModelIndexes<M, graph_storage::SparseNodeId> + Sync,
    ES: crate::ModelIndexes<W, graph_storage::SparseEdgeId> + Sync,
    NS::Config: Sync,
    ES::Config: Sync,
{
    pub(super) async fn node_inner(
        &self,
        id: graph_storage::SparseNodeId,
    ) -> Result<
        Option<graph_core::NodeReference<graph_storage::SparseNodeId, &'_ M>>,
        std::convert::Infallible,
    > {
        Ok(graph_core::NodeAccess::node(self.indexed, id))
    }
}
impl<M, W, NS, ES>
    IndexedAsyncRead<
        '_,
        graph_storage::SparseGraph<M, W>,
        crate::NodeIndexes<M, NS>,
        crate::EdgeIndexes<W, ES>,
    >
where
    M: Sync,
    W: Sync,
    NS: crate::ModelIndexes<M, graph_storage::SparseNodeId> + Sync,
    ES: crate::ModelIndexes<W, graph_storage::SparseEdgeId> + Sync,
    NS::Config: Sync,
    ES::Config: Sync,
{
    pub(super) async fn edge_inner(
        &self,
        id: graph_storage::SparseEdgeId,
    ) -> Result<
        Option<
            graph_core::EdgeReference<
                graph_storage::SparseNodeId,
                graph_storage::SparseEdgeId,
                &'_ W,
            >,
        >,
        std::convert::Infallible,
    > {
        Ok(graph_core::EdgeAccess::edge(self.indexed, id))
    }
}
impl<M, W, NS, ES>
    IndexedAsyncRead<
        '_,
        graph_storage::SparseGraph<M, W>,
        crate::NodeIndexes<M, NS>,
        crate::EdgeIndexes<W, ES>,
    >
where
    M: Sync,
    W: Sync,
    NS: crate::ModelIndexes<M, graph_storage::SparseNodeId> + Sync,
    ES: crate::ModelIndexes<W, graph_storage::SparseEdgeId> + Sync,
    NS::Config: Sync,
    ES::Config: Sync,
{
    pub(super) async fn out_edges_inner<'a>(
        &'a self,
        node: graph_storage::SparseNodeId,
    ) -> Result<
        graph_storage::SparseAsyncMatches<
            <graph_storage::SparseGraph<M, W> as graph_core::OutEdges>::OutEdges<'a>,
        >,
        std::convert::Infallible,
    > {
        Ok(graph_storage::SparseAsyncMatches::from_iterator(
            graph_core::OutEdges::out_edges(self.indexed, node),
        ))
    }
}
impl<M, W, NS, ES>
    IndexedAsyncRead<
        '_,
        graph_storage::SparseGraph<M, W>,
        crate::NodeIndexes<M, NS>,
        crate::EdgeIndexes<W, ES>,
    >
where
    M: Sync,
    W: Sync,
    NS: crate::ModelIndexes<M, graph_storage::SparseNodeId> + Sync,
    ES: crate::ModelIndexes<W, graph_storage::SparseEdgeId> + Sync,
    NS::Config: Sync,
    ES::Config: Sync,
{
    pub(super) async fn in_edges_inner<'a>(
        &'a self,
        node: graph_storage::SparseNodeId,
    ) -> Result<
        graph_storage::SparseAsyncMatches<
            <graph_storage::SparseGraph<M, W> as graph_core::InEdges>::InEdges<'a>,
        >,
        std::convert::Infallible,
    > {
        Ok(graph_storage::SparseAsyncMatches::from_iterator(
            graph_core::InEdges::in_edges(self.indexed, node),
        ))
    }
}
impl<M, W, NS, ES>
    IndexedAsyncRead<
        '_,
        graph_storage::SparseGraph<M, W>,
        crate::NodeIndexes<M, NS>,
        crate::EdgeIndexes<W, ES>,
    >
where
    M: Sync,
    W: Sync,
    NS: crate::ModelIndexes<M, graph_storage::SparseNodeId> + Sync,
    ES: crate::ModelIndexes<W, graph_storage::SparseEdgeId> + Sync,
    NS::Config: Sync,
    ES::Config: Sync,
{
    pub(super) async fn out_neighbors_inner<'a>(
        &'a self,
        node: graph_storage::SparseNodeId,
    ) -> Result<
        graph_storage::SparseAsyncMatches<
            <graph_storage::SparseGraph<M, W> as graph_core::OutNeighbors>::OutNeighbors<'a>,
        >,
        std::convert::Infallible,
    > {
        Ok(graph_storage::SparseAsyncMatches::from_iterator(
            graph_core::OutNeighbors::out_neighbors(self.indexed, node),
        ))
    }
}
impl<M, W, NS, ES>
    IndexedAsyncRead<
        '_,
        graph_storage::SparseGraph<M, W>,
        crate::NodeIndexes<M, NS>,
        crate::EdgeIndexes<W, ES>,
    >
where
    M: Sync,
    W: Sync,
    NS: crate::ModelIndexes<M, graph_storage::SparseNodeId> + Sync,
    ES: crate::ModelIndexes<W, graph_storage::SparseEdgeId> + Sync,
    NS::Config: Sync,
    ES::Config: Sync,
{
    pub(super) async fn search_nodes_inner<'a, Q>(
        &'a self,
        query: &'a Q,
    ) -> Result<
        IndexedSearchCursor<std::vec::IntoIter<graph_storage::SparseNodeId>, crate::SyncIndexError>,
        crate::SyncIndexError,
    >
    where
        Q: crate::ExecuteQuery<M, graph_storage::SparseNodeId, NS> + Sync,
    {
        Ok(IndexedSearchCursor::from_iter(
            graph_core::NodeSearch::search_nodes(self.indexed, query)?,
        ))
    }
}
impl<M, W, NS, ES>
    IndexedAsyncRead<
        '_,
        graph_storage::SparseGraph<M, W>,
        crate::NodeIndexes<M, NS>,
        crate::EdgeIndexes<W, ES>,
    >
where
    M: Sync,
    W: Sync,
    NS: crate::ModelIndexes<M, graph_storage::SparseNodeId> + Sync,
    ES: crate::ModelIndexes<W, graph_storage::SparseEdgeId> + Sync,
    NS::Config: Sync,
    ES::Config: Sync,
{
    pub(super) async fn search_edges_inner<'a, Q>(
        &'a self,
        query: &'a Q,
    ) -> Result<
        IndexedSearchCursor<std::vec::IntoIter<graph_storage::SparseEdgeId>, crate::SyncIndexError>,
        crate::SyncIndexError,
    >
    where
        Q: crate::ExecuteQuery<W, graph_storage::SparseEdgeId, ES> + Sync,
    {
        Ok(IndexedSearchCursor::from_iter(
            graph_core::EdgeSearch::search_edges(self.indexed, query)?,
        ))
    }
}
impl<M, W, NS, ES>
    IndexedAsyncRead<
        '_,
        graph_storage::SparseGraph<M, W>,
        crate::NodeIndexes<M, NS>,
        crate::EdgeIndexes<W, ES>,
    >
where
    M: Sync,
    W: Sync,
    NS: crate::ModelIndexes<M, graph_storage::SparseNodeId> + Sync,
    ES: crate::ModelIndexes<W, graph_storage::SparseEdgeId> + Sync,
    NS::Config: Sync,
    ES::Config: Sync,
{
    pub(super) async fn search_adjacent_edges_inner<'a, Q>(
        &'a self,
        anchor: graph_storage::SparseNodeId,
        direction: graph_core::EdgeDirection,
        query: &'a Q,
    ) -> Result<
        IndexedSearchCursor<std::vec::IntoIter<graph_storage::SparseEdgeId>, crate::SyncIndexError>,
        crate::SyncIndexError,
    >
    where
        Q: crate::ExecuteQuery<W, graph_storage::SparseEdgeId, ES> + Sync,
    {
        Ok(IndexedSearchCursor::from_iter(
            graph_core::AdjacentEdgeSearch::search_adjacent_edges(
                self.indexed,
                anchor,
                direction,
                query,
            )?,
        ))
    }
}
impl<I: Iterator + Send, E> IndexedSearchCursor<I, E> {
    pub(super) async fn next_inner(&mut self) -> Result<Option<I::Item>, E> {
        let next = self.iter.as_mut().and_then(Iterator::next);
        if next.is_none() {
            self.iter = None;
        }
        Ok(next)
    }
}
