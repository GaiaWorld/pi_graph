//! Sparse 稳定读视图的就绪游标及单项读取。
use super::SparseAsyncEdges;
use super::{SparseAsyncNeighbors, SparseAsyncRead};
use crate::{SparseEdgeId, SparseGraph, SparseNodeId};
impl<N: Sync, E: Sync> SparseAsyncRead<'_, N, E> {
    pub(super) async fn all_node_ids_inner(
        &self,
    ) -> Result<
        super::SparseAsyncMatches<<SparseGraph<N, E> as graph_core::NodeIds>::NodeIds<'_>>,
        Infallible,
    > {
        Ok(super::SparseAsyncMatches {
            matches: graph_core::NodeIds::node_ids(self.graph),
            finished: false,
        })
    }
}
impl<N: Sync, E: Sync> SparseAsyncRead<'_, N, E> {
    pub(super) async fn all_edge_ids_inner(
        &self,
    ) -> Result<
        super::SparseAsyncMatches<<SparseGraph<N, E> as graph_core::EdgeIds>::EdgeIds<'_>>,
        Infallible,
    > {
        Ok(super::SparseAsyncMatches {
            matches: graph_core::EdgeIds::edge_ids(self.graph),
            finished: false,
        })
    }
}

impl SparseAsyncEdges<'_> {
    pub(super) async fn next_inner(&mut self) -> Result<Option<SparseEdgeId>, Infallible> {
        if self.finished {
            return Ok(None);
        }
        let edge = self.edges.next();
        self.finished = edge.is_none();
        Ok(edge)
    }
}
impl<N: Sync, E: Sync> SparseAsyncRead<'_, N, E> {
    pub(super) async fn contains_node_inner(&self, id: SparseNodeId) -> Result<bool, Infallible> {
        Ok(self.graph.contains_node(id))
    }
    pub(super) async fn out_edges_inner(
        &self,
        id: SparseNodeId,
    ) -> Result<SparseAsyncEdges<'_>, Infallible> {
        Ok(SparseAsyncEdges {
            edges: graph_core::OutEdges::out_edges(self.graph, id),
            finished: false,
        })
    }
    pub(super) async fn in_edges_inner(
        &self,
        id: SparseNodeId,
    ) -> Result<SparseAsyncEdges<'_>, Infallible> {
        Ok(SparseAsyncEdges {
            edges: graph_core::InEdges::in_edges(self.graph, id),
            finished: false,
        })
    }
    pub(super) async fn endpoints_inner(
        &self,
        id: SparseEdgeId,
    ) -> Result<Option<(SparseNodeId, SparseNodeId)>, Infallible> {
        Ok(self.graph.endpoints(id))
    }
    pub(super) async fn edge_inner(
        &self,
        id: SparseEdgeId,
    ) -> Result<Option<<Self as graph_core::AsyncEdgeAccess>::EdgeRef<'_>>, Infallible> {
        Ok(graph_core::EdgeAccess::edge(self.graph, id))
    }
}

use graph_core::{AsyncNodeAccess, AsyncOutNeighbors, EdgeEndpoints, NodeAccess, NodePresence};
use graph_query::AdjacentEdgeSearch;
use std::convert::Infallible;

impl<N: Sync, E: Sync> SparseAsyncRead<'_, N, E> {
    pub(super) async fn search_adjacent_edges_inner<'a, Q: Fn(&E) -> bool + Sync + ?Sized>(
        &'a self,
        anchor: SparseNodeId,
        direction: graph_query::EdgeDirection,
        query: &'a Q,
    ) -> Result<super::SparseAsyncMatches<crate::SparseAdjacentMatches<'a, N, E, Q>>, Infallible>
    {
        let matches = self.graph.search_adjacent_edges(anchor, direction, query)?;
        Ok(super::SparseAsyncMatches {
            matches,
            finished: false,
        })
    }
}

impl<I: Iterator + Send> super::SparseAsyncMatches<I> {
    /// Wraps a borrowed iterator without advancing or buffering it.
    #[doc(hidden)]
    pub fn from_iterator(matches: I) -> Self {
        Self {
            matches,
            finished: false,
        }
    }

    pub(super) async fn next_inner(&mut self) -> Result<Option<I::Item>, Infallible> {
        if self.finished {
            return Ok(None);
        }
        let item = self.matches.next();
        self.finished = item.is_none();
        Ok(item)
    }
}
impl<N: Sync, E: Sync> SparseAsyncRead<'_, N, E> {
    pub(super) async fn search_nodes_inner<'a, Q: Fn(&N) -> bool + Sync + ?Sized + 'a>(
        &'a self,
        query: &'a Q,
    ) -> Result<
        super::SparseAsyncMatches<<SparseGraph<N, E> as graph_query::NodeSearch<Q>>::Iter<'a>>,
        Infallible,
    > {
        let matches = graph_query::NodeSearch::search_nodes(self.graph, query)?;
        Ok(super::SparseAsyncMatches {
            matches,
            finished: false,
        })
    }
}
impl<N: Sync, E: Sync> SparseAsyncRead<'_, N, E> {
    pub(super) async fn search_edges_inner<'a, Q: Fn(&E) -> bool + Sync + ?Sized + 'a>(
        &'a self,
        query: &'a Q,
    ) -> Result<
        super::SparseAsyncMatches<<SparseGraph<N, E> as graph_query::EdgeSearch<Q>>::Iter<'a>>,
        Infallible,
    > {
        let matches = graph_query::EdgeSearch::search_edges(self.graph, query)?;
        Ok(super::SparseAsyncMatches {
            matches,
            finished: false,
        })
    }
}

impl<'g, N: Sync, E: Sync> SparseAsyncRead<'g, N, E> {
    pub(super) fn new_inner(graph: &'g SparseGraph<N, E>) -> Self {
        Self { graph }
    }
}
impl<'a, N: Sync + 'a, E: Sync + 'a> SparseAsyncNeighbors<'a, N, E> {
    pub(super) async fn next_inner(&mut self) -> Result<Option<SparseNodeId>, Infallible> {
        if self.finished {
            return Ok(None);
        }
        let neighbor = self.neighbors.next();
        self.finished = neighbor.is_none();
        Ok(neighbor)
    }
}
impl<N: Sync, E: Sync> SparseAsyncRead<'_, N, E> {
    pub(super) async fn out_neighbors_inner(
        &self,
        id: SparseNodeId,
    ) -> Result<<Self as AsyncOutNeighbors>::Cursor<'_>, Infallible> {
        Ok(SparseAsyncNeighbors {
            neighbors: graph_core::OutNeighbors::out_neighbors(self.graph, id),
            finished: false,
        })
    }
    pub(super) async fn node_inner(
        &self,
        id: SparseNodeId,
    ) -> Result<Option<<Self as AsyncNodeAccess>::NodeRef<'_>>, Infallible> {
        Ok(self.graph.node(id))
    }
}
