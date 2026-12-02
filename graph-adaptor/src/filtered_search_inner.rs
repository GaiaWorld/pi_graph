//! 选择无关条件搜索设计桩。
use super::*;
impl<'q, Q: ?Sized> SelectionIndependent<'q, Q> {
    pub(super) fn new_inner(condition: &'q Q) -> Self {
        Self { condition }
    }

    pub(crate) fn condition(&self) -> &'q Q {
        self.condition
    }
}
impl<G, F> EdgeFiltered<G, F> {
    pub(super) fn edge_filtered_search_nodes_inner<'a, 'q, Q: ?Sized>(
        &'a self,
        condition: &'a SelectionIndependent<'q, Q>,
    ) -> Result<G::Iter<'a>, G::Error>
    where
        G: NodeSearch<Q>,
        F: Fn(G::EdgeId) -> bool,
        Q: 'a,
        'q: 'a,
    {
        self.filter_parts().0.search_nodes(condition.condition())
    }
}
impl<G, F> EdgeFiltered<G, F> {
    pub(super) fn edge_filtered_search_edges_inner<'a, 'q, Q: ?Sized>(
        &'a self,
        condition: &'a SelectionIndependent<'q, Q>,
    ) -> Result<crate::view::FilterEdges<'a, G::Iter<'a>, F>, G::Error>
    where
        G: EdgeSearch<Q>,
        F: Fn(G::EdgeId) -> bool,
        Q: 'a,
        'q: 'a,
    {
        let (graph, predicate) = self.filter_parts();
        Ok(crate::view::FilterEdges::from_candidates(
            graph.search_edges(condition.condition())?,
            predicate,
        ))
    }
}
impl<G, F> EdgeFiltered<G, F> {
    pub(super) fn edge_filtered_search_adjacent_edges_inner<'a, 'q, Q: ?Sized>(
        &'a self,
        anchor: G::NodeId,
        direction: EdgeDirection,
        condition: &'a SelectionIndependent<'q, Q>,
    ) -> Result<crate::view::FilterEdges<'a, G::Iter<'a>, F>, G::Error>
    where
        G: AdjacentEdgeSearch<Q>,
        F: Fn(G::EdgeId) -> bool,
        Q: 'a,
        'q: 'a,
    {
        let (graph, predicate) = self.filter_parts();
        Ok(crate::view::FilterEdges::from_candidates(
            graph.search_adjacent_edges(anchor, direction, condition.condition())?,
            predicate,
        ))
    }
}
impl<G, N, E> Subgraph<G, N, E> {
    pub(super) fn subgraph_search_nodes_inner<'a, 'q, Q: ?Sized>(
        &'a self,
        condition: &'a SelectionIndependent<'q, Q>,
    ) -> Result<crate::subgraph::SubgraphNodes<'a, N, G::Iter<'a>>, G::Error>
    where
        G: NodeSearch<Q>,
        N: Selection<G::NodeId>,
        E: Selection<G::EdgeId>,
        Q: 'a,
        'q: 'a,
    {
        Ok(self.node_candidates(
            self.selection_parts()
                .0
                .search_nodes(condition.condition())?,
        ))
    }
}
impl<G, N, E> Subgraph<G, N, E> {
    pub(super) fn subgraph_search_edges_inner<'a, 'q, Q: ?Sized>(
        &'a self,
        condition: &'a SelectionIndependent<'q, Q>,
    ) -> Result<crate::subgraph::SubgraphEdges<'a, G, N, E, G::Iter<'a>>, G::Error>
    where
        G: EdgeSearch<Q> + EdgeEndpoints,
        N: Selection<G::NodeId>,
        E: Selection<G::EdgeId>,
        Q: 'a,
        'q: 'a,
    {
        Ok(self.edge_candidates(Some(
            self.selection_parts()
                .0
                .search_edges(condition.condition())?,
        )))
    }
}
impl<G, N, E> Subgraph<G, N, E> {
    pub(super) fn subgraph_search_adjacent_edges_inner<'a, 'q, Q: ?Sized>(
        &'a self,
        anchor: G::NodeId,
        direction: EdgeDirection,
        condition: &'a SelectionIndependent<'q, Q>,
    ) -> Result<crate::subgraph::SubgraphEdges<'a, G, N, E, G::Iter<'a>>, G::Error>
    where
        G: AdjacentEdgeSearch<Q> + EdgeEndpoints,
        N: Selection<G::NodeId>,
        E: Selection<G::EdgeId>,
        Q: 'a,
        'q: 'a,
    {
        let (graph, nodes, _) = self.selection_parts();
        let candidates = if nodes.contains(anchor) {
            Some(graph.search_adjacent_edges(anchor, direction, condition.condition())?)
        } else {
            None
        };
        Ok(self.edge_candidates(candidates))
    }
}
