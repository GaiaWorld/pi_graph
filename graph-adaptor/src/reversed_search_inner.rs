//! 反向条件搜索设计桩。
use super::*;

fn reverse_direction(direction: EdgeDirection) -> EdgeDirection {
    match direction {
        EdgeDirection::Outgoing => EdgeDirection::Incoming,
        EdgeDirection::Incoming => EdgeDirection::Outgoing,
        EdgeDirection::Both => EdgeDirection::Both,
    }
}
impl<'q, Q: ?Sized> DirectionIndependent<'q, Q> {
    pub(super) fn new_inner(condition: &'q Q) -> Self {
        Self { condition }
    }
}
impl<G> Reversed<G> {
    pub(super) fn search_nodes_reversed_inner<'a, 'q, Q: ?Sized>(
        &'a self,
        condition: &'a DirectionIndependent<'q, Q>,
    ) -> Result<G::Iter<'a>, G::Error>
    where
        G: NodeSearch<Q>,
        Q: 'a,
        'q: 'a,
    {
        self.graph.search_nodes(condition.condition)
    }
}
impl<G> Reversed<G> {
    pub(super) fn async_search_nodes_reversed_inner<'a, 'q, Q: ?Sized>(
        &'a self,
        condition: &'a DirectionIndependent<'q, Q>,
    ) -> impl Future<Output = Result<G::Cursor<'a>, G::Error>> + Send + 'a
    where
        G: AsyncNodeSearch<Q>,
        Q: 'a,
        'q: 'a,
    {
        self.graph.search_nodes(condition.condition)
    }
}
impl<G> Reversed<G> {
    pub(super) fn search_edges_reversed_inner<'a, 'q, Q: ?Sized>(
        &'a self,
        condition: &'a DirectionIndependent<'q, Q>,
    ) -> Result<G::Iter<'a>, G::Error>
    where
        G: EdgeSearch<Q>,
        Q: 'a,
        'q: 'a,
    {
        self.graph.search_edges(condition.condition)
    }
}
impl<G> Reversed<G> {
    pub(super) fn async_search_edges_reversed_inner<'a, 'q, Q: ?Sized>(
        &'a self,
        condition: &'a DirectionIndependent<'q, Q>,
    ) -> impl Future<Output = Result<G::Cursor<'a>, G::Error>> + Send + 'a
    where
        G: AsyncEdgeSearch<Q>,
        Q: 'a,
        'q: 'a,
    {
        self.graph.search_edges(condition.condition)
    }
}
impl<G> Reversed<G> {
    pub(super) fn search_adjacent_edges_reversed_inner<'a, 'q, Q: ?Sized>(
        &'a self,
        anchor: G::NodeId,
        direction: EdgeDirection,
        condition: &'a DirectionIndependent<'q, Q>,
    ) -> Result<G::Iter<'a>, G::Error>
    where
        G: AdjacentEdgeSearch<Q>,
        Q: 'a,
        'q: 'a,
    {
        self.graph
            .search_adjacent_edges(anchor, reverse_direction(direction), condition.condition)
    }
}
impl<G> Reversed<G> {
    pub(super) fn async_search_adjacent_edges_reversed_inner<'a, 'q, Q: ?Sized>(
        &'a self,
        anchor: G::NodeId,
        direction: EdgeDirection,
        condition: &'a DirectionIndependent<'q, Q>,
    ) -> impl Future<Output = Result<G::Cursor<'a>, G::Error>> + Send + 'a
    where
        G: AsyncAdjacentEdgeSearch<Q>,
        Q: 'a,
        'q: 'a,
    {
        self.graph
            .search_adjacent_edges(anchor, reverse_direction(direction), condition.condition)
    }
}
