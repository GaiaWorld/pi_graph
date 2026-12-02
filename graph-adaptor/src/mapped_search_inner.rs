//! 映射值谓词扫描设计桩。

impl<G: graph_core::GraphBase, F> MapNodes<G, F> {
    pub(super) fn mapped_predicate_search_adjacent_inner<'a, Q>(
        &'a self,
        _anchor: G::NodeId,
        _direction: graph_core::EdgeDirection,
        _query: &'a Q,
    ) -> Result<std::vec::IntoIter<G::EdgeId>, MappedSearchError<G::NodeId, G::EdgeId>>
    where
        G: graph_core::GraphBase,
        MapNodes<G, F>: graph_core::OutEdges
            + graph_core::InEdges
            + EdgeAccess
            + graph_core::GraphBase<NodeId = G::NodeId, EdgeId = G::EdgeId>,
        Q: Fn(&<MapNodes<G, F> as EdgeAccess>::Edge) -> bool + ?Sized,
        Q: 'a,
    {
        scan_adjacent(self, _anchor, _direction, _query)
    }
}

impl<G: graph_core::GraphBase, F> MapEdges<G, F> {
    pub(super) fn mapped_predicate_search_adjacent_inner<'a, Q>(
        &'a self,
        _anchor: G::NodeId,
        _direction: graph_core::EdgeDirection,
        _query: &'a Q,
    ) -> Result<std::vec::IntoIter<G::EdgeId>, MappedSearchError<G::NodeId, G::EdgeId>>
    where
        G: graph_core::GraphBase,
        MapEdges<G, F>: graph_core::OutEdges
            + graph_core::InEdges
            + EdgeAccess
            + graph_core::GraphBase<NodeId = G::NodeId, EdgeId = G::EdgeId>,
        Q: Fn(&<MapEdges<G, F> as EdgeAccess>::Edge) -> bool + ?Sized,
        Q: 'a,
    {
        scan_adjacent(self, _anchor, _direction, _query)
    }
}
use super::*;
use graph_core::{EdgeDirection, EdgeRef, InEdges, NodeRef, OutEdges};

fn scan_adjacent<V, Q>(
    view: &V,
    anchor: V::NodeId,
    direction: EdgeDirection,
    query: &Q,
) -> Result<std::vec::IntoIter<V::EdgeId>, MappedSearchError<V::NodeId, V::EdgeId>>
where
    V: OutEdges + InEdges + EdgeAccess,
    Q: Fn(&V::Edge) -> bool + ?Sized,
{
    match direction {
        EdgeDirection::Outgoing => scan_edges(view, view.out_edges(anchor), query),
        EdgeDirection::Incoming => scan_edges(view, view.in_edges(anchor), query),
        EdgeDirection::Both => {
            let mut seen = std::collections::HashSet::new();
            let ids = view
                .out_edges(anchor)
                .chain(view.in_edges(anchor))
                .filter(|id| seen.insert(*id));
            scan_edges(view, ids, query)
        }
    }
}

fn scan_edges<V, Q>(
    view: &V,
    ids: impl Iterator<Item = V::EdgeId>,
    query: &Q,
) -> Result<std::vec::IntoIter<V::EdgeId>, MappedSearchError<V::NodeId, V::EdgeId>>
where
    V: EdgeAccess,
    Q: Fn(&V::Edge) -> bool + ?Sized,
{
    let mut matches = Vec::new();
    for id in ids {
        let edge = view.edge(id).ok_or(MappedSearchError::MissingEdge(id))?;
        if query(edge.weight()) {
            matches.push(id);
        }
    }
    Ok(matches.into_iter())
}

fn scan_nodes<V, Q>(
    view: &V,
    query: &Q,
) -> Result<std::vec::IntoIter<V::NodeId>, MappedSearchError<V::NodeId, V::EdgeId>>
where
    V: NodeIds + NodeAccess,
    Q: Fn(&V::Node) -> bool + ?Sized,
{
    let mut matches = Vec::new();
    for id in view.node_ids() {
        let node = view.node(id).ok_or(MappedSearchError::MissingNode(id))?;
        if query(node.weight()) {
            matches.push(id);
        }
    }
    Ok(matches.into_iter())
}
impl<G, F> MapNodes<G, F>
where
    G: graph_core::GraphBase,
{
    pub(super) fn mapped_predicate_search_nodes_inner<'a, Q>(
        &'a self,
        query: &'a Q,
    ) -> Result<std::vec::IntoIter<G::NodeId>, MappedSearchError<G::NodeId, G::EdgeId>>
    where
        G: graph_core::GraphBase,
        MapNodes<G, F>:
            NodeIds + NodeAccess + graph_core::GraphBase<NodeId = G::NodeId, EdgeId = G::EdgeId>,
        Q: Fn(&<MapNodes<G, F> as NodeAccess>::Node) -> bool + ?Sized,
        Q: 'a,
    {
        scan_nodes(self, query)
    }
}
impl<G, F> MapNodes<G, F>
where
    G: graph_core::GraphBase,
{
    pub(super) fn mapped_predicate_search_edges_inner<'a, Q>(
        &'a self,
        query: &'a Q,
    ) -> Result<std::vec::IntoIter<G::EdgeId>, MappedSearchError<G::NodeId, G::EdgeId>>
    where
        G: graph_core::GraphBase,
        MapNodes<G, F>:
            EdgeIds + EdgeAccess + graph_core::GraphBase<NodeId = G::NodeId, EdgeId = G::EdgeId>,
        Q: Fn(&<MapNodes<G, F> as EdgeAccess>::Edge) -> bool + ?Sized,
        Q: 'a,
    {
        scan_edges(self, self.edge_ids(), query)
    }
}
impl<G, F> MapEdges<G, F>
where
    G: graph_core::GraphBase,
{
    pub(super) fn mapped_predicate_search_nodes_inner<'a, Q>(
        &'a self,
        query: &'a Q,
    ) -> Result<std::vec::IntoIter<G::NodeId>, MappedSearchError<G::NodeId, G::EdgeId>>
    where
        G: graph_core::GraphBase,
        MapEdges<G, F>:
            NodeIds + NodeAccess + graph_core::GraphBase<NodeId = G::NodeId, EdgeId = G::EdgeId>,
        Q: Fn(&<MapEdges<G, F> as NodeAccess>::Node) -> bool + ?Sized,
        Q: 'a,
    {
        scan_nodes(self, query)
    }
}
impl<G, F> MapEdges<G, F>
where
    G: graph_core::GraphBase,
{
    pub(super) fn mapped_predicate_search_edges_inner<'a, Q>(
        &'a self,
        query: &'a Q,
    ) -> Result<std::vec::IntoIter<G::EdgeId>, MappedSearchError<G::NodeId, G::EdgeId>>
    where
        G: graph_core::GraphBase,
        MapEdges<G, F>:
            EdgeIds + EdgeAccess + graph_core::GraphBase<NodeId = G::NodeId, EdgeId = G::EdgeId>,
        Q: Fn(&<MapEdges<G, F> as EdgeAccess>::Edge) -> bool + ?Sized,
        Q: 'a,
    {
        scan_edges(self, self.edge_ids(), query)
    }
}
