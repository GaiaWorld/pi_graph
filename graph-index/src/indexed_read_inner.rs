//! 只读接线设计桩，不实现写入或索引维护。
use super::*;
impl<G, N, E> IndexedGraph<G, N, E>
where
    G: NodeIds,
    N: IndexCollection<G>,
    E: IndexCollection<G>,
{
    pub(super) fn read_node_ids_inner(&self) -> G::NodeIds<'_> {
        self.graph.node_ids()
    }
}
impl<G, N, E> IndexedGraph<G, N, E>
where
    G: EdgeIds,
    N: IndexCollection<G>,
    E: IndexCollection<G>,
{
    pub(super) fn read_edge_ids_inner(&self) -> G::EdgeIds<'_> {
        self.graph.edge_ids()
    }
}

impl<G, N, E> IndexedGraph<G, N, E>
where
    G: GraphBase,
    N: IndexCollection<G>,
    E: IndexCollection<G>,
    G: NodePresence,
{
    pub(super) fn read_contains_node_inner(&self, id: G::NodeId) -> bool {
        self.graph.contains_node(id)
    }
}
impl<G, N, E> IndexedGraph<G, N, E>
where
    G: GraphBase,
    N: IndexCollection<G>,
    E: IndexCollection<G>,
    G: NodeAccess,
{
    pub(super) fn read_node_inner(&self, id: G::NodeId) -> Option<G::NodeRef<'_>> {
        self.graph.node(id)
    }
}
impl<G, N, E> IndexedGraph<G, N, E>
where
    G: GraphBase,
    N: IndexCollection<G>,
    E: IndexCollection<G>,
    G: EdgeAccess,
{
    pub(super) fn read_edge_inner(&self, id: G::EdgeId) -> Option<G::EdgeRef<'_>> {
        self.graph.edge(id)
    }
}
impl<G, N, E> IndexedGraph<G, N, E>
where
    G: GraphBase,
    N: IndexCollection<G>,
    E: IndexCollection<G>,
    G: EdgeEndpoints,
{
    pub(super) fn read_endpoints_inner(&self, id: G::EdgeId) -> Option<(G::NodeId, G::NodeId)> {
        self.graph.endpoints(id)
    }
}
impl<G, N, E> IndexedGraph<G, N, E>
where
    G: GraphBase,
    N: IndexCollection<G>,
    E: IndexCollection<G>,
    G: OutEdges,
{
    pub(super) fn read_out_edges_inner(&self, id: G::NodeId) -> G::OutEdges<'_> {
        self.graph.out_edges(id)
    }
}
impl<G, N, E> IndexedGraph<G, N, E>
where
    G: GraphBase,
    N: IndexCollection<G>,
    E: IndexCollection<G>,
    G: InEdges,
{
    pub(super) fn read_in_edges_inner(&self, id: G::NodeId) -> G::InEdges<'_> {
        self.graph.in_edges(id)
    }
}
impl<G, N, E> IndexedGraph<G, N, E>
where
    G: GraphBase,
    N: IndexCollection<G>,
    E: IndexCollection<G>,
    G: OutNeighbors,
{
    pub(super) fn read_out_neighbors_inner(&self, id: G::NodeId) -> G::OutNeighbors<'_> {
        self.graph.out_neighbors(id)
    }
}
