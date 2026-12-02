//! 图级入口构造和已有查询入口的机械委托。
use super::*;
pub(super) fn query<G: GraphBase + ?Sized>(view: &G) -> QueryBuilder<'_, G> {
    QueryBuilder { view }
}
impl<'g, G: GraphBase + ?Sized + 'g> QueryBuilder<'g, G> {
    pub(super) fn async_all_nodes_inner(&self) -> crate::AsyncAllNodes<'g, G>
    where
        G: graph_core::AsyncNodeIds,
        G::NodeId: Send,
    {
        crate::async_all_nodes(self.view)
    }
    pub(super) fn async_all_edges_inner(&self) -> crate::AsyncAllEdges<'g, G>
    where
        G: graph_core::AsyncEdgeIds,
        G::EdgeId: Send,
    {
        crate::async_all_edges(self.view)
    }

    pub(super) fn edges_by_id_inner<I>(&self, ids: I) -> crate::EdgesById<'g, G, I::IntoIter>
    where
        G: graph_core::EdgeEndpoints,
        I: IntoIterator<Item = G::EdgeId>,
    {
        crate::edges_by_id(self.view, ids)
    }
    pub(super) fn async_edges_by_id_inner<I>(
        &self,
        ids: I,
    ) -> crate::AsyncEdgesById<'g, G, I::IntoIter>
    where
        G: graph_core::AsyncEdgeEndpoints,
        I: IntoIterator<Item = G::EdgeId>,
        I::IntoIter: Send,
        G::EdgeId: Send,
    {
        crate::async_edges_by_id(self.view, ids)
    }

    pub(super) fn all_nodes_inner(&self) -> crate::AllNodes<'g, G>
    where
        G: graph_core::NodeIds,
    {
        crate::all_nodes(self.view)
    }
    pub(super) fn all_edges_inner(&self) -> crate::AllEdges<'g, G>
    where
        G: graph_core::EdgeIds,
    {
        crate::all_edges(self.view)
    }

    pub(super) fn nodes_by_id_inner<I>(&self, ids: I) -> NodesById<'g, G, I::IntoIter>
    where
        G: NodePresence,
        I: IntoIterator<Item = G::NodeId>,
    {
        crate::nodes_by_id(self.view, ids)
    }
    pub(super) fn async_nodes_by_id_inner<I>(&self, ids: I) -> AsyncNodesById<'g, G, I::IntoIter>
    where
        G: AsyncNodePresence,
        G::NodeId: Send,
        I: IntoIterator<Item = G::NodeId>,
        I::IntoIter: Send,
    {
        crate::async_nodes_by_id(self.view, ids)
    }
    pub(super) fn nodes_by_query_inner<Q>(&self, condition: &'g Q) -> NodeSearchSource<'g, G, Q>
    where
        G: NodeSearch<Q>,
        Q: ?Sized + 'g,
    {
        crate::nodes_by_query(self.view, condition)
    }
    pub(super) fn async_nodes_by_query_inner<Q>(
        &self,
        condition: &'g Q,
    ) -> AsyncNodeSearchSource<'g, G, Q>
    where
        G: AsyncNodeSearch<Q>,
        Q: ?Sized + Sync + 'g,
    {
        crate::async_nodes_by_query(self.view, condition)
    }
    pub(super) fn edges_by_query_inner<Q>(&self, condition: &'g Q) -> EdgeSearchSource<'g, G, Q>
    where
        G: EdgeSearch<Q>,
        Q: ?Sized + 'g,
    {
        crate::edges_by_query(self.view, condition)
    }
    pub(super) fn async_edges_by_query_inner<Q>(
        &self,
        condition: &'g Q,
    ) -> AsyncEdgeSearchSource<'g, G, Q>
    where
        G: AsyncEdgeSearch<Q>,
        Q: ?Sized + Sync + 'g,
    {
        crate::async_edges_by_query(self.view, condition)
    }
}
