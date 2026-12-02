//! 子图异步节点设计桩。
use super::*;
impl<G, N, E> Subgraph<G, N, E> {
    pub(super) fn subgraph_async_endpoints_inner(
        &self,
        id: G::EdgeId,
    ) -> impl Future<Output = Result<Option<(G::NodeId, G::NodeId)>, G::Error>> + Send + use<'_, G, N, E>
    where
        G: graph_core::AsyncEdgeEndpoints,
        N: Selection<G::NodeId> + Sync,
        E: Selection<G::EdgeId> + Sync,
    {
        let (graph, nodes, edges) = self.selection_parts();
        let pending = edges
            .contains(id)
            .then(|| graph_core::AsyncEdgeEndpoints::endpoints(graph, id));
        async move {
            match pending {
                Some(pending) => Ok(pending
                    .await?
                    .filter(|(source, target)| nodes.contains(*source) && nodes.contains(*target))),
                None => Ok(None),
            }
        }
    }
    pub(super) fn subgraph_async_edge_inner(
        &self,
        id: G::EdgeId,
    ) -> impl Future<Output = Result<Option<G::EdgeRef<'_>>, G::Error>> + Send + use<'_, G, N, E>
    where
        G: graph_core::AsyncEdgeAccess,
        N: Selection<G::NodeId> + Sync,
        E: Selection<G::EdgeId> + Sync,
    {
        let (graph, nodes, edges) = self.selection_parts();
        let pending = edges
            .contains(id)
            .then(|| graph_core::AsyncEdgeAccess::edge(graph, id));
        async move {
            match pending {
                Some(pending) => Ok(pending.await?.filter(|edge| {
                    nodes.contains(graph_core::EdgeRef::source(edge))
                        && nodes.contains(graph_core::EdgeRef::target(edge))
                })),
                None => Ok(None),
            }
        }
    }
}
impl<R, N> AsyncSubgraphNodes<'_, R, N>
where
    R: AsyncCursor,
    R::Item: Copy + Send,
    N: Selection<R::Item> + Sync,
{
    pub(super) async fn next_inner(&mut self) -> Result<Option<R::Item>, R::Error> {
        while let Some(cursor) = self.active.as_mut() {
            match cursor.next().await {
                Ok(Some(id)) if self.selection.contains(id) => return Ok(Some(id)),
                Ok(Some(_)) => continue,
                terminal => {
                    self.active = None;
                    return terminal;
                }
            }
        }
        Ok(None)
    }
}
impl<G, N, E> Subgraph<G, N, E> {
    pub(super) fn subgraph_async_node_ids_inner<'a>(
        &'a self,
    ) -> impl Future<Output = Result<AsyncSubgraphNodes<'a, G::Cursor<'a>, N>, G::Error>> + Send + 'a
    where
        G: AsyncNodeIds,
        N: Selection<G::NodeId> + Sync,
        E: Selection<G::EdgeId> + Sync,
        G::NodeId: Send,
    {
        // 实现时同步完成选择及底层 Future 创建，不额外跨 await 捕获身份。
        let (graph, selection, _) = self.selection_parts();
        let pending = graph.node_ids();
        async move {
            Ok(AsyncSubgraphNodes {
                active: Some(pending.await?),
                selection,
            })
        }
    }
}
impl<G, N, E> Subgraph<G, N, E> {
    pub(super) fn subgraph_async_contains_node_inner<'a>(
        &'a self,
        id: G::NodeId,
    ) -> impl Future<Output = Result<bool, G::Error>> + Send + 'a
    where
        G: AsyncNodePresence,
        N: Selection<G::NodeId> + Sync,
        E: Selection<G::EdgeId> + Sync,
    {
        // 实现时同步完成选择及底层 Future 创建，不额外跨 await 捕获身份。
        let (graph, nodes, _) = self.selection_parts();
        let pending = nodes.contains(id).then(|| graph.contains_node(id));
        async move {
            match pending {
                Some(pending) => pending.await,
                None => Ok(false),
            }
        }
    }
}
impl<G, N, E> Subgraph<G, N, E> {
    pub(super) fn subgraph_async_node_inner<'a>(
        &'a self,
        id: G::NodeId,
    ) -> impl Future<Output = Result<Option<G::NodeRef<'a>>, G::Error>> + Send + 'a
    where
        G: AsyncNodeAccess,
        N: Selection<G::NodeId> + Sync,
        E: Selection<G::EdgeId> + Sync,
    {
        // 实现时同步完成选择及底层 Future 创建，不额外跨 await 捕获身份。
        let (graph, nodes, _) = self.selection_parts();
        let pending = nodes.contains(id).then(|| AsyncNodeAccess::node(graph, id));
        async move {
            match pending {
                Some(pending) => pending.await,
                None => Ok(None),
            }
        }
    }
}
impl<G, N, E> Subgraph<G, N, E> {
    pub(super) fn subgraph_async_search_nodes_inner<'a, 'q, Q: ?Sized>(
        &'a self,
        condition: &'a SelectionIndependent<'q, Q>,
    ) -> impl Future<Output = Result<AsyncSubgraphNodes<'a, G::Cursor<'a>, N>, G::Error>> + Send + 'a
    where
        G: AsyncNodeSearch<Q>,
        N: Selection<G::NodeId> + Sync,
        E: Selection<G::EdgeId> + Sync,
        G::NodeId: Send,
        Q: 'a,
        'q: 'a,
    {
        // 实现时同步完成选择及底层 Future 创建，不额外跨 await 捕获身份。
        let (graph, selection, _) = self.selection_parts();
        let pending = graph.search_nodes(condition.condition());
        async move {
            Ok(AsyncSubgraphNodes {
                active: Some(pending.await?),
                selection,
            })
        }
    }
}
