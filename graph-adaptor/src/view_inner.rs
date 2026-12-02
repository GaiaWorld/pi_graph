//! 视图的配对实现；核心结构与字段真实定义在父壳。
use super::*;

impl<G, F> EdgeFiltered<G, F> {
    pub(crate) fn filter_parts(&self) -> (&G, &F) {
        (&self.graph, &self.predicate)
    }
}

impl<'a, I, F> FilterEdges<'a, I, F> {
    pub(crate) fn from_candidates(iter: I, predicate: &'a F) -> Self {
        Self { iter, predicate }
    }
}
impl<G, F> EdgeFiltered<G, F>
where
    G: AsyncNodeIds,
    F: Fn(G::EdgeId) -> bool + Sync,
{
    pub(super) fn filtered_async_node_ids_inner(
        &self,
    ) -> impl std::future::Future<Output = Result<G::Cursor<'_>, G::Error>> + Send {
        self.graph.node_ids()
    }
}
impl<G, F> EdgeFiltered<G, F>
where
    G: AsyncEdgeIds,
    F: Fn(G::EdgeId) -> bool + Sync,
    G::EdgeId: Send,
{
    pub(super) fn filtered_async_edge_ids_inner(
        &self,
    ) -> impl std::future::Future<
        Output = Result<crate::AsyncFilteredEdges<'_, G::Cursor<'_>, F>, G::Error>,
    > + Send {
        let pending = self.graph.edge_ids();
        async move {
            Ok(crate::AsyncFilteredEdges::from_candidates(
                pending.await?,
                &self.predicate,
            ))
        }
    }
}
impl<G, F> EdgeFiltered<G, F>
where
    G: AsyncOutEdges,
    F: Fn(G::EdgeId) -> bool + Sync,
    G::EdgeId: Send,
{
    pub(super) fn filtered_async_out_edges_inner(
        &self,
        id: G::NodeId,
    ) -> impl std::future::Future<
        Output = Result<crate::AsyncFilteredEdges<'_, G::Cursor<'_>, F>, G::Error>,
    > + Send {
        let pending = self.graph.out_edges(id);
        async move {
            Ok(crate::AsyncFilteredEdges::from_candidates(
                pending.await?,
                &self.predicate,
            ))
        }
    }
}
impl<G, F> EdgeFiltered<G, F>
where
    G: AsyncInEdges,
    F: Fn(G::EdgeId) -> bool + Sync,
    G::EdgeId: Send,
{
    pub(super) fn filtered_async_in_edges_inner(
        &self,
        id: G::NodeId,
    ) -> impl std::future::Future<
        Output = Result<crate::AsyncFilteredEdges<'_, G::Cursor<'_>, F>, G::Error>,
    > + Send {
        let pending = self.graph.in_edges(id);
        async move {
            Ok(crate::AsyncFilteredEdges::from_candidates(
                pending.await?,
                &self.predicate,
            ))
        }
    }
}
impl<G, F> EdgeFiltered<G, F>
where
    G: AsyncNodePresence,
    F: Fn(G::EdgeId) -> bool + Sync,
{
    pub(super) fn filtered_async_contains_node_inner(
        &self,
        id: G::NodeId,
    ) -> impl std::future::Future<Output = Result<bool, G::Error>> + Send + use<'_, G, F> {
        // 实现时同步判断边选择并启动底层 Send Future，避免额外跨 await 捕获身份。
        self.graph.contains_node(id)
    }
}
impl<G, F> EdgeFiltered<G, F>
where
    G: AsyncEdgeEndpoints,
    F: Fn(G::EdgeId) -> bool + Sync,
{
    pub(super) fn filtered_async_endpoints_inner(
        &self,
        id: G::EdgeId,
    ) -> impl std::future::Future<Output = Result<Option<(G::NodeId, G::NodeId)>, G::Error>>
           + Send
           + use<'_, G, F> {
        // 实现时同步判断边选择并启动底层 Send Future，避免额外跨 await 捕获身份。
        let pending = (self.predicate)(id).then(|| self.graph.endpoints(id));
        async move {
            match pending {
                Some(pending) => pending.await,
                None => Ok(None),
            }
        }
    }
}
impl<G, F> EdgeFiltered<G, F>
where
    G: AsyncNodeAccess,
    F: Fn(G::EdgeId) -> bool + Sync,
{
    pub(super) fn filtered_async_node_inner(
        &self,
        id: G::NodeId,
    ) -> impl std::future::Future<Output = Result<Option<G::NodeRef<'_>>, G::Error>> + Send {
        // 实现时同步判断边选择并启动底层 Send Future，避免额外跨 await 捕获身份。
        self.graph.node(id)
    }
}
impl<G, F> EdgeFiltered<G, F>
where
    G: AsyncEdgeAccess,
    F: Fn(G::EdgeId) -> bool + Sync,
{
    pub(super) fn filtered_async_edge_inner(
        &self,
        id: G::EdgeId,
    ) -> impl std::future::Future<Output = Result<Option<G::EdgeRef<'_>>, G::Error>> + Send {
        // 实现时同步判断边选择并启动底层 Send Future，避免额外跨 await 捕获身份。
        let pending = (self.predicate)(id).then(|| self.graph.edge(id));
        async move {
            match pending {
                Some(pending) => pending.await,
                None => Ok(None),
            }
        }
    }
}

impl<R> ReversedEdgeRef<R> {
    pub(super) fn inner_project<P>(&self) -> Option<<R as Project<P>>::Output<'_>>
    where
        R: Project<P>,
    {
        self.reference.project()
    }
}
impl<G: AsyncNodeAccess> Reversed<G> {
    pub(super) fn async_node_inner(
        &self,
        id: G::NodeId,
    ) -> impl std::future::Future<Output = Result<Option<G::NodeRef<'_>>, G::Error>> + Send {
        // 实现时在同步阶段把身份交给底层 Send Future，不额外跨 await 保存身份。
        self.graph.node(id)
    }
}
impl<G: AsyncEdgeAccess> Reversed<G> {
    pub(super) fn async_edge_inner(
        &self,
        id: G::EdgeId,
    ) -> impl std::future::Future<Output = Result<Option<ReversedEdgeRef<G::EdgeRef<'_>>>, G::Error>>
           + Send {
        // 实现时同步取得底层读取 Future，再 await 并包装访问对象，保留唯一 Guard。
        let pending = self.graph.edge(id);
        async move {
            Ok(pending
                .await?
                .map(|reference| ReversedEdgeRef { reference }))
        }
    }
}
impl<G: AsyncNodeIds> Reversed<G> {
    pub(super) async fn async_node_ids_inner(&self) -> Result<G::Cursor<'_>, G::Error> {
        self.graph.node_ids().await
    }
}
impl<G: AsyncEdgeIds> Reversed<G> {
    pub(super) async fn async_edge_ids_inner(&self) -> Result<G::Cursor<'_>, G::Error> {
        self.graph.edge_ids().await
    }
}
impl<G: AsyncInEdges> Reversed<G> {
    pub(super) fn async_out_edges_inner(
        &self,
        id: G::NodeId,
    ) -> impl std::future::Future<Output = Result<G::Cursor<'_>, G::Error>> + Send {
        // 实现时须在同步调用阶段把身份交给底层返回的 Send Future，不能额外捕获非 Send 身份。
        self.graph.in_edges(id)
    }
}
impl<G: AsyncOutEdges> Reversed<G> {
    pub(super) fn async_in_edges_inner(
        &self,
        id: G::NodeId,
    ) -> impl std::future::Future<Output = Result<G::Cursor<'_>, G::Error>> + Send {
        // 实现时须在同步调用阶段把身份交给底层返回的 Send Future，不能额外捕获非 Send 身份。
        self.graph.out_edges(id)
    }
}
impl<G: AsyncNodePresence> Reversed<G> {
    pub(super) fn async_contains_node_inner(
        &self,
        id: G::NodeId,
    ) -> impl std::future::Future<Output = Result<bool, G::Error>> + Send + use<'_, G> {
        // 实现时须在同步调用阶段把身份交给底层返回的 Send Future，不能额外捕获非 Send 身份。
        self.graph.contains_node(id)
    }
}
impl<G: AsyncEdgeEndpoints> Reversed<G>
where
    G::NodeId: Send,
{
    pub(super) fn async_endpoints_inner(
        &self,
        id: G::EdgeId,
    ) -> impl std::future::Future<Output = Result<Option<(G::NodeId, G::NodeId)>, G::Error>>
           + Send
           + use<'_, G> {
        let pending = self.graph.endpoints(id);
        async move { Ok(pending.await?.map(|(source, target)| (target, source))) }
    }
}

impl<G: NodePresence> Reversed<G> {
    pub(super) fn inner_contains_node(&self, id: G::NodeId) -> bool {
        self.graph.contains_node(id)
    }
}
impl<G: NodePresence, F> EdgeFiltered<G, F> {
    pub(super) fn inner_contains_node(&self, id: G::NodeId) -> bool {
        self.graph.contains_node(id)
    }
}
impl<'a, G: EdgeEndpoints + ?Sized, I: Iterator<Item = G::EdgeId>> EdgeNeighbors<'a, G, I> {
    pub(super) fn inner_new(graph: &'a G, edges: I, incoming: bool) -> Self {
        Self {
            graph,
            edges,
            incoming,
        }
    }
}

impl<G: NodeIndexable> Reversed<G> {
    pub(super) fn inner_node_bound(&self) -> usize {
        self.graph.node_bound()
    }
    pub(super) fn inner_to_index(&self, _node: G::NodeId) -> usize {
        self.graph.to_index(_node)
    }
    pub(super) fn inner_node_at_index(&self, _index: usize) -> Option<G::NodeId> {
        self.graph.node_at_index(_index)
    }
}
impl<G: Visitable> Reversed<G> {
    pub(super) fn inner_visit_map(&self) -> G::Map {
        self.graph.visit_map()
    }
}

impl<G: DenseNodeIndex> Reversed<G> {
    pub(super) fn inner_node_count(&self) -> usize {
        self.graph.node_count()
    }
    pub(super) fn inner_to_dense(&self, _id: G::NodeId) -> Option<usize> {
        self.graph.to_dense(_id)
    }
    pub(super) fn inner_node_at_dense(&self, _index: usize) -> Option<G::NodeId> {
        self.graph.node_at_dense(_index)
    }
}

impl<G: NodeIndexable, F> EdgeFiltered<G, F> {
    pub(super) fn inner_node_bound(&self) -> usize {
        self.graph.node_bound()
    }
    pub(super) fn inner_to_index(&self, _node: G::NodeId) -> usize {
        self.graph.to_index(_node)
    }
    pub(super) fn inner_node_at_index(&self, _index: usize) -> Option<G::NodeId> {
        self.graph.node_at_index(_index)
    }
}
impl<G: Visitable, F> EdgeFiltered<G, F> {
    pub(super) fn inner_visit_map(&self) -> G::Map {
        self.graph.visit_map()
    }
}

impl<G: DenseNodeIndex, F> EdgeFiltered<G, F> {
    pub(super) fn inner_node_count(&self) -> usize {
        self.graph.node_count()
    }
    pub(super) fn inner_to_dense(&self, _id: G::NodeId) -> Option<usize> {
        self.graph.to_dense(_id)
    }
    pub(super) fn inner_node_at_dense(&self, _index: usize) -> Option<G::NodeId> {
        self.graph.node_at_dense(_index)
    }
}

impl<R: EdgeRef> ReversedEdgeRef<R> {
    pub(super) fn inner_id(&self) -> R::EdgeId {
        self.reference.id()
    }
    pub(super) fn inner_source(&self) -> R::NodeId {
        self.reference.target()
    }
    pub(super) fn inner_target(&self) -> R::NodeId {
        self.reference.source()
    }
    pub(super) fn inner_weight(&self) -> &R::Weight {
        self.reference.weight()
    }
}

impl<G> Reversed<G> {
    pub(super) fn inner_new(graph: G) -> Self {
        Self { graph }
    }
}

impl<G, F> EdgeFiltered<G, F> {
    pub(super) fn inner_new(graph: G, predicate: F) -> Self {
        Self { graph, predicate }
    }
}

impl<G: NodeIds> Reversed<G> {
    pub(super) fn inner_node_ids(&self) -> <Self as NodeIds>::NodeIds<'_> {
        self.graph.node_ids()
    }
}

impl<G: EdgeIds> Reversed<G> {
    pub(super) fn inner_edge_ids(&self) -> <Self as EdgeIds>::EdgeIds<'_> {
        self.graph.edge_ids()
    }
}

impl<G: InNeighbors> Reversed<G> {
    pub(super) fn inner_out_neighbors(
        &self,
        node: <Self as GraphBase>::NodeId,
    ) -> <Self as OutNeighbors>::OutNeighbors<'_> {
        self.graph.in_neighbors(node)
    }
}

impl<G: OutNeighbors> Reversed<G> {
    pub(super) fn inner_in_neighbors(
        &self,
        node: <Self as GraphBase>::NodeId,
    ) -> <Self as InNeighbors>::InNeighbors<'_> {
        self.graph.out_neighbors(node)
    }
}

impl<G: InEdges> Reversed<G> {
    pub(super) fn inner_out_edges(
        &self,
        node: <Self as GraphBase>::NodeId,
    ) -> <Self as OutEdges>::OutEdges<'_> {
        self.graph.in_edges(node)
    }
}

impl<G: OutEdges> Reversed<G> {
    pub(super) fn inner_in_edges(
        &self,
        node: <Self as GraphBase>::NodeId,
    ) -> <Self as InEdges>::InEdges<'_> {
        self.graph.out_edges(node)
    }
}

impl<G: EdgeEndpoints> Reversed<G> {
    pub(super) fn inner_endpoints(
        &self,
        edge: <Self as GraphBase>::EdgeId,
    ) -> Option<(<Self as GraphBase>::NodeId, <Self as GraphBase>::NodeId)> {
        self.graph
            .endpoints(edge)
            .map(|(source, target)| (target, source))
    }
}

impl<G: NodeAccess> Reversed<G> {
    pub(super) fn inner_node(
        &self,
        id: <Self as GraphBase>::NodeId,
    ) -> Option<<Self as NodeAccess>::NodeRef<'_>> {
        self.graph.node(id)
    }
}

impl<G: EdgeAccess> Reversed<G> {
    pub(super) fn inner_edge(
        &self,
        id: <Self as GraphBase>::EdgeId,
    ) -> Option<<Self as EdgeAccess>::EdgeRef<'_>> {
        self.graph
            .edge(id)
            .map(|reference| ReversedEdgeRef { reference })
    }
}

impl<G: NodeIds, F> EdgeFiltered<G, F> {
    pub(super) fn inner_node_ids(&self) -> <Self as NodeIds>::NodeIds<'_> {
        self.graph.node_ids()
    }
}

impl<G: NodeAccess, F> EdgeFiltered<G, F> {
    pub(super) fn inner_node(
        &self,
        id: <Self as GraphBase>::NodeId,
    ) -> Option<<Self as NodeAccess>::NodeRef<'_>> {
        self.graph.node(id)
    }
}

impl<G: EdgeAccess, F: Fn(G::EdgeId) -> bool> EdgeFiltered<G, F> {
    pub(super) fn inner_edge(
        &self,
        id: <Self as GraphBase>::EdgeId,
    ) -> Option<<Self as EdgeAccess>::EdgeRef<'_>> {
        if (self.predicate)(id) {
            self.graph.edge(id)
        } else {
            None
        }
    }
}

impl<G: EdgeEndpoints, F: Fn(G::EdgeId) -> bool> EdgeFiltered<G, F> {
    pub(super) fn inner_endpoints(
        &self,
        id: <Self as GraphBase>::EdgeId,
    ) -> Option<(<Self as GraphBase>::NodeId, <Self as GraphBase>::NodeId)> {
        if (self.predicate)(id) {
            self.graph.endpoints(id)
        } else {
            None
        }
    }
}

impl<I: Iterator, F: Fn(I::Item) -> bool> FilterEdges<'_, I, F>
where
    I::Item: Copy,
{
    pub(super) fn inner_next(&mut self) -> Option<<Self as Iterator>::Item> {
        self.iter.find(|id| (self.predicate)(*id))
    }
}

impl<G: EdgeEndpoints + ?Sized, I: Iterator<Item = G::EdgeId>> EdgeNeighbors<'_, G, I> {
    pub(super) fn inner_next(&mut self) -> Option<<Self as Iterator>::Item> {
        for edge in self.edges.by_ref() {
            if let Some((source, target)) = self.graph.endpoints(edge) {
                return Some(if self.incoming { source } else { target });
            }
        }
        None
    }
}

impl<G: EdgeIds, F: Fn(G::EdgeId) -> bool> EdgeFiltered<G, F> {
    pub(super) fn inner_edge_ids(&self) -> <Self as EdgeIds>::EdgeIds<'_> {
        FilterEdges {
            iter: self.graph.edge_ids(),
            predicate: &self.predicate,
        }
    }
}

impl<G: OutEdges, F: Fn(G::EdgeId) -> bool> EdgeFiltered<G, F> {
    pub(super) fn inner_out_edges(
        &self,
        node: <Self as GraphBase>::NodeId,
    ) -> <Self as OutEdges>::OutEdges<'_> {
        FilterEdges {
            iter: self.graph.out_edges(node),
            predicate: &self.predicate,
        }
    }
}

impl<G: InEdges, F: Fn(G::EdgeId) -> bool> EdgeFiltered<G, F> {
    pub(super) fn inner_in_edges(
        &self,
        node: <Self as GraphBase>::NodeId,
    ) -> <Self as InEdges>::InEdges<'_> {
        FilterEdges {
            iter: self.graph.in_edges(node),
            predicate: &self.predicate,
        }
    }
}

impl<G: OutEdges + EdgeEndpoints, F: Fn(G::EdgeId) -> bool> EdgeFiltered<G, F> {
    pub(super) fn inner_out_neighbors(
        &self,
        node: <Self as GraphBase>::NodeId,
    ) -> <Self as OutNeighbors>::OutNeighbors<'_> {
        EdgeNeighbors::new(&self.graph, self.out_edges(node), false)
    }
}

impl<G: InEdges + EdgeEndpoints, F: Fn(G::EdgeId) -> bool> EdgeFiltered<G, F> {
    pub(super) fn inner_in_neighbors(
        &self,
        node: <Self as GraphBase>::NodeId,
    ) -> <Self as InNeighbors>::InNeighbors<'_> {
        EdgeNeighbors::new(&self.graph, self.in_edges(node), true)
    }
}
