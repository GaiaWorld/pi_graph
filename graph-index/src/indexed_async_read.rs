//! 借用整个内存索引图的异步读取视图，不复制或暴露底层可写图。
#[path = "indexed_async_read_inner.rs"]
mod indexed_async_read_inner;
use crate::{collection::IndexCollection, IndexedGraph};
use graph_core::GraphBase;
impl<M, W, NS, ES> graph_core::AsyncNodeIds
    for IndexedAsyncRead<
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
    type Error = std::convert::Infallible;
    type Cursor<'a>
        = IndexedSearchCursor<
        <graph_storage::SparseGraph<M, W> as graph_core::NodeIds>::NodeIds<'a>,
        std::convert::Infallible,
    >
    where
        Self: 'a;
    /// # 用途
    /// self 为稳定索引图视图；枚举全部可见身份，每身份一次，顺序同 Sparse 源图。
    /// 不读取权重或索引，Invalid 不阻止；创建立即就绪，不物化全图，游标无逐项错误。
    fn node_ids(
        &self,
    ) -> impl std::future::Future<Output = Result<Self::Cursor<'_>, Self::Error>> + Send {
        self.all_node_ids_inner()
    }
}
impl<M, W, NS, ES> graph_core::AsyncEdgeIds
    for IndexedAsyncRead<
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
    type Error = std::convert::Infallible;
    type Cursor<'a>
        = IndexedSearchCursor<
        <graph_storage::SparseGraph<M, W> as graph_core::EdgeIds>::EdgeIds<'a>,
        std::convert::Infallible,
    >
    where
        Self: 'a;
    /// # 用途
    /// self 为稳定索引图视图；枚举全部可见身份，每身份一次，顺序同 Sparse 源图。
    /// 不读取权重或索引，Invalid 不阻止；创建立即就绪，不物化全图，游标无逐项错误。
    fn edge_ids(
        &self,
    ) -> impl std::future::Future<Output = Result<Self::Cursor<'_>, Self::Error>> + Send {
        self.all_edge_ids_inner()
    }
}

/// # 用途
/// 固定源图和索引的借用期；调用方不得通过内部可变性修改相关属性。
pub struct IndexedAsyncRead<'g, G, N, E>
where
    G: GraphBase + Sync,
    N: IndexCollection<G> + Sync,
    E: IndexCollection<G> + Sync,
    N::Config: Sync,
    E::Config: Sync,
{
    /// 借用整个协调层，不公开原图或写索引出口。
    indexed: &'g IndexedGraph<G, N, E>,
}
impl<'g, G, N, E> IndexedAsyncRead<'g, G, N, E>
where
    G: GraphBase + Sync,
    N: IndexCollection<G> + Sync,
    E: IndexCollection<G> + Sync,
    N::Config: Sync,
    E::Config: Sync,
{
    /// # 用途
    /// indexed 为稳定源图；只保存借用，不扫描或复制，Ready 在搜索准备时检查。
    pub fn new(indexed: &'g IndexedGraph<G, N, E>) -> Self {
        Self::new_inner(indexed)
    }
}
impl<G, N, E> GraphBase for IndexedAsyncRead<'_, G, N, E>
where
    G: GraphBase + Sync,
    N: IndexCollection<G> + Sync,
    E: IndexCollection<G> + Sync,
    N::Config: Sync,
    E::Config: Sync,
{
    type NodeId = G::NodeId;
    type EdgeId = G::EdgeId;
}
impl<M, W, NS, ES> graph_core::AsyncNodePresence
    for IndexedAsyncRead<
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
    type Error = std::convert::Infallible;
    /// # 用途
    /// self 为固定索引图视图，id 为本图身份；只读语义同底层 SparseGraph，失效沿用同步规则。
    /// 不依赖索引内容，Invalid 不阻止本原读取；轮询立即就绪，不修改，取消不交付。
    fn contains_node(
        &self,
        id: graph_storage::SparseNodeId,
    ) -> impl std::future::Future<Output = Result<bool, Self::Error>> + Send {
        self.contains_node_inner(id)
    }
}
impl<M, W, NS, ES> graph_core::AsyncEdgeEndpoints
    for IndexedAsyncRead<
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
    type Error = std::convert::Infallible;
    /// # 用途
    /// self 为固定索引图视图，id 为本图身份；只读语义同底层 SparseGraph，失效沿用同步规则。
    /// 不依赖索引内容，Invalid 不阻止本原读取；轮询立即就绪，不修改，取消不交付。
    fn endpoints(
        &self,
        id: graph_storage::SparseEdgeId,
    ) -> impl std::future::Future<
        Output = Result<
            Option<(graph_storage::SparseNodeId, graph_storage::SparseNodeId)>,
            Self::Error,
        >,
    > + Send {
        self.endpoints_inner(id)
    }
}
impl<M, W, NS, ES> graph_core::AsyncNodeAccess
    for IndexedAsyncRead<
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
    type Error = std::convert::Infallible;
    type Node = M;
    type NodeRef<'a>
        = graph_core::NodeReference<graph_storage::SparseNodeId, &'a M>
    where
        Self: 'a;
    /// # 用途
    /// self 为固定索引图视图，id 为本图身份；只读语义同底层 SparseGraph，失效沿用同步规则。
    /// 不依赖索引内容，Invalid 不阻止本原读取；轮询立即就绪，不修改，取消不交付。
    fn node(
        &self,
        id: graph_storage::SparseNodeId,
    ) -> impl std::future::Future<
        Output = Result<
            Option<graph_core::NodeReference<graph_storage::SparseNodeId, &'_ M>>,
            Self::Error,
        >,
    > + Send {
        self.node_inner(id)
    }
}
impl<M, W, NS, ES> graph_core::AsyncEdgeAccess
    for IndexedAsyncRead<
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
    type Error = std::convert::Infallible;
    type Edge = W;
    type EdgeRef<'a>
        = graph_core::EdgeReference<graph_storage::SparseNodeId, graph_storage::SparseEdgeId, &'a W>
    where
        Self: 'a;
    /// # 用途
    /// self 为固定索引图视图，id 为本图身份；只读语义同底层 SparseGraph，失效沿用同步规则。
    /// 不依赖索引内容，Invalid 不阻止本原读取；轮询立即就绪，不修改，取消不交付。
    fn edge(
        &self,
        id: graph_storage::SparseEdgeId,
    ) -> impl std::future::Future<
        Output = Result<
            Option<
                graph_core::EdgeReference<
                    graph_storage::SparseNodeId,
                    graph_storage::SparseEdgeId,
                    &'_ W,
                >,
            >,
            Self::Error,
        >,
    > + Send {
        self.edge_inner(id)
    }
}
impl<M, W, NS, ES> graph_core::AsyncOutEdges
    for IndexedAsyncRead<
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
    type Error = std::convert::Infallible;
    type Cursor<'a>
        = graph_storage::SparseAsyncMatches<
        <graph_storage::SparseGraph<M, W> as graph_core::OutEdges>::OutEdges<'a>,
    >
    where
        Self: 'a;
    /// # 用途
    /// self 为固定视图，node 为本图身份；不依赖索引，失效为空，顺序沿用 Sparse 邻接。
    /// 创建不消费邻接、不物化，轮询立即就绪；多游标可共存，取消不消费。
    fn out_edges(
        &self,
        node: graph_storage::SparseNodeId,
    ) -> impl std::future::Future<Output = Result<Self::Cursor<'_>, Self::Error>> + Send {
        self.out_edges_inner(node)
    }
}
impl<M, W, NS, ES> graph_core::AsyncInEdges
    for IndexedAsyncRead<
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
    type Error = std::convert::Infallible;
    type Cursor<'a>
        = graph_storage::SparseAsyncMatches<
        <graph_storage::SparseGraph<M, W> as graph_core::InEdges>::InEdges<'a>,
    >
    where
        Self: 'a;
    /// # 用途
    /// self 为固定视图，node 为本图身份；不依赖索引，失效为空，顺序沿用 Sparse 邻接。
    /// 创建不消费邻接、不物化，轮询立即就绪；多游标可共存，取消不消费。
    fn in_edges(
        &self,
        node: graph_storage::SparseNodeId,
    ) -> impl std::future::Future<Output = Result<Self::Cursor<'_>, Self::Error>> + Send {
        self.in_edges_inner(node)
    }
}
impl<M, W, NS, ES> graph_core::AsyncOutNeighbors
    for IndexedAsyncRead<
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
    type Error = std::convert::Infallible;
    type Cursor<'a>
        = graph_storage::SparseAsyncMatches<
        <graph_storage::SparseGraph<M, W> as graph_core::OutNeighbors>::OutNeighbors<'a>,
    >
    where
        Self: 'a;
    /// # 用途
    /// self 为固定视图，node 为本图身份；不依赖索引，失效为空，顺序沿用 Sparse 邻接。
    /// 创建不消费邻接、不物化，轮询立即就绪；多游标可共存，取消不消费。
    fn out_neighbors(
        &self,
        node: graph_storage::SparseNodeId,
    ) -> impl std::future::Future<Output = Result<Self::Cursor<'_>, Self::Error>> + Send {
        self.out_neighbors_inner(node)
    }
}
impl<M, W, NS, ES, Q> graph_core::AsyncNodeSearch<Q>
    for IndexedAsyncRead<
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
    Q: crate::ExecuteQuery<M, graph_storage::SparseNodeId, NS> + Sync,
{
    type Error = crate::SyncIndexError;
    type Cursor<'a>
        =
        IndexedSearchCursor<std::vec::IntoIter<graph_storage::SparseNodeId>, crate::SyncIndexError>
    where
        Self: 'a,
        Q: 'a;
    /// # 用途
    /// self 为固定图及索引，query 为类型化条件；匹配、顺序与同步 NodeSearch 相同。
    /// 准备检查 Ready，Invalid 返回原错误而不扫描回退；可能物化结果，不修改源图。
    /// 轮询立即就绪，取消未轮询准备不执行搜索，已启动操作由查询组合器持有。
    fn search_nodes<'a>(
        &'a self,
        query: &'a Q,
    ) -> impl std::future::Future<Output = Result<Self::Cursor<'a>, Self::Error>> + Send + 'a {
        self.search_nodes_inner(query)
    }
}
impl<M, W, NS, ES, Q> graph_core::AsyncEdgeSearch<Q>
    for IndexedAsyncRead<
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
    Q: crate::ExecuteQuery<W, graph_storage::SparseEdgeId, ES> + Sync,
{
    type Error = crate::SyncIndexError;
    type Cursor<'a>
        =
        IndexedSearchCursor<std::vec::IntoIter<graph_storage::SparseEdgeId>, crate::SyncIndexError>
    where
        Self: 'a,
        Q: 'a;
    /// # 用途
    /// self 为固定图及索引，query 为类型化条件；匹配、顺序与同步 EdgeSearch 相同。
    /// 准备检查 Ready，Invalid 返回原错误而不扫描回退；可能物化结果，不修改源图。
    /// 轮询立即就绪，取消未轮询准备不执行搜索，已启动操作由查询组合器持有。
    fn search_edges<'a>(
        &'a self,
        query: &'a Q,
    ) -> impl std::future::Future<Output = Result<Self::Cursor<'a>, Self::Error>> + Send + 'a {
        self.search_edges_inner(query)
    }
}
impl<M, W, NS, ES, Q> graph_core::AsyncAdjacentEdgeSearch<Q>
    for IndexedAsyncRead<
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
    Q: crate::ExecuteQuery<W, graph_storage::SparseEdgeId, ES> + Sync,
{
    type Error = crate::SyncIndexError;
    type Cursor<'a>
        =
        IndexedSearchCursor<std::vec::IntoIter<graph_storage::SparseEdgeId>, crate::SyncIndexError>
    where
        Self: 'a,
        Q: 'a;
    /// # 用途
    /// self 为固定图及索引，query 为类型化条件，anchor 和 direction 限定邻接域；匹配、顺序与同步 AdjacentEdgeSearch 相同。
    /// 准备检查 Ready，Invalid 返回原错误而不扫描回退；可能物化结果，不修改源图。
    /// 轮询立即就绪，取消未轮询准备不执行搜索，已启动操作由查询组合器持有。
    fn search_adjacent_edges<'a>(
        &'a self,
        anchor: graph_storage::SparseNodeId,
        direction: graph_core::EdgeDirection,
        query: &'a Q,
    ) -> impl std::future::Future<Output = Result<Self::Cursor<'a>, Self::Error>> + Send + 'a {
        self.search_adjacent_edges_inner(anchor, direction, query)
    }
}
/// # 用途
/// 保存已准备结果，保留准备错误类型以供链级组合，不产生逐项错误。
pub struct IndexedSearchCursor<I, E> {
    /// 尚未耗尽的结果，None 表示永久耗尽。
    iter: Option<I>,
    /// 仅关联错误类型，不持有 E。
    error: std::marker::PhantomData<fn() -> E>,
}
impl<I: Iterator + Send, E> graph_core::AsyncCursor for IndexedSearchCursor<I, E> {
    type Item = I::Item;
    type Error = E;
    /// # 用途
    /// self 为已准备结果；立即就绪，首次 None 释放迭代器；取消未轮询推进不消费。
    fn next(&mut self) -> impl std::future::Future<Output = Result<Option<I::Item>, E>> + Send {
        // 设计已确认：无 iter 则 None；否则推进一次，Some 同次 poll 交付，None 移除 iter。
        self.next_inner()
    }
}
