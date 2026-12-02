//! 子图异步节点能力，选择判定不要求取得权重。
#[path = "async_subgraph_inner.rs"]
mod async_subgraph_inner;
use crate::{Selection, SelectionIndependent, Subgraph};
use graph_core::{AsyncCursor, AsyncNodeAccess, AsyncNodeIds, AsyncNodePresence, AsyncNodeSearch};
use std::future::Future;
impl<G, N, E> graph_core::AsyncEdgeEndpoints for Subgraph<G, N, E>
where
    G: graph_core::AsyncEdgeEndpoints,
    N: Selection<G::NodeId> + Sync,
    E: Selection<G::EdgeId> + Sync,
{
    type Error = G::Error;
    /// # 用途
    /// self 为稳定子图，edge 为原边身份；边选择拒绝返回 None 且不启动底层读取。
    /// 通过后读取端点，缺失或任一端点隐藏返回 None；读取失败原样 Err，不伪装成隐藏。
    /// 方向保持底层视图含义，不修改图；取消不交付结果，资源回收沿用底层。
    fn endpoints(
        &self,
        edge: Self::EdgeId,
    ) -> impl Future<Output = Result<Option<(Self::NodeId, Self::NodeId)>, Self::Error>> + Send
    {
        // 设计已确认：同步检查边选择并取得底层 Future；等待后对双端点作节点选择判定。
        self.subgraph_async_endpoints_inner(edge)
    }
}
impl<G, N, E> graph_core::AsyncEdgeAccess for Subgraph<G, N, E>
where
    G: graph_core::AsyncEdgeAccess,
    N: Selection<G::NodeId> + Sync,
    E: Selection<G::EdgeId> + Sync,
{
    type Error = G::Error;
    type Edge = G::Edge;
    type EdgeRef<'a>
        = G::EdgeRef<'a>
    where
        Self: 'a;
    /// # 用途
    /// self 为稳定子图，id 为原边身份；选择拒绝不读取，否则取得边对象并检查其双端点选择。
    /// 对象缺失或端点隐藏返回 None 并释放对象；读取错误原样传播，不另读端点、不复制 Guard。
    /// 成功保留底层 Project 和方向；取消和对象共存限制沿用底层，不修改图。
    fn edge(
        &self,
        id: Self::EdgeId,
    ) -> impl Future<Output = Result<Option<Self::EdgeRef<'_>>, Self::Error>> + Send {
        // 设计已确认：同步检查边选择并启动底层 edge；Some 从对象读取端点，隐藏立即释放，否则交付。
        self.subgraph_async_edge_inner(id)
    }
}
/// # 用途
/// 按节点选择筛选底层身份游标，保持顺序；不把选择通过当作存在性证明。
pub struct AsyncSubgraphNodes<'a, R, N> {
    /// 当前唯一游标，首错或耗尽时释放，None 表示永久终止。
    active: Option<R>,
    /// 借稳定节点选择器，覆盖游标使用期。
    selection: &'a N,
}
impl<R, N> AsyncCursor for AsyncSubgraphNodes<'_, R, N>
where
    R: AsyncCursor,
    R::Item: Copy + Send,
    N: Selection<R::Item> + Sync,
{
    type Item = R::Item;
    type Error = R::Error;
    /// # 用途
    /// self 等待底层身份，再同步判定；选中同次 poll 交付，拒绝继续，不读取节点属性。
    /// 取消保留底层游标进度；首错原样报告一次后释放游标并永久耗尽，谓词 panic 不保证恢复。
    fn next(&mut self) -> impl Future<Output = Result<Option<Self::Item>, Self::Error>> + Send {
        // 设计已确认：无 active 则 None；等待底层 next，Some 同步 selection.contains 并交付或继续。
        // Err/None 先移除 active，再报告；不跨挂起点暂存已读身份，不预取下一匹配。
        self.next_inner()
    }
}
impl<G, N, E> AsyncNodeIds for Subgraph<G, N, E>
where
    G: AsyncNodeIds,
    N: Selection<G::NodeId> + Sync,
    E: Selection<G::EdgeId> + Sync,
    G::NodeId: Send,
{
    type Error = G::Error;
    type Cursor<'a>
        = AsyncSubgraphNodes<'a, G::Cursor<'a>, N>
    where
        Self: 'a;
    /// # 用途
    /// self 为稳定子图；枚举源图可见节点后按选择过滤，包含选中的孤立节点。
    /// 不求值边选择，不复制数据；错误原样传播，取消与资源共存沿用底层，不修改图。
    fn node_ids<'a>(
        &'a self,
    ) -> impl Future<Output = Result<Self::Cursor<'a>, Self::Error>> + Send + 'a {
        self.subgraph_async_node_ids_inner()
    }
}
impl<G, N, E> AsyncNodePresence for Subgraph<G, N, E>
where
    G: AsyncNodePresence,
    N: Selection<G::NodeId> + Sync,
    E: Selection<G::EdgeId> + Sync,
{
    type Error = G::Error;
    /// # 用途
    /// self 为稳定子图；id 为原节点身份，选择拒绝直接返回 false 且不启动底层读取；通过再读取。
    /// 不求值边选择，不复制数据；错误原样传播，取消与资源共存沿用底层，不修改图。
    fn contains_node<'a>(
        &'a self,
        id: Self::NodeId,
    ) -> impl Future<Output = Result<bool, Self::Error>> + Send + 'a {
        self.subgraph_async_contains_node_inner(id)
    }
}
impl<G, N, E> AsyncNodeAccess for Subgraph<G, N, E>
where
    G: AsyncNodeAccess,
    N: Selection<G::NodeId> + Sync,
    E: Selection<G::EdgeId> + Sync,
{
    type Error = G::Error;
    type Node = G::Node;
    type NodeRef<'a>
        = G::NodeRef<'a>
    where
        Self: 'a;
    /// # 用途
    /// self 为稳定子图；id 为原节点身份，选择拒绝直接返回 None 且不启动底层读取；通过再读取。
    /// 不求值边选择，不复制数据；错误原样传播，取消与资源共存沿用底层，不修改图。
    fn node<'a>(
        &'a self,
        id: Self::NodeId,
    ) -> impl Future<Output = Result<Option<Self::NodeRef<'a>>, Self::Error>> + Send + 'a {
        self.subgraph_async_node_inner(id)
    }
}
impl<'q, G, N, E, Q: ?Sized> AsyncNodeSearch<SelectionIndependent<'q, Q>> for Subgraph<G, N, E>
where
    G: AsyncNodeSearch<Q>,
    N: Selection<G::NodeId> + Sync,
    E: Selection<G::EdgeId> + Sync,
    G::NodeId: Send,
{
    type Error = G::Error;
    type Cursor<'a>
        = AsyncSubgraphNodes<'a, G::Cursor<'a>, N>
    where
        Self: 'a,
        SelectionIndependent<'q, Q>: 'a;
    /// # 用途
    /// self 为稳定子图；condition 明确保证选择无关，按底层条件搜索后节点选择过滤。
    /// 不求值边选择，不复制数据；错误原样传播，取消与资源共存沿用底层，不修改图。
    fn search_nodes<'a>(
        &'a self,
        condition: &'a SelectionIndependent<'q, Q>,
    ) -> impl Future<Output = Result<Self::Cursor<'a>, Self::Error>> + Send + 'a {
        self.subgraph_async_search_nodes_inner(condition)
    }
}
