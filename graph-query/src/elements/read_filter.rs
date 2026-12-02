//! 当前元素谓词过滤：保留位置与原上下文，不要求 Clone。
#[path = "read_filter_inner.rs"]
mod traversal_read_filter_inner;
use crate::*;
use graph_core::{AsyncEdgeAccess, AsyncNodeAccess, EdgeAccess, NodeAccess};
use std::future::Future;
/// # 用途
/// 直接借元素和原上下文判定，不修改图，不克隆上下文；通过时交付原项。
pub struct NodeReadFilter<'g, G, T, F>
where
    G: NodeAccess + ?Sized + 'g,
    T: Traversal,
{
    /// 同一固定视图。
    view: &'g G,
    /// 原输入及谓词，终止时释放。
    active: Option<(T, F)>,
}
/// # 用途
/// upstream 为固定视图node流，predicate 借访问对象与原上下文返回 bool。
/// true 交付原项，false 过滤不剪枝，Err 为 Execution；缺失为 MissingNode。
/// 重复输入逐条判定；首错或耗尽后永久停止；构造不读取。
pub fn filter_node<'g, G, T, F, E>(upstream: T, predicate: F) -> NodeReadFilter<'g, G, T, F>
where
    G: NodeAccess + ?Sized + 'g,
    T: Traversal<Position = NodePosition<G::NodeId>, Error = TraversalError<E>>
        + TraversalView<'g, Graph = G>,
    F: FnMut(&G::NodeRef<'g>, &T::Context) -> Result<bool, E>,
{
    traversal_read_filter_inner::filter_node(upstream, predicate)
}
impl<'g, G, T, F> TraversalView<'g> for NodeReadFilter<'g, G, T, F>
where
    G: NodeAccess + ?Sized + 'g,
    T: Traversal,
{
    type Graph = G;
    /// # 用途
    /// 返回 self 固定视图，不推进。
    fn view(&self) -> &'g G {
        self.view
    }
}
impl<'g, G, T, F, E> Traversal for NodeReadFilter<'g, G, T, F>
where
    G: NodeAccess + ?Sized + 'g,
    T: Traversal<Position = NodePosition<G::NodeId>, Error = TraversalError<E>>
        + TraversalView<'g, Graph = G>,
    F: FnMut(&G::NodeRef<'g>, &T::Context) -> Result<bool, E>,
{
    type Position = NodePosition<G::NodeId>;
    type Context = T::Context;
    type Error = TraversalError<E>;
    /// # 用途
    /// self 逐条读取并判定，false 继续，首错或耗尽释放输入及操作后永久结束。
    fn next(
        &mut self,
    ) -> Result<Option<Traverser<NodePosition<G::NodeId>, T::Context>>, TraversalError<E>> {
        // 设计已确认：循环取原项并在同一 view 取得访问对象。
        // 读取缺失报 MissingNode；上游错误原样传播，首错清理后终止。
        // predicate 借对象与上下文仅调用一次，true 释放对象交付原项，false 继续，不剪枝。
        self.next_inner()
    }
}
/// # 用途
/// 直接借元素和原上下文判定，不修改图，不克隆上下文；通过时交付原项。
pub struct AsyncNodeReadFilter<'g, G, T, F, M>
where
    G: AsyncNodeAccess + ?Sized + 'g,
    T: AsyncTraversal,
{
    /// 同一固定视图。
    view: &'g G,
    /// 原输入及谓词，终止时释放。
    active: Option<(T, F)>,
    /// 仅转换读取失败的映射。
    map_error: M,
    /// 读取进度；复用元素访问步骤的在途操作状态，不公开该内部状态。
    step: super::read::ReadStep<
        'g,
        NodePosition<G::NodeId>,
        T::Context,
        G::NodeRef<'g>,
        G::Error,
    >,
}
/// # 用途
/// upstream 为固定视图node流，predicate 借访问对象与原上下文返回 bool。
/// true 交付原项，false 过滤不剪枝，Err 为 Execution；缺失为 MissingNode。
/// 重复输入逐条判定；首错或耗尽后永久停止；构造不读取。map_error 仅转换读取失败；取消 next 保留原项与同一读取，谓词同步完成。
pub fn async_filter_node<'g, G, T, F, M, E>(
    upstream: T,
    predicate: F,
    map_error: M,
) -> AsyncNodeReadFilter<'g, G, T, F, M>
where
    G: AsyncNodeAccess + ?Sized + 'g,
    T: AsyncTraversal<Position = NodePosition<G::NodeId>, Error = TraversalError<E>>
        + TraversalView<'g, Graph = G>,
    F: FnMut(&G::NodeRef<'g>, &T::Context) -> Result<bool, E> + Send,
    G::NodeId: Send,
    M: FnMut(G::Error) -> E + Send,
{
    traversal_read_filter_inner::async_filter_node(upstream, predicate, map_error)
}
impl<'g, G, T, F, M> TraversalView<'g> for AsyncNodeReadFilter<'g, G, T, F, M>
where
    G: AsyncNodeAccess + ?Sized + 'g,
    T: AsyncTraversal,
{
    type Graph = G;
    /// # 用途
    /// 返回 self 固定视图，不推进。
    fn view(&self) -> &'g G {
        self.view
    }
}
impl<'g, G, T, F, M, E> AsyncTraversal for AsyncNodeReadFilter<'g, G, T, F, M>
where
    G: AsyncNodeAccess + ?Sized + 'g,
    T: AsyncTraversal<Position = NodePosition<G::NodeId>, Error = TraversalError<E>>
        + TraversalView<'g, Graph = G>,
    F: FnMut(&G::NodeRef<'g>, &T::Context) -> Result<bool, E> + Send,
    G::NodeId: Send,
    M: FnMut(G::Error) -> E + Send,
{
    type Position = NodePosition<G::NodeId>;
    type Context = T::Context;
    type Error = TraversalError<E>;
    /// # 用途
    /// self 逐条读取并判定，false 继续，首错或耗尽释放输入及操作后永久结束。
    fn next(
        &mut self,
    ) -> impl Future<
        Output = Result<Option<Traverser<NodePosition<G::NodeId>, T::Context>>, TraversalError<E>>,
    > + Send {
        // 设计已确认：Ready 取输入并保存 Reading 的原项和读取 Future 后等待；Pending 保留。
        // 读取缺失报 MissingNode；读取失败经 map_error 包装 Execution；上游错误原样传播，首错清理后终止。
        // predicate 借对象与上下文仅调用一次，true 释放对象交付原项，false 继续，不剪枝。
        self.next_inner()
    }
}
/// # 用途
/// 直接借元素和原上下文判定，不修改图，不克隆上下文；通过时交付原项。
pub struct EdgeReadFilter<'g, G, T, F>
where
    G: EdgeAccess + ?Sized + 'g,
    T: Traversal,
{
    /// 同一固定视图。
    view: &'g G,
    /// 原输入及谓词，终止时释放。
    active: Option<(T, F)>,
}
/// # 用途
/// upstream 为固定视图edge流，predicate 借访问对象与原上下文返回 bool。
/// true 交付原项，false 过滤不剪枝，Err 为 Execution；缺失为 MissingEdge。
/// 重复输入逐条判定；首错或耗尽后永久停止；构造不读取。
pub fn filter_edge<'g, G, T, F, E>(upstream: T, predicate: F) -> EdgeReadFilter<'g, G, T, F>
where
    G: EdgeAccess + ?Sized + 'g,
    T: Traversal<Position = EdgePosition<G::EdgeId>, Error = TraversalError<E>>
        + TraversalView<'g, Graph = G>,
    F: FnMut(&G::EdgeRef<'g>, &T::Context) -> Result<bool, E>,
{
    traversal_read_filter_inner::filter_edge(upstream, predicate)
}
impl<'g, G, T, F> TraversalView<'g> for EdgeReadFilter<'g, G, T, F>
where
    G: EdgeAccess + ?Sized + 'g,
    T: Traversal,
{
    type Graph = G;
    /// # 用途
    /// 返回 self 固定视图，不推进。
    fn view(&self) -> &'g G {
        self.view
    }
}
impl<'g, G, T, F, E> Traversal for EdgeReadFilter<'g, G, T, F>
where
    G: EdgeAccess + ?Sized + 'g,
    T: Traversal<Position = EdgePosition<G::EdgeId>, Error = TraversalError<E>>
        + TraversalView<'g, Graph = G>,
    F: FnMut(&G::EdgeRef<'g>, &T::Context) -> Result<bool, E>,
{
    type Position = EdgePosition<G::EdgeId>;
    type Context = T::Context;
    type Error = TraversalError<E>;
    /// # 用途
    /// self 逐条读取并判定，false 继续，首错或耗尽释放输入及操作后永久结束。
    fn next(
        &mut self,
    ) -> Result<Option<Traverser<EdgePosition<G::EdgeId>, T::Context>>, TraversalError<E>> {
        // 设计已确认：循环取原项并在同一 view 取得访问对象。
        // 读取缺失报 MissingEdge；上游错误原样传播，首错清理后终止。
        // predicate 借对象与上下文仅调用一次，true 释放对象交付原项，false 继续，不剪枝。
        self.next_inner()
    }
}
/// # 用途
/// 直接借元素和原上下文判定，不修改图，不克隆上下文；通过时交付原项。
pub struct AsyncEdgeReadFilter<'g, G, T, F, M>
where
    G: AsyncEdgeAccess + ?Sized + 'g,
    T: AsyncTraversal,
{
    /// 同一固定视图。
    view: &'g G,
    /// 原输入及谓词，终止时释放。
    active: Option<(T, F)>,
    /// 仅转换读取失败的映射。
    map_error: M,
    /// 读取进度；复用元素访问步骤的在途操作状态，不公开该内部状态。
    step: super::read::ReadStep<
        'g,
        EdgePosition<G::EdgeId>,
        T::Context,
        G::EdgeRef<'g>,
        G::Error,
    >,
}
/// # 用途
/// upstream 为固定视图edge流，predicate 借访问对象与原上下文返回 bool。
/// true 交付原项，false 过滤不剪枝，Err 为 Execution；缺失为 MissingEdge。
/// 重复输入逐条判定；首错或耗尽后永久停止；构造不读取。map_error 仅转换读取失败；取消 next 保留原项与同一读取，谓词同步完成。
pub fn async_filter_edge<'g, G, T, F, M, E>(
    upstream: T,
    predicate: F,
    map_error: M,
) -> AsyncEdgeReadFilter<'g, G, T, F, M>
where
    G: AsyncEdgeAccess + ?Sized + 'g,
    T: AsyncTraversal<Position = EdgePosition<G::EdgeId>, Error = TraversalError<E>>
        + TraversalView<'g, Graph = G>,
    F: FnMut(&G::EdgeRef<'g>, &T::Context) -> Result<bool, E> + Send,
    G::EdgeId: Send,
    M: FnMut(G::Error) -> E + Send,
{
    traversal_read_filter_inner::async_filter_edge(upstream, predicate, map_error)
}
impl<'g, G, T, F, M> TraversalView<'g> for AsyncEdgeReadFilter<'g, G, T, F, M>
where
    G: AsyncEdgeAccess + ?Sized + 'g,
    T: AsyncTraversal,
{
    type Graph = G;
    /// # 用途
    /// 返回 self 固定视图，不推进。
    fn view(&self) -> &'g G {
        self.view
    }
}
impl<'g, G, T, F, M, E> AsyncTraversal for AsyncEdgeReadFilter<'g, G, T, F, M>
where
    G: AsyncEdgeAccess + ?Sized + 'g,
    T: AsyncTraversal<Position = EdgePosition<G::EdgeId>, Error = TraversalError<E>>
        + TraversalView<'g, Graph = G>,
    F: FnMut(&G::EdgeRef<'g>, &T::Context) -> Result<bool, E> + Send,
    G::EdgeId: Send,
    M: FnMut(G::Error) -> E + Send,
{
    type Position = EdgePosition<G::EdgeId>;
    type Context = T::Context;
    type Error = TraversalError<E>;
    /// # 用途
    /// self 逐条读取并判定，false 继续，首错或耗尽释放输入及操作后永久结束。
    fn next(
        &mut self,
    ) -> impl Future<
        Output = Result<Option<Traverser<EdgePosition<G::EdgeId>, T::Context>>, TraversalError<E>>,
    > + Send {
        // 设计已确认：Ready 取输入并保存 Reading 的原项和读取 Future 后等待；Pending 保留。
        // 读取缺失报 MissingEdge；读取失败经 map_error 包装 Execution；上游错误原样传播，首错清理后终止。
        // predicate 借对象与上下文仅调用一次，true 释放对象交付原项，false 继续，不剪枝。
        self.next_inner()
    }
}
