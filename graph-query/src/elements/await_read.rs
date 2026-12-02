//! 拥有当前访问对象的 await 上下文转换，串行处理并保留取消进度。
#[path = "await_read_inner.rs"]
mod traversal_await_read_inner;
use crate::{AsyncTraversal, EdgePosition, NodePosition, TraversalError, TraversalView, Traverser};
use graph_core::{AsyncEdgeAccess, AsyncNodeAccess};
use std::{future::Future, pin::Pin};
/// 读取和业务操作的唯一阶段，不在外层等待 Future 暂存未交付结果。
enum AwaitReadStep<'g, P, C, R, E, U: Future> {
    /// 可以取得下一输入。
    Ready,
    /// 已取得输入并启动读取。
    Reading {
        /// 待读取元素的位置及旧上下文。
        item: Traverser<P, C>,
        /// 借用外部视图的读取操作。
        pending: Pin<Box<dyn Future<Output = Result<Option<R>, E>> + Send + 'g>>,
    },
    /// 已构造业务 Future，其内部拥有访问对象及旧上下文。
    Applying {
        /// 返回结果时保持的原位置，不要求 Clone。
        position: P,
        /// 当前业务操作，取消后恢复同一 Future。
        operation: Pin<Box<U>>,
    },
    /// 首错或耗尽后永久结束。
    Finished,
}
/// # 用途
/// 异步读取节点并将访问对象转移给可 await 回调，不在同一输入上重复启动业务。
pub struct AwaitNodeContext<'g, G, T, F, M, U: Future>
where
    G: AsyncNodeAccess + ?Sized + 'g,
    T: AsyncTraversal,
{
    /// 上游的同一固定视图。
    view: &'g G,
    /// 上游与回调构造器，结束时释放。
    active: Option<(T, F)>,
    /// 仅转换本步读取错误。
    map_error: M,
    /// 当前输入、读取或业务 Future 的唯一所有者。
    step: AwaitReadStep<'g, NodePosition<G::NodeId>, T::Context, G::NodeRef<'g>, G::Error, U>,
}
/// # 用途
/// upstream 为固定视图node流，callback 消费访问对象与旧上下文，map_error 映射读取失败。
/// callback 返回 Send Future，必须拥有输入，不借构造器自身；可借外部会话。
/// Ok(Some) 交付原位置及新上下文，Ok(None) 过滤，Err 包装 Execution 后终止。
/// 缺失报 MissingNode，Project 不匹配由回调处理；回调可在 async move 内借拥有对象跨 await。
/// 回调结束即释放未转移资源；输出不得悬借将释放的 Guard，不承诺副作用回滚。
/// 构造不读取；取消 next 保留读取或业务操作，Drop 整个查询释放本地操作。
pub fn await_node_context<'g, G, T, F, M, U, D, E>(
    upstream: T,
    callback: F,
    map_error: M,
) -> AwaitNodeContext<'g, G, T, F, M, U>
where
    G: AsyncNodeAccess + ?Sized + 'g,
    T: AsyncTraversal<Position = NodePosition<G::NodeId>, Error = TraversalError<E>>
        + TraversalView<'g, Graph = G>,
    G::NodeId: Send,
    F: FnMut(G::NodeRef<'g>, T::Context) -> U + Send,
    U: Future<Output = Result<Option<D>, E>> + Send,
    D: Send,
    M: FnMut(G::Error) -> E + Send,
{
    traversal_await_read_inner::await_node_context(upstream, callback, map_error)
}
impl<'g, G, T, F, M, U: Future> TraversalView<'g> for AwaitNodeContext<'g, G, T, F, M, U>
where
    G: AsyncNodeAccess + ?Sized + 'g,
    T: AsyncTraversal,
{
    type Graph = G;
    /// # 用途
    /// 返回 self 固定视图，不推进或读取。
    fn view(&self) -> &'g G {
        self.view
    }
}
impl<'g, G, T, F, M, U, D, E> AsyncTraversal for AwaitNodeContext<'g, G, T, F, M, U>
where
    G: AsyncNodeAccess + ?Sized + 'g,
    T: AsyncTraversal<Position = NodePosition<G::NodeId>, Error = TraversalError<E>>
        + TraversalView<'g, Graph = G>,
    G::NodeId: Send,
    F: FnMut(G::NodeRef<'g>, T::Context) -> U + Send,
    U: Future<Output = Result<Option<D>, E>> + Send,
    D: Send,
    M: FnMut(G::Error) -> E + Send,
{
    type Position = NodePosition<G::NodeId>;
    type Context = D;
    type Error = TraversalError<E>;
    /// # 用途
    /// self 串行处理当前元素，业务完成前不取下一输入；首次错误或耗尽清理后永久结束。
    fn next(
        &mut self,
    ) -> impl Future<Output = Result<Option<Traverser<NodePosition<G::NodeId>, D>>, TraversalError<E>>>
           + Send {
        // 设计已确认：Ready 拉上游，保存完整输入和读取 Future 为 Reading 后等待。
        // 读取缺失报告 MissingNode；读取错误经 map_error；Some 立即消费对象和上下文构造 Applying。
        // Applying 保存原位置及业务 Future 后等待，不重新调用 callback；Some 同次 poll 交付，None 回 Ready。
        // 任一错误或整体耗尽先清理 active 和 step；后续不读取。
        self.next_inner()
    }
}
/// # 用途
/// 异步读取边并将访问对象转移给可 await 回调，不在同一输入上重复启动业务。
pub struct AwaitEdgeContext<'g, G, T, F, M, U: Future>
where
    G: AsyncEdgeAccess + ?Sized + 'g,
    T: AsyncTraversal,
{
    /// 上游的同一固定视图。
    view: &'g G,
    /// 上游与回调构造器，结束时释放。
    active: Option<(T, F)>,
    /// 仅转换本步读取错误。
    map_error: M,
    /// 当前输入、读取或业务 Future 的唯一所有者。
    step: AwaitReadStep<'g, EdgePosition<G::EdgeId>, T::Context, G::EdgeRef<'g>, G::Error, U>,
}
/// # 用途
/// upstream 为固定视图edge流，callback 消费访问对象与旧上下文，map_error 映射读取失败。
/// callback 返回 Send Future，必须拥有输入，不借构造器自身；可借外部会话。
/// Ok(Some) 交付原位置及新上下文，Ok(None) 过滤，Err 包装 Execution 后终止。
/// 缺失报 MissingEdge，Project 不匹配由回调处理；回调可在 async move 内借拥有对象跨 await。
/// 回调结束即释放未转移资源；输出不得悬借将释放的 Guard，不承诺副作用回滚。
/// 构造不读取；取消 next 保留读取或业务操作，Drop 整个查询释放本地操作。
pub fn await_edge_context<'g, G, T, F, M, U, D, E>(
    upstream: T,
    callback: F,
    map_error: M,
) -> AwaitEdgeContext<'g, G, T, F, M, U>
where
    G: AsyncEdgeAccess + ?Sized + 'g,
    T: AsyncTraversal<Position = EdgePosition<G::EdgeId>, Error = TraversalError<E>>
        + TraversalView<'g, Graph = G>,
    G::EdgeId: Send,
    F: FnMut(G::EdgeRef<'g>, T::Context) -> U + Send,
    U: Future<Output = Result<Option<D>, E>> + Send,
    D: Send,
    M: FnMut(G::Error) -> E + Send,
{
    traversal_await_read_inner::await_edge_context(upstream, callback, map_error)
}
impl<'g, G, T, F, M, U: Future> TraversalView<'g> for AwaitEdgeContext<'g, G, T, F, M, U>
where
    G: AsyncEdgeAccess + ?Sized + 'g,
    T: AsyncTraversal,
{
    type Graph = G;
    /// # 用途
    /// 返回 self 固定视图，不推进或读取。
    fn view(&self) -> &'g G {
        self.view
    }
}
impl<'g, G, T, F, M, U, D, E> AsyncTraversal for AwaitEdgeContext<'g, G, T, F, M, U>
where
    G: AsyncEdgeAccess + ?Sized + 'g,
    T: AsyncTraversal<Position = EdgePosition<G::EdgeId>, Error = TraversalError<E>>
        + TraversalView<'g, Graph = G>,
    G::EdgeId: Send,
    F: FnMut(G::EdgeRef<'g>, T::Context) -> U + Send,
    U: Future<Output = Result<Option<D>, E>> + Send,
    D: Send,
    M: FnMut(G::Error) -> E + Send,
{
    type Position = EdgePosition<G::EdgeId>;
    type Context = D;
    type Error = TraversalError<E>;
    /// # 用途
    /// self 串行处理当前元素，业务完成前不取下一输入；首次错误或耗尽清理后永久结束。
    fn next(
        &mut self,
    ) -> impl Future<Output = Result<Option<Traverser<EdgePosition<G::EdgeId>, D>>, TraversalError<E>>>
           + Send {
        // 设计已确认：Ready 拉上游，保存完整输入和读取 Future 为 Reading 后等待。
        // 读取缺失报告 MissingEdge；读取错误经 map_error；Some 立即消费对象和上下文构造 Applying。
        // Applying 保存原位置及业务 Future 后等待，不重新调用 callback；Some 同次 poll 交付，None 回 Ready。
        // 任一错误或整体耗尽先清理 active 和 step；后续不读取。
        self.next_inner()
    }
}
