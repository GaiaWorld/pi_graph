//! 当前节点或边的专用投影入口，借用投影在访问对象释放前转换为上下文。
#[path = "project_inner.rs"]
mod traversal_project_inner;
use crate::{
    AsyncTraversal, EdgePosition, NodePosition, Traversal, TraversalError, TraversalView, Traverser,
};
use graph_core::{AsyncEdgeAccess, AsyncNodeAccess, EdgeAccess, NodeAccess, Project};
use std::{future::Future, marker::PhantomData};
/// # 用途
/// 回调期间有效的投影句柄，get 借当前访问对象生成投影，不延长 Guard 寿命。
pub struct ProjectionRef<'r, R: ?Sized, P> {
    /// 仅在当前回调中有效的访问对象。
    reference: &'r R,
    /// 投影类别标记，不拥有 P。
    projection: PhantomData<fn() -> P>,
}
impl<R: ?Sized + Project<P>, P> ProjectionRef<'_, R, P> {
    /// # 用途
    /// self 为当前投影句柄；返回借句柄的投影，None 表示本次不匹配。
    /// 不修改源对象；访问失败在进入回调之前处理。
    pub fn get(&self) -> Option<R::Output<'_>> {
        self.reference.project()
    }
}
/// # 用途
/// 读取当前node并投影 P；不暴露临时访问对象，输出保持原位置。
pub struct NodeProjectContext<'g, G, T, P, F>
where
    G: NodeAccess + ?Sized + 'g,
    T: Traversal,
{
    /// 从上游继承的固定视图。
    view: &'g G,
    /// 上游与投影回调，终止时一起释放。
    active: Option<(T, F)>,
    /// 只标识投影类别，不持有 P，不要求其 Send 或 Clone。
    projection: PhantomData<fn() -> P>,
}
/// # 用途
/// upstream 为固定视图node流；P 为投影类别；callback 消费限时 ProjectionRef 句柄与旧上下文，句柄 get 返回临时投影。
/// 投影 None 跳过当前项且不调用 callback；Some 时回调返回 Some 新上下文或 None 过滤。
/// 回调输出不得借当前访问对象，位置不变，不克隆上下文，不隐式保留旧上下文。
/// 读取缺失报 MissingNode，回调错误包装 Execution；上游错误原样传播，首错后永久耗尽。
/// 构造不读取，保持重复及后端顺序；过滤不剪枝。
pub fn project_node_context<'g, G, T, P, F, D, E>(
    upstream: T,
    callback: F,
) -> NodeProjectContext<'g, G, T, P, F>
where
    G: NodeAccess + ?Sized + 'g,
    T: Traversal<Position = NodePosition<G::NodeId>, Error = TraversalError<E>>
        + TraversalView<'g, Graph = G>,
    G::NodeRef<'g>: Project<P>,
    F: for<'r> FnMut(ProjectionRef<'r, G::NodeRef<'g>, P>, T::Context) -> Result<Option<D>, E>,
{
    traversal_project_inner::project_node_context(upstream, callback)
}
impl<'g, G, T, P, F> TraversalView<'g> for NodeProjectContext<'g, G, T, P, F>
where
    G: NodeAccess + ?Sized + 'g,
    T: Traversal,
{
    type Graph = G;
    /// # 用途
    /// 返回 self 固定视图，不读取或执行投影。
    fn view(&self) -> &'g G {
        self.view
    }
}
impl<'g, G, T, P, F, D, E> Traversal for NodeProjectContext<'g, G, T, P, F>
where
    G: NodeAccess + ?Sized + 'g,
    T: Traversal<Position = NodePosition<G::NodeId>, Error = TraversalError<E>>
        + TraversalView<'g, Graph = G>,
    G::NodeRef<'g>: Project<P>,
    F: for<'r> FnMut(ProjectionRef<'r, G::NodeRef<'g>, P>, T::Context) -> Result<Option<D>, E>,
{
    type Position = NodePosition<G::NodeId>;
    type Context = D;
    type Error = TraversalError<E>;
    /// # 用途
    /// self 按顺序读取和投影；每个匹配仅调用一次 callback，首错或耗尽清理后永久结束。
    fn next(&mut self) -> Result<Option<Traverser<NodePosition<G::NodeId>, D>>, TraversalError<E>> {
        // 设计已确认：取上游原项后按身份在同一 view 读取对象。
        // 缺失报告 MissingNode；上游错误原样报告，首错清理后停止。
        // Project::<P>::project 借对象产生临时投影，None 释放原项后继续；Some 先释放探测投影，再将 ProjectionRef 句柄和上下文交给 callback，get 可再次投影。
        // 回调 Some 保持原位置交付新上下文，None 继续，Err 包装 Execution；交付前释放访问对象。
        self.next_inner()
    }
}
/// # 用途
/// 读取当前node并投影 P；不暴露临时访问对象，输出保持原位置。
pub struct AsyncNodeProjectContext<'g, G, T, P, F, M>
where
    G: AsyncNodeAccess + ?Sized + 'g,
    T: AsyncTraversal,
{
    /// 从上游继承的固定视图。
    view: &'g G,
    /// 上游与投影回调，终止时一起释放。
    active: Option<(T, F)>,
    /// 只标识投影类别，不持有 P，不要求其 Send 或 Clone。
    projection: PhantomData<fn() -> P>,
    /// 本步读取失败的显式映射。
    map_error: M,
    /// 原输入及唯一在途读取，复用元素读取状态。
    step: super::read::ReadStep<
        'g,
        NodePosition<G::NodeId>,
        T::Context,
        G::NodeRef<'g>,
        G::Error,
    >,
}
/// # 用途
/// upstream 为固定视图node流；P 为投影类别；callback 消费限时 ProjectionRef 句柄与旧上下文，句柄 get 返回临时投影。
/// 投影 None 跳过当前项且不调用 callback；Some 时回调返回 Some 新上下文或 None 过滤。
/// 回调输出不得借当前访问对象，位置不变，不克隆上下文，不隐式保留旧上下文。
/// 读取缺失报 MissingNode，回调错误包装 Execution；上游错误原样传播，首错后永久耗尽。
/// 构造不读取，保持重复及后端顺序；过滤不剪枝。map_error 仅映射读取错误；取消 next 保留读取，投影及业务回调同步完成。
pub fn async_project_node_context<'g, G, T, P, F, M, D, E>(
    upstream: T,
    callback: F,
    map_error: M,
) -> AsyncNodeProjectContext<'g, G, T, P, F, M>
where
    G: AsyncNodeAccess + ?Sized + 'g,
    T: AsyncTraversal<Position = NodePosition<G::NodeId>, Error = TraversalError<E>>
        + TraversalView<'g, Graph = G>,
    G::NodeRef<'g>: Project<P>,
    F: for<'r> FnMut(ProjectionRef<'r, G::NodeRef<'g>, P>, T::Context) -> Result<Option<D>, E>
        + Send,
    D: Send,
    G::NodeId: Send,
    M: FnMut(G::Error) -> E + Send,
{
    traversal_project_inner::async_project_node_context(upstream, callback, map_error)
}
impl<'g, G, T, P, F, M> TraversalView<'g> for AsyncNodeProjectContext<'g, G, T, P, F, M>
where
    G: AsyncNodeAccess + ?Sized + 'g,
    T: AsyncTraversal,
{
    type Graph = G;
    /// # 用途
    /// 返回 self 固定视图，不读取或执行投影。
    fn view(&self) -> &'g G {
        self.view
    }
}
impl<'g, G, T, P, F, M, D, E> AsyncTraversal for AsyncNodeProjectContext<'g, G, T, P, F, M>
where
    G: AsyncNodeAccess + ?Sized + 'g,
    T: AsyncTraversal<Position = NodePosition<G::NodeId>, Error = TraversalError<E>>
        + TraversalView<'g, Graph = G>,
    G::NodeRef<'g>: Project<P>,
    F: for<'r> FnMut(ProjectionRef<'r, G::NodeRef<'g>, P>, T::Context) -> Result<Option<D>, E>
        + Send,
    D: Send,
    G::NodeId: Send,
    M: FnMut(G::Error) -> E + Send,
{
    type Position = NodePosition<G::NodeId>;
    type Context = D;
    type Error = TraversalError<E>;
    /// # 用途
    /// self 按顺序读取和投影；每个匹配仅调用一次 callback，首错或耗尽清理后永久结束。
    fn next(
        &mut self,
    ) -> impl Future<Output = Result<Option<Traverser<NodePosition<G::NodeId>, D>>, TraversalError<E>>>
           + Send {
        // 设计已确认：复用读取状态 Ready/Reading 保存完整输入和读取 Future，Pending 保留同一操作。
        // 缺失报告 MissingNode；读取错误经 map_error 包装 Execution；上游错误原样报告，首错清理后停止。
        // Project::<P>::project 借对象产生临时投影，None 释放原项后继续；Some 先释放探测投影，再将 ProjectionRef 句柄和上下文交给 callback，get 可再次投影。
        // 回调 Some 保持原位置交付新上下文，None 继续，Err 包装 Execution；交付前释放访问对象。
        self.next_inner()
    }
}
/// # 用途
/// 读取当前edge并投影 P；不暴露临时访问对象，输出保持原位置。
pub struct EdgeProjectContext<'g, G, T, P, F>
where
    G: EdgeAccess + ?Sized + 'g,
    T: Traversal,
{
    /// 从上游继承的固定视图。
    view: &'g G,
    /// 上游与投影回调，终止时一起释放。
    active: Option<(T, F)>,
    /// 只标识投影类别，不持有 P，不要求其 Send 或 Clone。
    projection: PhantomData<fn() -> P>,
}
/// # 用途
/// upstream 为固定视图edge流；P 为投影类别；callback 消费限时 ProjectionRef 句柄与旧上下文，句柄 get 返回临时投影。
/// 投影 None 跳过当前项且不调用 callback；Some 时回调返回 Some 新上下文或 None 过滤。
/// 回调输出不得借当前访问对象，位置不变，不克隆上下文，不隐式保留旧上下文。
/// 读取缺失报 MissingEdge，回调错误包装 Execution；上游错误原样传播，首错后永久耗尽。
/// 构造不读取，保持重复及后端顺序；过滤不剪枝。
pub fn project_edge_context<'g, G, T, P, F, D, E>(
    upstream: T,
    callback: F,
) -> EdgeProjectContext<'g, G, T, P, F>
where
    G: EdgeAccess + ?Sized + 'g,
    T: Traversal<Position = EdgePosition<G::EdgeId>, Error = TraversalError<E>>
        + TraversalView<'g, Graph = G>,
    G::EdgeRef<'g>: Project<P>,
    F: for<'r> FnMut(ProjectionRef<'r, G::EdgeRef<'g>, P>, T::Context) -> Result<Option<D>, E>,
{
    traversal_project_inner::project_edge_context(upstream, callback)
}
impl<'g, G, T, P, F> TraversalView<'g> for EdgeProjectContext<'g, G, T, P, F>
where
    G: EdgeAccess + ?Sized + 'g,
    T: Traversal,
{
    type Graph = G;
    /// # 用途
    /// 返回 self 固定视图，不读取或执行投影。
    fn view(&self) -> &'g G {
        self.view
    }
}
impl<'g, G, T, P, F, D, E> Traversal for EdgeProjectContext<'g, G, T, P, F>
where
    G: EdgeAccess + ?Sized + 'g,
    T: Traversal<Position = EdgePosition<G::EdgeId>, Error = TraversalError<E>>
        + TraversalView<'g, Graph = G>,
    G::EdgeRef<'g>: Project<P>,
    F: for<'r> FnMut(ProjectionRef<'r, G::EdgeRef<'g>, P>, T::Context) -> Result<Option<D>, E>,
{
    type Position = EdgePosition<G::EdgeId>;
    type Context = D;
    type Error = TraversalError<E>;
    /// # 用途
    /// self 按顺序读取和投影；每个匹配仅调用一次 callback，首错或耗尽清理后永久结束。
    fn next(&mut self) -> Result<Option<Traverser<EdgePosition<G::EdgeId>, D>>, TraversalError<E>> {
        // 设计已确认：取上游原项后按身份在同一 view 读取对象。
        // 缺失报告 MissingEdge；上游错误原样报告，首错清理后停止。
        // Project::<P>::project 借对象产生临时投影，None 释放原项后继续；Some 先释放探测投影，再将 ProjectionRef 句柄和上下文交给 callback，get 可再次投影。
        // 回调 Some 保持原位置交付新上下文，None 继续，Err 包装 Execution；交付前释放访问对象。
        self.next_inner()
    }
}
/// # 用途
/// 读取当前edge并投影 P；不暴露临时访问对象，输出保持原位置。
pub struct AsyncEdgeProjectContext<'g, G, T, P, F, M>
where
    G: AsyncEdgeAccess + ?Sized + 'g,
    T: AsyncTraversal,
{
    /// 从上游继承的固定视图。
    view: &'g G,
    /// 上游与投影回调，终止时一起释放。
    active: Option<(T, F)>,
    /// 只标识投影类别，不持有 P，不要求其 Send 或 Clone。
    projection: PhantomData<fn() -> P>,
    /// 本步读取失败的显式映射。
    map_error: M,
    /// 原输入及唯一在途读取，复用元素读取状态。
    step: super::read::ReadStep<
        'g,
        EdgePosition<G::EdgeId>,
        T::Context,
        G::EdgeRef<'g>,
        G::Error,
    >,
}
/// # 用途
/// upstream 为固定视图edge流；P 为投影类别；callback 消费限时 ProjectionRef 句柄与旧上下文，句柄 get 返回临时投影。
/// 投影 None 跳过当前项且不调用 callback；Some 时回调返回 Some 新上下文或 None 过滤。
/// 回调输出不得借当前访问对象，位置不变，不克隆上下文，不隐式保留旧上下文。
/// 读取缺失报 MissingEdge，回调错误包装 Execution；上游错误原样传播，首错后永久耗尽。
/// 构造不读取，保持重复及后端顺序；过滤不剪枝。map_error 仅映射读取错误；取消 next 保留读取，投影及业务回调同步完成。
pub fn async_project_edge_context<'g, G, T, P, F, M, D, E>(
    upstream: T,
    callback: F,
    map_error: M,
) -> AsyncEdgeProjectContext<'g, G, T, P, F, M>
where
    G: AsyncEdgeAccess + ?Sized + 'g,
    T: AsyncTraversal<Position = EdgePosition<G::EdgeId>, Error = TraversalError<E>>
        + TraversalView<'g, Graph = G>,
    G::EdgeRef<'g>: Project<P>,
    F: for<'r> FnMut(ProjectionRef<'r, G::EdgeRef<'g>, P>, T::Context) -> Result<Option<D>, E>
        + Send,
    D: Send,
    G::EdgeId: Send,
    M: FnMut(G::Error) -> E + Send,
{
    traversal_project_inner::async_project_edge_context(upstream, callback, map_error)
}
impl<'g, G, T, P, F, M> TraversalView<'g> for AsyncEdgeProjectContext<'g, G, T, P, F, M>
where
    G: AsyncEdgeAccess + ?Sized + 'g,
    T: AsyncTraversal,
{
    type Graph = G;
    /// # 用途
    /// 返回 self 固定视图，不读取或执行投影。
    fn view(&self) -> &'g G {
        self.view
    }
}
impl<'g, G, T, P, F, M, D, E> AsyncTraversal for AsyncEdgeProjectContext<'g, G, T, P, F, M>
where
    G: AsyncEdgeAccess + ?Sized + 'g,
    T: AsyncTraversal<Position = EdgePosition<G::EdgeId>, Error = TraversalError<E>>
        + TraversalView<'g, Graph = G>,
    G::EdgeRef<'g>: Project<P>,
    F: for<'r> FnMut(ProjectionRef<'r, G::EdgeRef<'g>, P>, T::Context) -> Result<Option<D>, E>
        + Send,
    D: Send,
    G::EdgeId: Send,
    M: FnMut(G::Error) -> E + Send,
{
    type Position = EdgePosition<G::EdgeId>;
    type Context = D;
    type Error = TraversalError<E>;
    /// # 用途
    /// self 按顺序读取和投影；每个匹配仅调用一次 callback，首错或耗尽清理后永久结束。
    fn next(
        &mut self,
    ) -> impl Future<Output = Result<Option<Traverser<EdgePosition<G::EdgeId>, D>>, TraversalError<E>>>
           + Send {
        // 设计已确认：复用读取状态 Ready/Reading 保存完整输入和读取 Future，Pending 保留同一操作。
        // 缺失报告 MissingEdge；读取错误经 map_error 包装 Execution；上游错误原样报告，首错清理后停止。
        // Project::<P>::project 借对象产生临时投影，None 释放原项后继续；Some 先释放探测投影，再将 ProjectionRef 句柄和上下文交给 callback，get 可再次投影。
        // 回调 Some 保持原位置交付新上下文，None 继续，Err 包装 Execution；交付前释放访问对象。
        self.next_inner()
    }
}
