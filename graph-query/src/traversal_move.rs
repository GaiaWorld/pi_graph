//! 多跳移动壳；方向入口复用已绑定视图，不接收替换图参数。

/// # 用途
/// upstream 为选定链级 E 的查询；map_error 将本步后端错误转换为 E。
/// 上游错误直接传播，不再次映射；本步游标创建及逐项读取失败调用 map_error 一次后终止。
/// 不修改图，不提前读取，取消恢复语义与 async_out_edges 相同；映射闭包不可 await。
/// 一致性错误不调用 map_error；map_error panic 后不保证可恢复。
pub fn async_out_edges_with_error<'g, G, T, F, E>(
    upstream: T,
    map_error: F,
) -> AsyncEdges<'g, G, T, G::Cursor<'g>, F>
where
    G: AsyncOutEdges + ?Sized + 'g,
    G::NodeId: Send,
    G::EdgeId: Send,
    T: TraversalView<'g, Graph = G>
        + AsyncTraversal<Position = NodePosition<G::NodeId>, Error = TraversalError<E>>,
    F: FnMut(<G as AsyncOutEdges>::Error) -> E + Send,
    T::Context: Clone,
{
    traversal_move_inner::async_out_edges_with_error(upstream, map_error)
}
/// # 用途
/// upstream 为选定链级 E 的查询；map_error 将本步后端错误转换为 E。
/// 上游错误直接传播，不再次映射；本步游标创建及逐项读取失败调用 map_error 一次后终止。
/// 不修改图，不提前读取，取消恢复语义与 async_in_edges 相同；映射闭包不可 await。
/// 一致性错误不调用 map_error；map_error panic 后不保证可恢复。
pub fn async_in_edges_with_error<'g, G, T, F, E>(
    upstream: T,
    map_error: F,
) -> AsyncEdges<'g, G, T, G::Cursor<'g>, F>
where
    G: AsyncInEdges + ?Sized + 'g,
    G::NodeId: Send,
    G::EdgeId: Send,
    T: TraversalView<'g, Graph = G>
        + AsyncTraversal<Position = NodePosition<G::NodeId>, Error = TraversalError<E>>,
    F: FnMut(<G as AsyncInEdges>::Error) -> E + Send,
    T::Context: Clone,
{
    traversal_move_inner::async_in_edges_with_error(upstream, map_error)
}
/// # 用途
/// upstream 为选定链级 E 的查询；map_error 将本步后端错误转换为 E。
/// 上游错误直接传播，不再次映射；本步端点读取失败调用 map_error 一次后终止。
/// 不修改图，不提前读取，取消恢复语义与 async_source 相同；映射闭包不可 await。
/// 一致性错误不调用 map_error；map_error panic 后不保证可恢复。
pub fn async_source_with_error<'g, G, T, F, E>(
    upstream: T,
    map_error: F,
) -> AsyncEndpoint<'g, G, T, F>
where
    G: AsyncEdgeEndpoints + ?Sized + 'g,
    G::NodeId: Send,
    G::EdgeId: Send,
    T: TraversalView<'g, Graph = G>
        + AsyncTraversal<Position = EdgePosition<G::EdgeId>, Error = TraversalError<E>>,
    F: FnMut(<G as AsyncEdgeEndpoints>::Error) -> E + Send,
{
    traversal_move_inner::async_source_with_error(upstream, map_error)
}
/// # 用途
/// upstream 为选定链级 E 的查询；map_error 将本步后端错误转换为 E。
/// 上游错误直接传播，不再次映射；本步端点读取失败调用 map_error 一次后终止。
/// 不修改图，不提前读取，取消恢复语义与 async_target 相同；映射闭包不可 await。
/// 一致性错误不调用 map_error；map_error panic 后不保证可恢复。
pub fn async_target_with_error<'g, G, T, F, E>(
    upstream: T,
    map_error: F,
) -> AsyncEndpoint<'g, G, T, F>
where
    G: AsyncEdgeEndpoints + ?Sized + 'g,
    G::NodeId: Send,
    G::EdgeId: Send,
    T: TraversalView<'g, Graph = G>
        + AsyncTraversal<Position = EdgePosition<G::EdgeId>, Error = TraversalError<E>>,
    F: FnMut(<G as AsyncEdgeEndpoints>::Error) -> E + Send,
{
    traversal_move_inner::async_target_with_error(upstream, map_error)
}

impl<'g, G, T, J, E> Traversal for Edges<'g, G, T, J>
where
    G: GraphBase + ?Sized + 'g,
    T: Traversal<Position = NodePosition<G::NodeId>, Error = TraversalError<E>>,
    T::Context: Clone,
    J: Iterator<Item = G::EdgeId>,
{
    type Position = EdgePosition<G::EdgeId>;
    type Context = T::Context;
    type Error = TraversalError<E>;
    /// # 用途
    /// self 使用固定 view 推进；输出顺序沿用上游和邻接，错误报告一次后持续耗尽。
    /// 终止释放上游及活动读取；异步取消保留已经消费的输入与未交付进度。
    fn next(
        &mut self,
    ) -> Result<Option<Traverser<EdgePosition<G::EdgeId>, T::Context>>, TraversalError<E>> {
        // 设计已确认：优先推进 active 边迭代器，每条边克隆上下文；耗尽才读取下一上游节点并经 open 创建迭代器。Err/None 清理 upstream 和 active 后终止。
        self.next_inner()
    }
}
impl<'g, G, T, E> Traversal for Endpoint<'g, G, T>
where
    G: EdgeEndpoints + ?Sized + 'g,
    T: Traversal<Position = EdgePosition<G::EdgeId>, Error = TraversalError<E>>,
{
    type Position = NodePosition<G::NodeId>;
    type Context = T::Context;
    type Error = TraversalError<E>;
    /// # 用途
    /// self 使用固定 view 推进；输出顺序沿用上游和邻接，错误报告一次后持续耗尽。
    /// 终止释放上游及活动读取；异步取消保留已经消费的输入与未交付进度。
    fn next(
        &mut self,
    ) -> Result<Option<Traverser<NodePosition<G::NodeId>, T::Context>>, TraversalError<E>> {
        // 设计已确认：读取上游边并在 view 读取端点，一对一转移上下文；缺失报告 MissingEdgeEndpoints。Err/None 清理 upstream 后终止。
        self.next_inner()
    }
}
impl<'g, G, T, R, F, E> AsyncTraversal for AsyncEdges<'g, G, T, R, F>
where
    G: GraphBase + Sync + ?Sized + 'g,
    G::NodeId: Send,
    G::EdgeId: Send,
    T: AsyncTraversal<Position = NodePosition<G::NodeId>, Error = TraversalError<E>>,
    F: FnMut(R::Error) -> E + Send,
    T::Context: Clone,
    R: AsyncCursor<Item = G::EdgeId>,
{
    type Position = EdgePosition<G::EdgeId>;
    type Context = T::Context;
    type Error = TraversalError<E>;
    /// # 用途
    /// self 使用固定 view 推进；输出顺序沿用上游和邻接，错误报告一次后持续耗尽。
    /// 终止释放上游及活动读取；异步取消保留已经消费的输入与未交付进度。
    fn next(
        &mut self,
    ) -> impl Future<
        Output = Result<Option<Traverser<EdgePosition<G::EdgeId>, T::Context>>, TraversalError<E>>,
    > + Send {
        // 设计已确认：边展开顺序同 <Edges as Traversal>::next；EdgeStep 保存创建 Future、游标与上下文后再 await。Pending 保留 step，本步错误经 map_error 转换；终止先清理 step 与 upstream。
        self.next_inner()
    }
}
impl<'g, G, T, F, E> AsyncTraversal for AsyncEndpoint<'g, G, T, F>
where
    G: AsyncEdgeEndpoints + ?Sized + 'g,
    G::NodeId: Send,
    G::EdgeId: Send,
    T: AsyncTraversal<Position = EdgePosition<G::EdgeId>, Error = TraversalError<E>>,
    F: FnMut(G::Error) -> E + Send,
{
    type Position = NodePosition<G::NodeId>;
    type Context = T::Context;
    type Error = TraversalError<E>;
    /// # 用途
    /// self 使用固定 view 推进；输出顺序沿用上游和邻接，错误报告一次后持续耗尽。
    /// 终止释放上游及活动读取；异步取消保留已经消费的输入与未交付进度。
    fn next(
        &mut self,
    ) -> impl Future<
        Output = Result<Option<Traverser<NodePosition<G::NodeId>, T::Context>>, TraversalError<E>>,
    > + Send {
        // 设计已确认：端点规则同 <Endpoint as Traversal>::next；EndpointStep::Reading 保存读取与上下文。Pending 恢复同一操作，本步错误经 map_error 转换，终止先清理 step 与 upstream。
        self.next_inner()
    }
}
impl<'g, G, T, J> TraversalView<'g> for Edges<'g, G, T, J>
where
    G: GraphBase + ?Sized + 'g,
    T: Traversal,
{
    type Graph = G;
    /// # 用途
    /// 返回构造时从上游继承的同一 view，不推进查询或执行读取。
    fn view(&self) -> &'g G {
        self.view
    }
}
impl<'g, G, T> TraversalView<'g> for Endpoint<'g, G, T>
where
    G: GraphBase + ?Sized + 'g,
{
    type Graph = G;
    /// # 用途
    /// 返回构造时从上游继承的同一 view，不推进查询或执行读取。
    fn view(&self) -> &'g G {
        self.view
    }
}
impl<'g, G, T, R, F> TraversalView<'g> for AsyncEdges<'g, G, T, R, F>
where
    G: GraphBase + ?Sized + 'g,
    T: AsyncTraversal,
    R: AsyncCursor,
{
    type Graph = G;
    /// # 用途
    /// 返回构造时从上游继承的同一 view，不推进查询或执行读取。
    fn view(&self) -> &'g G {
        self.view
    }
}
impl<'g, G, T, F> TraversalView<'g> for AsyncEndpoint<'g, G, T, F>
where
    G: AsyncEdgeEndpoints + ?Sized + 'g,
    T: AsyncTraversal,
{
    type Graph = G;
    /// # 用途
    /// 返回构造时从上游继承的同一 view，不推进查询或执行读取。
    fn view(&self) -> &'g G {
        self.view
    }
}

#[path = "traversal_move_inner.rs"]
mod traversal_move_inner;
use crate::{
    AsyncTraversal, EdgePosition, NodePosition, Traversal, TraversalError, TraversalView, Traverser,
};
use graph_core::{
    AsyncCursor, AsyncEdgeEndpoints, AsyncInEdges, AsyncOutEdges, EdgeEndpoints, GraphBase,
    InEdges, OutEdges,
};
use std::future::Future;
use std::pin::Pin;

/// # 用途
/// 节点到边的一对多移动；active 保存当前上下文与尚未耗尽的边迭代器。
pub struct Edges<'g, G: GraphBase + ?Sized, T: Traversal, J> {
    /// 从上游取得的同一外部读取视图。
    view: &'g G,
    /// 尚未耗尽的上游；终止时释放，之后不再拉取。
    upstream: Option<T>,
    /// 当前输入的上下文及边迭代器；每条边克隆上下文。
    active: Option<(T::Context, J)>,
    /// 在固定外部视图上创建出边或入边迭代器；不借用本结构自身。
    open: Box<dyn Fn(G::NodeId) -> J + 'g>,
}

/// # 用途
/// 边到节点的一对一移动；不复制上下文，不读取边业务属性。
pub struct Endpoint<'g, G: GraphBase + ?Sized, T> {
    /// 上游绑定的读取视图。
    view: &'g G,
    /// 当前上游，终止后为 None 以释放读取资源。
    upstream: Option<T>,
    /// true 选择源端点，false 选择目标端点，不受进入方向影响。
    use_source: bool,
}

/// 在途操作仅借用外部视图，其生命周期不依赖执行对象地址。
type Reading<'g, V, E> = Pin<Box<dyn Future<Output = Result<V, E>> + Send + 'g>>;

/// 异步边展开阶段；当前上下文与创建操作均跨取消保留。
enum EdgeStep<'g, C, R: AsyncCursor> {
    /// 可从上游取得新节点。
    Ready,
    /// 正在为已消费节点创建邻接游标。
    Opening {
        /// 当前输入的上下文，后续每条边取得其副本。
        context: C,
        /// 已启动的游标创建操作，恢复时不得重新调用。
        pending: Reading<'g, R, R::Error>,
    },
    /// 当前游标尚未耗尽，须先处理完再读下一输入。
    Reading {
        /// 供各边分支复制的上下文。
        context: C,
        /// 自身保证推进取消安全的边游标。
        cursor: R,
    },
    /// 已耗尽或已报告首次错误。
    Finished,
}

/// # 用途
/// 异步节点到边展开，保留创建与读取进度；不并发处理多个输入。
pub struct AsyncEdges<
    'g,
    G: GraphBase + ?Sized,
    T: AsyncTraversal,
    R: AsyncCursor,
    F = fn(<R as AsyncCursor>::Error) -> <R as AsyncCursor>::Error,
> {
    /// 仅转换本步游标创建及读取错误，上游链级错误原样传播。
    map_error: F,
    /// 整条链沿用的固定读取视图。
    view: &'g G,
    /// 终止时释放的上游查询。
    upstream: Option<T>,
    /// 当前上下文、在途创建与游标的唯一所有者。
    step: EdgeStep<'g, T::Context, R>,
    /// 捕获固定外部视图的方向化创建操作，不要求后端同时支持出边和入边。
    open: Box<dyn Fn(G::NodeId) -> Reading<'g, R, R::Error> + Send + 'g>,
}

/// 端点读取阶段，保存已消费边的上下文及在途端点读取。
enum EndpointStep<'g, C, N, E> {
    /// 可以从上游获取下一条边。
    Ready,
    /// 读取当前边的两个端点，不能取消后丢失该边。
    Reading {
        /// 一对一转移至最终节点的上下文。
        context: C,
        /// 只读取拓扑端点，不加载边属性。
        pending: Reading<'g, Option<(N, N)>, E>,
    },
    /// 正常耗尽或已报告首次错误，不再读取。
    Finished,
}

/// # 用途
/// 异步读取源或目标端点，跨 Pending 保留边的上下文和读取进度。
pub struct AsyncEndpoint<
    'g,
    G: AsyncEdgeEndpoints + ?Sized,
    T: AsyncTraversal,
    F = fn(<G as AsyncEdgeEndpoints>::Error) -> <G as AsyncEdgeEndpoints>::Error,
> {
    /// 将本步端点读取错误转换到链级类型，不转换一致性错误。
    map_error: F,
    /// 来自上游的固定外部视图。
    view: &'g G,
    /// 终止时释放的上游查询。
    upstream: Option<T>,
    /// 当前端点操作及上下文，避免取消丢项。
    step: EndpointStep<'g, T::Context, G::NodeId, G::Error>,
    /// true 返回源节点，false 返回目标节点。
    use_source: bool,
}

/// # 用途
/// upstream 为节点查询，消费后按当前视图的出边顺序展开。
/// 创建不推进；每条边克隆当前上下文，保留重复，耗尽及失败释放上游和活动迭代器。
pub fn out_edges<'g, G, T, E>(upstream: T) -> Edges<'g, G, T, G::OutEdges<'g>>
where
    G: OutEdges + 'g + ?Sized,
    T: TraversalView<'g, Graph = G>
        + Traversal<Position = NodePosition<G::NodeId>, Error = TraversalError<E>>,
    T::Context: Clone,
{
    traversal_move_inner::out_edges(upstream)
}

/// # 用途
/// upstream 为绑定固定视图的异步节点流，按出边顺序展开。
/// 创建不读取；错误类型与本步后端相同，异构错误须在进入本步前显式统一。
/// 当前游标创建保存在执行对象中，取消推进不丢失输入或重启创建。
pub fn async_out_edges<'g, G, T>(upstream: T) -> AsyncEdges<'g, G, T, G::Cursor<'g>>
where
    G: AsyncOutEdges + 'g + ?Sized,
    G::NodeId: Send,
    G::EdgeId: Send,
    T: TraversalView<'g, Graph = G>
        + AsyncTraversal<
            Position = NodePosition<G::NodeId>,
            Error = TraversalError<<G as AsyncOutEdges>::Error>,
        >,
    T::Context: Clone,
{
    traversal_move_inner::async_out_edges(upstream)
}

/// # 用途
/// upstream 为节点查询，消费后按当前视图的入边顺序展开。
/// 创建不推进；每条边克隆当前上下文，保留重复，耗尽及失败释放上游和活动迭代器。
pub fn in_edges<'g, G, T, E>(upstream: T) -> Edges<'g, G, T, G::InEdges<'g>>
where
    G: InEdges + 'g + ?Sized,
    T: TraversalView<'g, Graph = G>
        + Traversal<Position = NodePosition<G::NodeId>, Error = TraversalError<E>>,
    T::Context: Clone,
{
    traversal_move_inner::in_edges(upstream)
}

/// # 用途
/// upstream 为绑定固定视图的异步节点流，按入边顺序展开。
/// 创建不读取；错误类型与本步后端相同，异构错误须在进入本步前显式统一。
/// 当前游标创建保存在执行对象中，取消推进不丢失输入或重启创建。
pub fn async_in_edges<'g, G, T>(upstream: T) -> AsyncEdges<'g, G, T, G::Cursor<'g>>
where
    G: AsyncInEdges + 'g + ?Sized,
    G::NodeId: Send,
    G::EdgeId: Send,
    T: TraversalView<'g, Graph = G>
        + AsyncTraversal<
            Position = NodePosition<G::NodeId>,
            Error = TraversalError<<G as AsyncInEdges>::Error>,
        >,
    T::Context: Clone,
{
    traversal_move_inner::async_in_edges(upstream)
}

/// # 用途
/// upstream 为当前视图的边流，消费后返回源节点流。
/// 创建不读取；一对一转移上下文，端点缺失报告一致性错误并终止。
pub fn source<'g, G, T, E>(upstream: T) -> Endpoint<'g, G, T>
where
    G: EdgeEndpoints + 'g + ?Sized,
    T: TraversalView<'g, Graph = G>
        + Traversal<Position = EdgePosition<G::EdgeId>, Error = TraversalError<E>>,
{
    traversal_move_inner::source(upstream)
}

/// # 用途
/// upstream 为异步边流，消费后返回源节点流，不克隆上下文。
/// 创建不读取；读取失败及端点缺失终止，Pending 取消后恢复同一读取。
pub fn async_source<'g, G, T>(upstream: T) -> AsyncEndpoint<'g, G, T>
where
    G: AsyncEdgeEndpoints + 'g + ?Sized,
    G::NodeId: Send,
    G::EdgeId: Send,
    T: TraversalView<'g, Graph = G>
        + AsyncTraversal<Position = EdgePosition<G::EdgeId>, Error = TraversalError<G::Error>>,
{
    traversal_move_inner::async_source(upstream)
}

/// # 用途
/// upstream 为当前视图的边流，消费后返回目标节点流。
/// 创建不读取；一对一转移上下文，端点缺失报告一致性错误并终止。
pub fn target<'g, G, T, E>(upstream: T) -> Endpoint<'g, G, T>
where
    G: EdgeEndpoints + 'g + ?Sized,
    T: TraversalView<'g, Graph = G>
        + Traversal<Position = EdgePosition<G::EdgeId>, Error = TraversalError<E>>,
{
    traversal_move_inner::target(upstream)
}

/// # 用途
/// upstream 为异步边流，消费后返回目标节点流，不克隆上下文。
/// 创建不读取；读取失败及端点缺失终止，Pending 取消后恢复同一读取。
pub fn async_target<'g, G, T>(upstream: T) -> AsyncEndpoint<'g, G, T>
where
    G: AsyncEdgeEndpoints + 'g + ?Sized,
    G::NodeId: Send,
    G::EdgeId: Send,
    T: TraversalView<'g, Graph = G>
        + AsyncTraversal<Position = EdgePosition<G::EdgeId>, Error = TraversalError<G::Error>>,
{
    traversal_move_inner::async_target(upstream)
}
