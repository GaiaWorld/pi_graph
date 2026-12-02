//! 当前元素只读访问及上下文过滤转换，访问对象不逃逸到隐式查询位置。
//!
//! 临时访问对象的 weight 借用不能作为新上下文逃逸：
//!
//! ```compile_fail
//! use graph_core::{NodeAccess,NodeRef};
//! use graph_query::{Traversal,TraversalView,NodePosition,TraversalError,read_node_context};
//! use std::convert::Infallible;
//! fn rejected<'g,G,T>(query:T) where G:NodeAccess+?Sized+'g,
//! T:Traversal<Position=NodePosition<G::NodeId>,Error=TraversalError<Infallible>>+TraversalView<'g,Graph=G> {
//!     let _ = read_node_context(query, |node, _| Ok::<_,Infallible>(Some(node.weight())));
//! }
//! ```
#[path = "read_inner.rs"]
mod traversal_read_inner;

/// # 用途
/// 消费当前节点流；callback 借当前对象和原上下文，成功后输出 (原上下文, 新值)。
/// 不克隆上下文或对象；不隐式保存对象，输出不能借用临时对象。不筛选，构造不推进。
/// 对象缺失报告 MissingNode，回调错误包装为 Execution 并终止。
pub(crate) fn push_node_context<'g, G, T, F, D, E>(
    upstream: T,
    callback: F,
) -> crate::NodeReadContext<
    'g,
    G,
    T,
    impl FnMut(
        &<G as graph_core::NodeAccess>::NodeRef<'g>,
        T::Context,
    ) -> Result<Option<(T::Context, D)>, E>,
>
where
    G: graph_core::NodeAccess + ?Sized + 'g,
    T: Traversal<Position = crate::NodePosition<G::NodeId>, Error = crate::TraversalError<E>>
        + TraversalView<'g, Graph = G>,
    F: FnMut(&<G as graph_core::NodeAccess>::NodeRef<'g>, &T::Context) -> Result<D, E>,
{
    traversal_read_inner::push_node_context(upstream, callback)
}

/// # 用途
/// 消费当前节点流；callback 借当前对象和可变上下文，成功后原样交付位置及修改后的上下文。
/// 不克隆上下文或对象；不隐式保存对象，输出不能借用临时对象。不筛选，构造不推进。
/// 对象缺失报告 MissingNode，回调错误包装为 Execution 并终止。
pub(crate) fn mutate_node_context<'g, G, T, F, E>(
    upstream: T,
    callback: F,
) -> crate::NodeReadContext<
    'g,
    G,
    T,
    impl FnMut(&<G as graph_core::NodeAccess>::NodeRef<'g>, T::Context) -> Result<Option<T::Context>, E>,
>
where
    G: graph_core::NodeAccess + ?Sized + 'g,
    T: Traversal<Position = crate::NodePosition<G::NodeId>, Error = crate::TraversalError<E>>
        + TraversalView<'g, Graph = G>,
    F: FnMut(&<G as graph_core::NodeAccess>::NodeRef<'g>, &mut T::Context) -> Result<(), E>,
{
    traversal_read_inner::mutate_node_context(upstream, callback)
}

/// # 用途
/// 消费当前边流；callback 借当前对象和原上下文，成功后输出 (原上下文, 新值)。
/// 不克隆上下文或对象；不隐式保存对象，输出不能借用临时对象。不筛选，构造不推进。
/// 对象缺失报告 MissingEdge，回调错误包装为 Execution 并终止。
pub(crate) fn push_edge_context<'g, G, T, F, D, E>(
    upstream: T,
    callback: F,
) -> crate::EdgeReadContext<
    'g,
    G,
    T,
    impl FnMut(
        &<G as graph_core::EdgeAccess>::EdgeRef<'g>,
        T::Context,
    ) -> Result<Option<(T::Context, D)>, E>,
>
where
    G: graph_core::EdgeAccess + ?Sized + 'g,
    T: Traversal<Position = crate::EdgePosition<G::EdgeId>, Error = crate::TraversalError<E>>
        + TraversalView<'g, Graph = G>,
    F: FnMut(&<G as graph_core::EdgeAccess>::EdgeRef<'g>, &T::Context) -> Result<D, E>,
{
    traversal_read_inner::push_edge_context(upstream, callback)
}

/// # 用途
/// 消费当前边流；callback 借当前对象和可变上下文，成功后原样交付位置及修改后的上下文。
/// 不克隆上下文或对象；不隐式保存对象，输出不能借用临时对象。不筛选，构造不推进。
/// 对象缺失报告 MissingEdge，回调错误包装为 Execution 并终止。
pub(crate) fn mutate_edge_context<'g, G, T, F, E>(
    upstream: T,
    callback: F,
) -> crate::EdgeReadContext<
    'g,
    G,
    T,
    impl FnMut(&<G as graph_core::EdgeAccess>::EdgeRef<'g>, T::Context) -> Result<Option<T::Context>, E>,
>
where
    G: graph_core::EdgeAccess + ?Sized + 'g,
    T: Traversal<Position = crate::EdgePosition<G::EdgeId>, Error = crate::TraversalError<E>>
        + TraversalView<'g, Graph = G>,
    F: FnMut(&<G as graph_core::EdgeAccess>::EdgeRef<'g>, &mut T::Context) -> Result<(), E>,
{
    traversal_read_inner::mutate_edge_context(upstream, callback)
}

/// # 用途
/// 消费当前节点流；callback 借当前对象和原上下文，成功后输出 (原上下文, 新值)。
/// 不克隆上下文或对象；不隐式保存对象，输出不能借用临时对象。不筛选，构造不推进。
/// 对象缺失报告 MissingNode，回调错误包装为 Execution 并终止。map_error 仅映射读取错误；等待读取可恢复，callback 同步执行。
pub(crate) fn async_push_node_context<'g, G, T, F, D, E, M>(
    upstream: T,
    callback: F,
    map_error: M,
) -> crate::AsyncNodeReadContext<
    'g,
    G,
    T,
    impl FnMut(
            &<G as graph_core::AsyncNodeAccess>::NodeRef<'g>,
            T::Context,
        ) -> Result<Option<(T::Context, D)>, E>
        + Send,
    M,
>
where
    G: graph_core::AsyncNodeAccess + ?Sized + 'g,
    T: AsyncTraversal<Position = crate::NodePosition<G::NodeId>, Error = crate::TraversalError<E>>
        + TraversalView<'g, Graph = G>,
    F: FnMut(&<G as graph_core::AsyncNodeAccess>::NodeRef<'g>, &T::Context) -> Result<D, E> + Send,
    M: FnMut(<G as graph_core::AsyncNodeAccess>::Error) -> E + Send,
    G::NodeId: Send,
    D: Send,
{
    traversal_read_inner::async_push_node_context(upstream, callback, map_error)
}

/// # 用途
/// 消费当前节点流；callback 借当前对象和可变上下文，成功后原样交付位置及修改后的上下文。
/// 不克隆上下文或对象；不隐式保存对象，输出不能借用临时对象。不筛选，构造不推进。
/// 对象缺失报告 MissingNode，回调错误包装为 Execution 并终止。map_error 仅映射读取错误；等待读取可恢复，callback 同步执行。
pub(crate) fn async_mutate_node_context<'g, G, T, F, E, M>(
    upstream: T,
    callback: F,
    map_error: M,
) -> crate::AsyncNodeReadContext<
    'g,
    G,
    T,
    impl FnMut(
            &<G as graph_core::AsyncNodeAccess>::NodeRef<'g>,
            T::Context,
        ) -> Result<Option<T::Context>, E>
        + Send,
    M,
>
where
    G: graph_core::AsyncNodeAccess + ?Sized + 'g,
    T: AsyncTraversal<Position = crate::NodePosition<G::NodeId>, Error = crate::TraversalError<E>>
        + TraversalView<'g, Graph = G>,
    F: FnMut(&<G as graph_core::AsyncNodeAccess>::NodeRef<'g>, &mut T::Context) -> Result<(), E>
        + Send,
    M: FnMut(<G as graph_core::AsyncNodeAccess>::Error) -> E + Send,
    G::NodeId: Send,
{
    traversal_read_inner::async_mutate_node_context(upstream, callback, map_error)
}

/// # 用途
/// 消费当前边流；callback 借当前对象和原上下文，成功后输出 (原上下文, 新值)。
/// 不克隆上下文或对象；不隐式保存对象，输出不能借用临时对象。不筛选，构造不推进。
/// 对象缺失报告 MissingEdge，回调错误包装为 Execution 并终止。map_error 仅映射读取错误；等待读取可恢复，callback 同步执行。
pub(crate) fn async_push_edge_context<'g, G, T, F, D, E, M>(
    upstream: T,
    callback: F,
    map_error: M,
) -> crate::AsyncEdgeReadContext<
    'g,
    G,
    T,
    impl FnMut(
            &<G as graph_core::AsyncEdgeAccess>::EdgeRef<'g>,
            T::Context,
        ) -> Result<Option<(T::Context, D)>, E>
        + Send,
    M,
>
where
    G: graph_core::AsyncEdgeAccess + ?Sized + 'g,
    T: AsyncTraversal<Position = crate::EdgePosition<G::EdgeId>, Error = crate::TraversalError<E>>
        + TraversalView<'g, Graph = G>,
    F: FnMut(&<G as graph_core::AsyncEdgeAccess>::EdgeRef<'g>, &T::Context) -> Result<D, E> + Send,
    M: FnMut(<G as graph_core::AsyncEdgeAccess>::Error) -> E + Send,
    G::EdgeId: Send,
    D: Send,
{
    traversal_read_inner::async_push_edge_context(upstream, callback, map_error)
}

/// # 用途
/// 消费当前边流；callback 借当前对象和可变上下文，成功后原样交付位置及修改后的上下文。
/// 不克隆上下文或对象；不隐式保存对象，输出不能借用临时对象。不筛选，构造不推进。
/// 对象缺失报告 MissingEdge，回调错误包装为 Execution 并终止。map_error 仅映射读取错误；等待读取可恢复，callback 同步执行。
pub(crate) fn async_mutate_edge_context<'g, G, T, F, E, M>(
    upstream: T,
    callback: F,
    map_error: M,
) -> crate::AsyncEdgeReadContext<
    'g,
    G,
    T,
    impl FnMut(
            &<G as graph_core::AsyncEdgeAccess>::EdgeRef<'g>,
            T::Context,
        ) -> Result<Option<T::Context>, E>
        + Send,
    M,
>
where
    G: graph_core::AsyncEdgeAccess + ?Sized + 'g,
    T: AsyncTraversal<Position = crate::EdgePosition<G::EdgeId>, Error = crate::TraversalError<E>>
        + TraversalView<'g, Graph = G>,
    F: FnMut(&<G as graph_core::AsyncEdgeAccess>::EdgeRef<'g>, &mut T::Context) -> Result<(), E>
        + Send,
    M: FnMut(<G as graph_core::AsyncEdgeAccess>::Error) -> E + Send,
    G::EdgeId: Send,
{
    traversal_read_inner::async_mutate_edge_context(upstream, callback, map_error)
}
use crate::{
    AsyncTraversal, EdgePosition, NodePosition, Traversal, TraversalError, TraversalView, Traverser,
};
use graph_core::{AsyncEdgeAccess, AsyncNodeAccess, EdgeAccess, NodeAccess};
use std::{future::Future, pin::Pin};
/// 异步访问阶段；在途读取保留输入，不借用执行对象自身。
pub(crate) enum ReadStep<'g, P, C, R, E> {
    /// 可取下一上游输入。
    Ready,
    /// 访问操作已启动，取消外层等待后恢复。
    Reading {
        /// 已消费输入的完整位置及上下文。
        item: Traverser<P, C>,
        /// 只借外部稳定视图的在途读取。
        pending: Pin<Box<dyn Future<Output = Result<Option<R>, E>> + Send + 'g>>,
    },
    /// 首错或耗尽后不再访问。
    Finished,
}

/// # 用途
/// 同步读取当前节点，让回调直接访问身份、权重及 Project，并返回新的上下文。
pub struct NodeReadContext<'g, G, T, F>
where
    G: NodeAccess + ?Sized + 'g,
    T: Traversal,
{
    /// 从上游继承的唯一外部视图。
    view: &'g G,
    /// 上游及同步业务回调；终止时一起释放。
    active: Option<(T, F)>,
}
/// # 用途
/// upstream 为固定视图的node流；callback 借当前访问对象并消费旧上下文。
/// Ok(Some) 保留位置并交付新上下文；Ok(None) 过滤当前项但不剪枝；Err 包装 Execution 并终止。
/// 访问缺失报告 MissingNode，投影不匹配由回调正常处理；不修改图或隐式克隆。
/// D 不得借用临时访问对象；回调可调用 Project，借用投影仅限对象存活期。

pub fn read_node_context<'g, G, T, F, D, E>(
    upstream: T,
    callback: F,
) -> NodeReadContext<'g, G, T, F>
where
    G: NodeAccess + ?Sized + 'g,
    T: Traversal<Position = NodePosition<G::NodeId>, Error = TraversalError<E>>
        + TraversalView<'g, Graph = G>,
    F: FnMut(&G::NodeRef<'g>, T::Context) -> Result<Option<D>, E>,
{
    traversal_read_inner::read_node_context(upstream, callback)
}
impl<'g, G, T, F> TraversalView<'g> for NodeReadContext<'g, G, T, F>
where
    G: NodeAccess + ?Sized + 'g,
    T: Traversal,
{
    type Graph = G;
    /// # 用途
    /// 返回 self 绑定视图，不读取元素或推进。
    fn view(&self) -> &'g G {
        self.view
    }
}
impl<'g, G, T, F, D, E> Traversal for NodeReadContext<'g, G, T, F>
where
    G: NodeAccess + ?Sized + 'g,
    T: Traversal<Position = NodePosition<G::NodeId>, Error = TraversalError<E>>
        + TraversalView<'g, Graph = G>,
    F: FnMut(&G::NodeRef<'g>, T::Context) -> Result<Option<D>, E>,
{
    type Position = NodePosition<G::NodeId>;
    type Context = D;
    type Error = TraversalError<E>;
    /// # 用途
    /// self 逐个处理上游，读取缺失或首次错误清理后终止；过滤项继续下一输入。
    /// 每条已取得元素只调用 callback 一次，临时访问对象在交付前释放；不保证 panic 恢复。
    fn next(&mut self) -> Result<Option<Traverser<NodePosition<G::NodeId>, D>>, TraversalError<E>> {
        // 设计已确认：循环取上游结果，按其身份在 view 取得访问对象；None 清理并报告 MissingNode。
        // callback 借对象并消费上下文，Some 包装原位置，None 继续，Err 包装 Execution。
        // 交付前释放访问对象；上游 Err 原样返回；首错或耗尽先释放 active 后终止。
        self.next_inner()
    }
}

/// # 用途
/// 异步读取当前节点，让回调直接访问身份、权重及 Project，并返回新的上下文。
pub struct AsyncNodeReadContext<'g, G, T, F, M>
where
    G: AsyncNodeAccess + ?Sized + 'g,
    T: AsyncTraversal,
{
    /// 从上游继承的唯一外部视图。
    view: &'g G,
    /// 上游及同步业务回调；终止时一起释放。
    active: Option<(T, F)>,
    /// 本步读取错误的显式链级映射，不转换上游或一致性错误。
    map_error: M,
    /// 当前输入和在途读取，取消后保留。
    step: ReadStep<'g, NodePosition<G::NodeId>, T::Context, G::NodeRef<'g>, G::Error>,
}
/// # 用途
/// upstream 为固定视图的node流；callback 借当前访问对象并消费旧上下文。
/// Ok(Some) 保留位置并交付新上下文；Ok(None) 过滤当前项但不剪枝；Err 包装 Execution 并终止。
/// 访问缺失报告 MissingNode，投影不匹配由回调正常处理；不修改图或隐式克隆。
/// D 不得借用临时访问对象；回调可调用 Project，借用投影仅限对象存活期。
/// map_error 显式转换本步读取失败；callback 为同步闭包，不 await。取消 next 保留读取操作。
pub fn async_read_node_context<'g, G, T, F, M, D, E>(
    upstream: T,
    callback: F,
    map_error: M,
) -> AsyncNodeReadContext<'g, G, T, F, M>
where
    G: AsyncNodeAccess + ?Sized + 'g,
    T: AsyncTraversal<Position = NodePosition<G::NodeId>, Error = TraversalError<E>>
        + TraversalView<'g, Graph = G>,
    F: FnMut(&G::NodeRef<'g>, T::Context) -> Result<Option<D>, E> + Send,
    D: Send,
    G::NodeId: Send,
    M: FnMut(<G as AsyncNodeAccess>::Error) -> E + Send,
{
    traversal_read_inner::async_read_node_context(upstream, callback, map_error)
}
impl<'g, G, T, F, M> TraversalView<'g> for AsyncNodeReadContext<'g, G, T, F, M>
where
    G: AsyncNodeAccess + ?Sized + 'g,
    T: AsyncTraversal,
{
    type Graph = G;
    /// # 用途
    /// 返回 self 绑定视图，不读取元素或推进。
    fn view(&self) -> &'g G {
        self.view
    }
}
impl<'g, G, T, F, M, D, E> AsyncTraversal for AsyncNodeReadContext<'g, G, T, F, M>
where
    G: AsyncNodeAccess + ?Sized + 'g,
    T: AsyncTraversal<Position = NodePosition<G::NodeId>, Error = TraversalError<E>>
        + TraversalView<'g, Graph = G>,
    F: FnMut(&G::NodeRef<'g>, T::Context) -> Result<Option<D>, E> + Send,
    D: Send,
    G::NodeId: Send,
    M: FnMut(<G as AsyncNodeAccess>::Error) -> E + Send,
{
    type Position = NodePosition<G::NodeId>;
    type Context = D;
    type Error = TraversalError<E>;
    /// # 用途
    /// self 逐个处理上游，读取缺失或首次错误清理后终止；过滤项继续下一输入。
    /// 每条已取得元素只调用 callback 一次，临时访问对象在交付前释放；不保证 panic 恢复。
    fn next(
        &mut self,
    ) -> impl Future<Output = Result<Option<Traverser<NodePosition<G::NodeId>, D>>, TraversalError<E>>>
           + Send {
        // 设计已确认：成功/过滤及缺失规则同 <NodeReadContext as Traversal>::next。
        // Ready 取上游结果并立即保存 Reading 的 item 和读取 Future 后 await；Pending 保留同一读取。
        // 读取 Err 经 map_error 转换；Some 就绪后同步调用 callback，释放对象并同次 poll 交付或继续。
        // 任何终止先清理 active 和 step，之后持续耗尽。
        self.next_inner()
    }
}

/// # 用途
/// 同步读取当前边，让回调直接访问身份、权重及 Project，并返回新的上下文。
pub struct EdgeReadContext<'g, G, T, F>
where
    G: EdgeAccess + ?Sized + 'g,
    T: Traversal,
{
    /// 从上游继承的唯一外部视图。
    view: &'g G,
    /// 上游及同步业务回调；终止时一起释放。
    active: Option<(T, F)>,
}
/// # 用途
/// upstream 为固定视图的edge流；callback 借当前访问对象并消费旧上下文。
/// Ok(Some) 保留位置并交付新上下文；Ok(None) 过滤当前项但不剪枝；Err 包装 Execution 并终止。
/// 访问缺失报告 MissingEdge，投影不匹配由回调正常处理；不修改图或隐式克隆。
/// D 不得借用临时访问对象；回调可调用 Project，借用投影仅限对象存活期。

pub fn read_edge_context<'g, G, T, F, D, E>(
    upstream: T,
    callback: F,
) -> EdgeReadContext<'g, G, T, F>
where
    G: EdgeAccess + ?Sized + 'g,
    T: Traversal<Position = EdgePosition<G::EdgeId>, Error = TraversalError<E>>
        + TraversalView<'g, Graph = G>,
    F: FnMut(&G::EdgeRef<'g>, T::Context) -> Result<Option<D>, E>,
{
    traversal_read_inner::read_edge_context(upstream, callback)
}
impl<'g, G, T, F> TraversalView<'g> for EdgeReadContext<'g, G, T, F>
where
    G: EdgeAccess + ?Sized + 'g,
    T: Traversal,
{
    type Graph = G;
    /// # 用途
    /// 返回 self 绑定视图，不读取元素或推进。
    fn view(&self) -> &'g G {
        self.view
    }
}
impl<'g, G, T, F, D, E> Traversal for EdgeReadContext<'g, G, T, F>
where
    G: EdgeAccess + ?Sized + 'g,
    T: Traversal<Position = EdgePosition<G::EdgeId>, Error = TraversalError<E>>
        + TraversalView<'g, Graph = G>,
    F: FnMut(&G::EdgeRef<'g>, T::Context) -> Result<Option<D>, E>,
{
    type Position = EdgePosition<G::EdgeId>;
    type Context = D;
    type Error = TraversalError<E>;
    /// # 用途
    /// self 逐个处理上游，读取缺失或首次错误清理后终止；过滤项继续下一输入。
    /// 每条已取得元素只调用 callback 一次，临时访问对象在交付前释放；不保证 panic 恢复。
    fn next(&mut self) -> Result<Option<Traverser<EdgePosition<G::EdgeId>, D>>, TraversalError<E>> {
        // 设计已确认：循环取上游结果，按其身份在 view 取得访问对象；None 清理并报告 MissingEdge。
        // callback 借对象并消费上下文，Some 包装原位置，None 继续，Err 包装 Execution。
        // 交付前释放访问对象；上游 Err 原样返回；首错或耗尽先释放 active 后终止。
        self.next_inner()
    }
}

/// # 用途
/// 异步读取当前边，让回调直接访问身份、权重及 Project，并返回新的上下文。
pub struct AsyncEdgeReadContext<'g, G, T, F, M>
where
    G: AsyncEdgeAccess + ?Sized + 'g,
    T: AsyncTraversal,
{
    /// 从上游继承的唯一外部视图。
    view: &'g G,
    /// 上游及同步业务回调；终止时一起释放。
    active: Option<(T, F)>,
    /// 本步读取错误的显式链级映射，不转换上游或一致性错误。
    map_error: M,
    /// 当前输入和在途读取，取消后保留。
    step: ReadStep<'g, EdgePosition<G::EdgeId>, T::Context, G::EdgeRef<'g>, G::Error>,
}
/// # 用途
/// upstream 为固定视图的edge流；callback 借当前访问对象并消费旧上下文。
/// Ok(Some) 保留位置并交付新上下文；Ok(None) 过滤当前项但不剪枝；Err 包装 Execution 并终止。
/// 访问缺失报告 MissingEdge，投影不匹配由回调正常处理；不修改图或隐式克隆。
/// D 不得借用临时访问对象；回调可调用 Project，借用投影仅限对象存活期。
/// map_error 显式转换本步读取失败；callback 为同步闭包，不 await。取消 next 保留读取操作。
pub fn async_read_edge_context<'g, G, T, F, M, D, E>(
    upstream: T,
    callback: F,
    map_error: M,
) -> AsyncEdgeReadContext<'g, G, T, F, M>
where
    G: AsyncEdgeAccess + ?Sized + 'g,
    T: AsyncTraversal<Position = EdgePosition<G::EdgeId>, Error = TraversalError<E>>
        + TraversalView<'g, Graph = G>,
    F: FnMut(&G::EdgeRef<'g>, T::Context) -> Result<Option<D>, E> + Send,
    D: Send,
    G::EdgeId: Send,
    M: FnMut(<G as AsyncEdgeAccess>::Error) -> E + Send,
{
    traversal_read_inner::async_read_edge_context(upstream, callback, map_error)
}
impl<'g, G, T, F, M> TraversalView<'g> for AsyncEdgeReadContext<'g, G, T, F, M>
where
    G: AsyncEdgeAccess + ?Sized + 'g,
    T: AsyncTraversal,
{
    type Graph = G;
    /// # 用途
    /// 返回 self 绑定视图，不读取元素或推进。
    fn view(&self) -> &'g G {
        self.view
    }
}
impl<'g, G, T, F, M, D, E> AsyncTraversal for AsyncEdgeReadContext<'g, G, T, F, M>
where
    G: AsyncEdgeAccess + ?Sized + 'g,
    T: AsyncTraversal<Position = EdgePosition<G::EdgeId>, Error = TraversalError<E>>
        + TraversalView<'g, Graph = G>,
    F: FnMut(&G::EdgeRef<'g>, T::Context) -> Result<Option<D>, E> + Send,
    D: Send,
    G::EdgeId: Send,
    M: FnMut(<G as AsyncEdgeAccess>::Error) -> E + Send,
{
    type Position = EdgePosition<G::EdgeId>;
    type Context = D;
    type Error = TraversalError<E>;
    /// # 用途
    /// self 逐个处理上游，读取缺失或首次错误清理后终止；过滤项继续下一输入。
    /// 每条已取得元素只调用 callback 一次，临时访问对象在交付前释放；不保证 panic 恢复。
    fn next(
        &mut self,
    ) -> impl Future<Output = Result<Option<Traverser<EdgePosition<G::EdgeId>, D>>, TraversalError<E>>>
           + Send {
        // 设计已确认：成功/过滤及缺失规则同 <EdgeReadContext as Traversal>::next。
        // Ready 取上游结果并立即保存 Reading 的 item 和读取 Future 后 await；Pending 保留同一读取。
        // 读取 Err 经 map_error 转换；Some 就绪后同步调用 callback，释放对象并同次 poll 交付或继续。
        // 任何终止先清理 active 和 step，之后持续耗尽。
        self.next_inner()
    }
}
