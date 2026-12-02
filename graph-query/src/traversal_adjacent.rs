//! 从节点流逐个执行锚点邻接条件搜索；输出顺序遵循所选后端。
#[path = "traversal_adjacent_inner.rs"]
mod traversal_adjacent_inner;
use crate::{
    AdjacentEdgeSearch, AsyncAdjacentEdgeSearch, AsyncTraversal, EdgeDirection, EdgePosition,
    NodePosition, Traversal, TraversalError, TraversalView, Traverser,
};
use std::{future::Future, pin::Pin};

/// 异步条件搜索独占的准备或读取进度。
enum AdjacentStep<'g, C, R, E> {
    /// 可读取下一上游锚点。
    Ready,
    /// 已消费输入并启动准备；取消外层等待仍保留操作。
    Opening {
        /// 当前锚点的上下文，每条匹配边按 Clone 语义分叉。
        context: C,
        /// 借用外部视图和条件，不借用执行对象自身。
        pending: Pin<Box<dyn Future<Output = Result<R, E>> + Send + 'g>>,
        /// 启动当前锚点时记录的配额；None 表示无限制，准备挂起期间保持不变。
        remaining: Option<usize>,
    },
    /// 当前锚点已准备好结果。
    Reading {
        /// 当前锚点的上下文。
        context: C,
        /// 后端游标，其自身负责取消安全。
        cursor: R,
        /// 当前输入记录的剩余配额；None 表示无限制。只在交付匹配边时扣减。
        remaining: Option<usize>,
    },
    /// 已耗尽或已报告首错。
    Finished,
}

/// # 用途
/// 同步逐个处理节点输入，当前锚点匹配耗尽或配额用完后再取下一节点。
/// 不跨输入去重；单次锚点搜索的双向唯一性由后端保证。
pub struct AdjacentEdges<'g, G, Q, T, F>
where
    G: AdjacentEdgeSearch<Q> + ?Sized + 'g,
    Q: ?Sized + 'g,
    T: Traversal,
{
    /// 整条链绑定的同一外部视图。
    view: &'g G,
    /// 借用的类型化边条件，使用期间须稳定。
    query: &'g Q,
    /// 相对于各输入锚点的范围，不交换边端点。
    direction: EdgeDirection,
    /// 剩余输入；错误或耗尽时释放。
    upstream: Option<T>,
    /// 只映射本步准备错误，不处理上游错误。
    map_error: F,
    /// 当前输入及其搜索进度，终止时释放。
    active: Option<(T::Context, G::Iter<'g>, Option<usize>)>,
    /// 每条输入记录的匹配边上限；None 不限量。
    limit: Option<usize>,
}
impl<'g, G, Q, T, F> AdjacentEdges<'g, G, Q, T, F>
where
    G: AdjacentEdgeSearch<Q> + ?Sized + 'g,
    Q: ?Sized + 'g,
    T: Traversal,
{
    /// # 用途
    /// 消费 self，令每条输入节点记录按后端顺序最多交付 limit 条匹配边。
    /// 重复锚点分别计数；在下游过滤前计数，不补取。配额用完即释放当前迭代器，不探读下一条。
    /// 只改变尚未开始搜索的输入；已打开锚点保留原配额。可重复设置，后一次覆盖下一锚点的上限。
    /// limit 为零时不再拉取新输入；构造不推进，不修改图，不要求后端下推限量。
    pub fn limit_per_anchor(self, limit: usize) -> Self {
        self.limit_per_anchor_inner(limit)
    }
}
/// # 用途
/// upstream 为固定视图节点流，direction 为锚点范围，query 为借用条件；构造不搜索。
/// 本步错误与链级 E 相同；异构错误请使用 edges_with_error。
/// 匹配边按后端顺序交付，Both 自环一次；重复输入分别搜索，分叉克隆上下文。
pub fn edges<'g, G, Q, T, E>(
    upstream: T,
    direction: EdgeDirection,
    query: &'g Q,
) -> AdjacentEdges<'g, G, Q, T, fn(E) -> E>
where
    G: AdjacentEdgeSearch<Q, Error = E> + ?Sized + 'g,
    Q: ?Sized + 'g,
    T: Traversal<Position = NodePosition<G::NodeId>, Error = TraversalError<E>>
        + TraversalView<'g, Graph = G>,
    T::Context: Clone,
{
    traversal_adjacent_inner::edges(upstream, direction, query)
}
/// # 用途
/// upstream、direction、query 的搜索语义同 edges；map_error 将本步后端错误转换为链级 E。
/// 上游错误直接传播，首次错误清理搜索及上游后报告一次，不重试、不当作无匹配。
pub fn edges_with_error<'g, G, Q, T, F, E>(
    upstream: T,
    direction: EdgeDirection,
    query: &'g Q,
    map_error: F,
) -> AdjacentEdges<'g, G, Q, T, F>
where
    G: AdjacentEdgeSearch<Q> + ?Sized + 'g,
    Q: ?Sized + 'g,
    T: Traversal<Position = NodePosition<G::NodeId>, Error = TraversalError<E>>
        + TraversalView<'g, Graph = G>,
    T::Context: Clone,
    F: FnMut(G::Error) -> E,
{
    traversal_adjacent_inner::edges_with_error(upstream, direction, query, map_error)
}
impl<'g, G, Q, T, F> TraversalView<'g> for AdjacentEdges<'g, G, Q, T, F>
where
    G: AdjacentEdgeSearch<Q> + ?Sized + 'g,
    Q: ?Sized + 'g,
    T: Traversal,
{
    type Graph = G;
    /// # 用途
    /// self 保留的同一原视图；不读取或推进。
    fn view(&self) -> &'g G {
        self.view
    }
}
impl<'g, G, Q, T, F, E> Traversal for AdjacentEdges<'g, G, Q, T, F>
where
    G: AdjacentEdgeSearch<Q> + ?Sized + 'g,
    Q: ?Sized + 'g,
    T: Traversal<Position = NodePosition<G::NodeId>, Error = TraversalError<E>>
        + TraversalView<'g, Graph = G>,
    T::Context: Clone,
    F: FnMut(G::Error) -> E,
{
    type Position = EdgePosition<G::EdgeId>;
    type Context = T::Context;
    type Error = TraversalError<E>;
    /// # 用途
    /// self 交付当前锚点匹配直到耗尽或配额用完，再读取下一输入；首错或耗尽后持续耗尽。
    /// 准备错误经 map_error 转换；同步迭代无逐项错误。
    fn next(&mut self) -> Result<Option<Traverser<Self::Position, Self::Context>>, Self::Error> {
        // 设计已确认：优先 active，Some 扣减配额并克隆上下文交付；最后一条交付前释放迭代器。None 清理 active。
        // 无 active 时，配置为零直接结束并释放上游；否则取节点并搜索，保存上下文、迭代器和本次配额。
        // 准备错误经 map_error 包装 Execution；上游错误原样返回；任一终止先清理 upstream 与 active。
        self.next_inner()
    }
}

/// # 用途
/// 异步逐个处理节点输入，当前锚点匹配耗尽或配额用完后再取下一节点。
/// 不跨输入去重；单次锚点搜索的双向唯一性由后端保证。
pub struct AsyncAdjacentEdges<'g, G, Q, T, F>
where
    G: AsyncAdjacentEdgeSearch<Q> + ?Sized + 'g,
    Q: ?Sized + 'g,
    T: AsyncTraversal,
{
    /// 整条链绑定的同一外部视图。
    view: &'g G,
    /// 借用的类型化边条件，使用期间须稳定。
    query: &'g Q,
    /// 相对于各输入锚点的范围，不交换边端点。
    direction: EdgeDirection,
    /// 剩余输入；错误或耗尽时释放。
    upstream: Option<T>,
    /// 只映射本步准备与逐项读取错误，不处理上游错误。
    map_error: F,
    /// 当前输入及其搜索进度，终止时释放。
    step: AdjacentStep<'g, T::Context, G::Cursor<'g>, G::Error>,
    /// 每条输入记录的匹配边上限；None 不限量。
    limit: Option<usize>,
}
impl<'g, G, Q, T, F> AsyncAdjacentEdges<'g, G, Q, T, F>
where
    G: AsyncAdjacentEdgeSearch<Q> + ?Sized + 'g,
    Q: ?Sized + 'g,
    T: AsyncTraversal,
{
    /// # 用途
    /// 消费 self，令每条输入节点记录按后端顺序最多交付 limit 条匹配边；重复锚点分别计数。
    /// 在下游过滤前计数，不补取；配额用完即释放游标，不探读下一条。
    /// 只影响尚未启动搜索的输入；已在准备或读取的输入保留原配额。limit 为零时不再拉取新输入。
    /// 设置时不推进、不修改图、不要求后端下推限量；后一次设置覆盖下一锚点的上限。
    pub fn limit_per_anchor(self, limit: usize) -> Self {
        self.limit_per_anchor_inner(limit)
    }
}
/// # 用途
/// upstream 为固定视图节点流，direction 为锚点范围，query 为借用条件；构造不搜索。
/// 本步错误与链级 E 相同；异构错误请使用 async_edges_with_error。
/// 匹配边按后端顺序交付，Both 自环一次；重复输入分别搜索，分叉克隆上下文。
pub fn async_edges<'g, G, Q, T, E>(
    upstream: T,
    direction: EdgeDirection,
    query: &'g Q,
) -> AsyncAdjacentEdges<'g, G, Q, T, fn(E) -> E>
where
    G: AsyncAdjacentEdgeSearch<Q, Error = E> + ?Sized + 'g,
    Q: ?Sized + Sync + 'g,
    T: AsyncTraversal<Position = NodePosition<G::NodeId>, Error = TraversalError<E>>
        + TraversalView<'g, Graph = G>,
    T::Context: Clone,
    G::NodeId: Send,
    G::EdgeId: Send,
{
    traversal_adjacent_inner::async_edges(upstream, direction, query)
}
/// # 用途
/// upstream、direction、query 的搜索语义同 async_edges；map_error 将本步后端错误转换为链级 E。
/// 上游错误直接传播，首次错误清理搜索及上游后报告一次，不重试、不当作无匹配。
pub fn async_edges_with_error<'g, G, Q, T, F, E>(
    upstream: T,
    direction: EdgeDirection,
    query: &'g Q,
    map_error: F,
) -> AsyncAdjacentEdges<'g, G, Q, T, F>
where
    G: AsyncAdjacentEdgeSearch<Q> + ?Sized + 'g,
    Q: ?Sized + Sync + 'g,
    T: AsyncTraversal<Position = NodePosition<G::NodeId>, Error = TraversalError<E>>
        + TraversalView<'g, Graph = G>,
    T::Context: Clone,
    F: FnMut(G::Error) -> E + Send,
    G::NodeId: Send,
    G::EdgeId: Send,
{
    traversal_adjacent_inner::async_edges_with_error(upstream, direction, query, map_error)
}
impl<'g, G, Q, T, F> TraversalView<'g> for AsyncAdjacentEdges<'g, G, Q, T, F>
where
    G: AsyncAdjacentEdgeSearch<Q> + ?Sized + 'g,
    Q: ?Sized + 'g,
    T: AsyncTraversal,
{
    type Graph = G;
    /// # 用途
    /// self 保留的同一原视图；不读取或推进。
    fn view(&self) -> &'g G {
        self.view
    }
}
impl<'g, G, Q, T, F, E> AsyncTraversal for AsyncAdjacentEdges<'g, G, Q, T, F>
where
    G: AsyncAdjacentEdgeSearch<Q> + ?Sized + 'g,
    Q: ?Sized + Sync + 'g,
    T: AsyncTraversal<Position = NodePosition<G::NodeId>, Error = TraversalError<E>>
        + TraversalView<'g, Graph = G>,
    T::Context: Clone,
    F: FnMut(G::Error) -> E + Send,
    G::NodeId: Send,
    G::EdgeId: Send,
{
    type Position = EdgePosition<G::EdgeId>;
    type Context = T::Context;
    type Error = TraversalError<E>;
    /// # 用途
    /// self 交付当前锚点匹配直到耗尽或配额用完，再读取下一输入；首错或耗尽后持续耗尽。
    /// Pending 保留上下文和准备 Future 或游标，恢复不重新启动准备。
    fn next(
        &mut self,
    ) -> impl Future<Output = Result<Option<Traverser<Self::Position, Self::Context>>, Self::Error>> + Send
    {
        // 设计已确认：展开主体同 <AdjacentEdges as Traversal>::next；Ready 启动操作保存 Opening 后 await。
        // Opening 保存启动时配额，成功转 Reading；Pending 不扣减。交付最后一条前释放游标并回到 Ready，不探读。
        // 读取错误经 map_error 转换，清理 step 与 upstream 后报告。
        self.next_inner()
    }
}
