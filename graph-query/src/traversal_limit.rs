//! 子查询单结果源与限量适配；不修改图，不改变上游展开策略。
#[path = "traversal_limit_inner.rs"]
mod traversal_limit_inner;
use crate::{AsyncTraversal, Traversal, TraversalError, TraversalView, Traverser};
use graph_core::GraphBase;
use std::future::Future;
use std::marker::PhantomData;

/// # 用途
/// 将已有结果作为子查询起点，保留位置和上下文所有权，不重复检查身份。
/// item 必须已属于 view；本入口不验证归属或存在性，不从任意外部 ID 构造有效身份。
/// E 选择与主查询一致的链级错误类型，本源自身不会产生执行错误。
pub struct Seed<'g, G: GraphBase + ?Sized, P, C, E> {
    /// 从主查询构造回调取得的同一读取视图。
    view: &'g G,
    /// 尚未交付的唯一结果；None 表示已交付并持续耗尽。
    item: Option<Traverser<P, C>>,
    /// 仅关联主链错误类型，不持有 E，也不要求 E 为 Send 或 Clone。
    error: PhantomData<fn() -> E>,
}

/// # 用途
/// 最多交付指定条数的成功结果；到达限额时立即释放上游，不额外拉取探测耗尽。
pub struct Take<'g, G: GraphBase + ?Sized, T> {
    /// 上游绑定的同一外部视图。
    view: &'g G,
    /// 尚未终止的上游；零限额或终止后为 None。
    upstream: Option<T>,
    /// 还可交付的成功结果条数，不计错误；取消 Pending 不减少。
    remaining: usize,
}

/// # 用途
/// 将同步查询适配为标准 Iterator，逐项保留错误；错误报告一次后耗尽。
pub struct TraversalIter<T> {
    /// 尚未终止的查询；正常耗尽或首次错误时释放。
    upstream: Option<T>,
}

/// # 用途
/// upstream 为同步查询；消费后得到标准迭代器，不提前推进。
/// 可用 collect::<Result<Vec<_>, _>>() 首错短路；Item 保留完整位置与上下文。
pub fn traversal_iter<T: Traversal>(upstream: T) -> TraversalIter<T> {
    traversal_limit_inner::traversal_iter(upstream)
}
impl<T: Traversal> Iterator for TraversalIter<T> {
    type Item = Result<Traverser<T::Position, T::Context>, T::Error>;
    /// # 用途
    /// self 推进当前查询；成功交付 Ok，错误交付一次 Err 后释放查询，耗尽返回 None。
    fn next(&mut self) -> Option<Self::Item> {
        // 设计已确认：无上游返回 None；Some 转 Ok，Err 先移除上游再交付，None 释放上游。
        self.next_inner()
    }
}
/// # 用途
/// view 为主查询绑定的视图，item 是该视图中已有效的原结果或副本。
/// 保留上下文，不读取图、不克隆；下一次推进交付 item 一次，随后持续耗尽。
/// E 由主查询所需错误类型推断或显式指定；不引入可能失败的身份重查。
pub fn seed<'g, G, P, C, E>(view: &'g G, item: Traverser<P, C>) -> Seed<'g, G, P, C, E>
where
    G: GraphBase + ?Sized + 'g,
{
    traversal_limit_inner::seed(view, item)
}
impl<'g, G, P, C, E> Traversal for Seed<'g, G, P, C, E>
where
    G: GraphBase + ?Sized + 'g,
{
    type Position = P;
    type Context = C;
    type Error = TraversalError<E>;
    /// # 用途
    /// self 仅转移所持结果一次，不读取视图；已交付后持续耗尽。
    /// 不修改图，不检查身份，不隐式克隆上下文。
    fn next(&mut self) -> Result<Option<Traverser<P, C>>, TraversalError<E>> {
        // 设计已确认：取出 item 并交付；None 持续正常耗尽，不制造错误。
        self.next_inner()
    }
}
/// # 用途
/// upstream 为固定视图查询；limit 为最多成功输出数，零立即释放上游且不推进。
/// 创建不读取；交付第 limit 条前释放上游，不为探测第 limit+1 条多读一次。
/// 首个错误原样传播并终止；上游后端已发生的有界预取不保证撤销。
pub fn take<'g, G, T>(upstream: T, limit: usize) -> Take<'g, G, T>
where
    G: GraphBase + ?Sized + 'g,
    T: Traversal + TraversalView<'g, Graph = G>,
{
    traversal_limit_inner::take(upstream, limit)
}
impl<'g, G, T> Traversal for Take<'g, G, T>
where
    G: GraphBase + ?Sized + 'g,
    T: Traversal + TraversalView<'g, Graph = G>,
{
    type Position = T::Position;
    type Context = T::Context;
    type Error = T::Error;
    /// # 用途
    /// self 最多交付 remaining 条；耗尽或错误后释放上游，之后持续耗尽。
    /// 仅成功结果减少余量，不改变结果顺序或去重语义。
    fn next(&mut self) -> Result<Option<Traverser<T::Position, T::Context>>, T::Error> {
        // 设计已确认：零余量或无上游正常耗尽；否则只推进一次上游。
        // Some 减少余量，减至零立即释放上游再交付；None 或 Err 清理上游并终止。
        self.next_inner()
    }
}
/// # 用途
/// view 为主查询绑定的视图，item 是该视图中已有效的原结果或副本。
/// 保留上下文，不读取图、不克隆；下一次推进交付 item 一次，随后持续耗尽。
/// E 由主查询所需错误类型推断或显式指定；不引入可能失败的身份重查。
pub fn async_seed<'g, G, P, C, E>(view: &'g G, item: Traverser<P, C>) -> Seed<'g, G, P, C, E>
where
    G: GraphBase + Sync + ?Sized + 'g,
    P: Send,
    C: Send,
{
    traversal_limit_inner::async_seed(view, item)
}
impl<'g, G, P, C, E> AsyncTraversal for Seed<'g, G, P, C, E>
where
    G: GraphBase + Sync + ?Sized + 'g,
    P: Send,
    C: Send,
{
    type Position = P;
    type Context = C;
    type Error = TraversalError<E>;
    /// # 用途
    /// self 仅转移所持结果一次，不读取视图；已交付后持续耗尽。
    /// 推进无需外部等待；结果移出与返回必须在同一次 poll 完成。
    fn next(
        &mut self,
    ) -> impl Future<Output = Result<Option<Traverser<P, C>>, TraversalError<E>>> + Send {
        // 设计已确认：取出 item 并交付；None 持续正常耗尽，不制造错误。
        self.async_next_inner()
    }
}
/// # 用途
/// upstream 为固定视图查询；limit 为最多成功输出数，零立即释放上游且不推进。
/// 创建不读取；交付第 limit 条前释放上游，不为探测第 limit+1 条多读一次。
/// 首个错误原样传播并终止；上游后端已发生的有界预取不保证撤销。
pub fn async_take<'g, G, T>(upstream: T, limit: usize) -> Take<'g, G, T>
where
    G: GraphBase + Sync + ?Sized + 'g,
    T: AsyncTraversal + TraversalView<'g, Graph = G>,
{
    traversal_limit_inner::async_take(upstream, limit)
}
impl<'g, G, T> AsyncTraversal for Take<'g, G, T>
where
    G: GraphBase + Sync + ?Sized + 'g,
    T: AsyncTraversal + TraversalView<'g, Graph = G>,
{
    type Position = T::Position;
    type Context = T::Context;
    type Error = T::Error;
    /// # 用途
    /// self 最多交付 remaining 条；耗尽或错误后释放上游，之后持续耗尽。
    /// 上游 Pending 不减少余量；结果就绪后减少余量并在同一次 poll 交付。
    fn next(
        &mut self,
    ) -> impl Future<Output = Result<Option<Traverser<T::Position, T::Context>>, T::Error>> + Send
    {
        // 设计已确认：零余量或无上游正常耗尽；否则只推进一次上游。
        // Some 减少余量，减至零立即释放上游再交付；None 或 Err 清理上游并终止。
        self.async_next_inner()
    }
}
impl<'g, G: GraphBase + ?Sized + 'g, P, C, E> TraversalView<'g> for Seed<'g, G, P, C, E> {
    type Graph = G;
    /// # 用途
    /// 返回 self 绑定的唯一视图，不推进或重新检查身份。
    fn view(&self) -> &'g G {
        self.view
    }
}
impl<'g, G: GraphBase + ?Sized + 'g, T> TraversalView<'g> for Take<'g, G, T> {
    type Graph = G;
    /// # 用途
    /// 返回 self 绑定的唯一视图，不推进或重新检查身份。
    fn view(&self) -> &'g G {
        self.view
    }
}
