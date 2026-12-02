//! 惰性结果检查与调试，不改变位置、上下文及结果顺序。
#[path = "traversal_probe_inner.rs"]
mod traversal_probe_inner;
use crate::{AsyncTraversal, Traversal, TraversalView, Traverser};
use graph_core::GraphBase;
use std::fmt::Debug;
use std::future::Future;

/// # 用途
/// upstream 为固定视图查询；inspect 借固定视图及当前项的位置、上下文来构造异步检查。
/// Future 不能保留位置或上下文的临时借用；可复制身份或提取数据后异步读取，也可借外部会话。
/// 成功原样交付当前项；失败终止并报告链级错误。取消 next 后恢复同一次检查，不重调 inspect。
/// 构造不推进；外部副作用不回滚。
pub(crate) fn await_probe<'g, G, T, F, U>(
    upstream: T,
    inspect: F,
) -> impl AsyncTraversal<Position = T::Position, Context = T::Context, Error = T::Error>
       + TraversalView<'g, Graph = G>
where
    G: GraphBase + Sync + ?Sized + 'g,
    T: AsyncTraversal + TraversalView<'g, Graph = G>,
    F: FnMut(&'g G, &T::Position, &T::Context) -> U + Send,
    U: Future<Output = Result<(), T::Error>> + Send,
{
    traversal_probe_inner::await_probe(upstream, inspect)
}

/// # 用途
/// 在成功结果交付前调用只读检查闭包；仅推进时执行，不在构造时扫描。
pub struct Probe<'g, G: GraphBase + ?Sized, T, F> {
    /// 上游继承的固定读取视图。
    view: &'g G,
    /// 上游及同步检查闭包；终止时释放，None 表示永久耗尽。
    active: Option<(T, F)>,
}
impl<'g, G: GraphBase + ?Sized + 'g, T, F> TraversalView<'g> for Probe<'g, G, T, F> {
    type Graph = G;
    /// # 用途
    /// 返回固定视图，不执行检查或写入调试输出。
    fn view(&self) -> &'g G {
        self.view
    }
}
/// # 用途
/// upstream 为查询，inspect 为同步只读检查闭包，对每条成功结果按序调用一次后交付原结果。
/// 不因构造而读取；不检查 Err 或 None，不改变过滤、终止或去重语义。
/// 检查可有日志等外部副作用，不保证回滚；panic 后不保证查询可恢复。
/// 异步版本仅异步推进上游，检查不 await，与交付之间不新增挂起点。
pub fn probe<'g, G, T, F>(upstream: T, inspect: F) -> Probe<'g, G, T, F>
where
    G: GraphBase + ?Sized + 'g,
    T: Traversal + TraversalView<'g, Graph = G>,
    F: FnMut(&T::Position, &T::Context),
{
    traversal_probe_inner::probe(upstream, inspect)
}
impl<'g, G, T, F> Traversal for Probe<'g, G, T, F>
where
    G: GraphBase + ?Sized + 'g,
    T: Traversal + TraversalView<'g, Graph = G>,
    F: FnMut(&T::Position, &T::Context),
{
    type Position = T::Position;
    type Context = T::Context;
    type Error = T::Error;
    /// # 用途
    /// self 交付前执行检查，首次错误或耗尽时释放 active，之后持续耗尽。
    fn next(&mut self) -> Result<Option<Traverser<T::Position, T::Context>>, T::Error> {
        // 设计已确认：上游 Some 对引用调用 inspect 后原样交付；None/Err 清理再返回。
        // 异步上游 Pending 由上游保存进度；检查完成后同一次 poll 交付，不重复检查。
        self.next_inner()
    }
}
/// # 用途
/// upstream 为查询；每条成功结果向标准错误输出位置与上下文的 Debug 表示。
/// 惰性执行，不包含属性的隐式读取；输出可能包含调用者保存在上下文中的业务值。
/// 不改变结果或顺序；首次查询错误后耗尽，不为错误状态额外构造成功输出。
pub fn debug_results<'g, G, T>(upstream: T) -> Probe<'g, G, T, fn(&T::Position, &T::Context)>
where
    G: GraphBase + ?Sized + 'g,
    T: Traversal + TraversalView<'g, Graph = G>,
    T::Position: Debug,
    T::Context: Debug,
{
    traversal_probe_inner::debug_results(upstream)
}
/// # 用途
/// upstream 为查询，inspect 为同步只读检查闭包，对每条成功结果按序调用一次后交付原结果。
/// 不因构造而读取；不检查 Err 或 None，不改变过滤、终止或去重语义。
/// 检查可有日志等外部副作用，不保证回滚；panic 后不保证查询可恢复。
/// 异步版本仅异步推进上游，检查不 await，与交付之间不新增挂起点。
pub fn async_probe<'g, G, T, F>(upstream: T, inspect: F) -> Probe<'g, G, T, F>
where
    G: GraphBase + Sync + ?Sized + 'g,
    T: AsyncTraversal + TraversalView<'g, Graph = G>,
    F: FnMut(&T::Position, &T::Context) + Send,
{
    traversal_probe_inner::async_probe(upstream, inspect)
}
impl<'g, G, T, F> AsyncTraversal for Probe<'g, G, T, F>
where
    G: GraphBase + Sync + ?Sized + 'g,
    T: AsyncTraversal + TraversalView<'g, Graph = G>,
    F: FnMut(&T::Position, &T::Context) + Send,
{
    type Position = T::Position;
    type Context = T::Context;
    type Error = T::Error;
    /// # 用途
    /// self 交付前执行检查，首次错误或耗尽时释放 active，之后持续耗尽。
    fn next(
        &mut self,
    ) -> impl Future<Output = Result<Option<Traverser<T::Position, T::Context>>, T::Error>> + Send
    {
        // 设计已确认：上游 Some 对引用调用 inspect 后原样交付；None/Err 清理再返回。
        // 异步上游 Pending 由上游保存进度；检查完成后同一次 poll 交付，不重复检查。
        self.async_next_inner()
    }
}
/// # 用途
/// upstream 为查询；每条成功结果向标准错误输出位置与上下文的 Debug 表示。
/// 惰性执行，不包含属性的隐式读取；输出可能包含调用者保存在上下文中的业务值。
/// 不改变结果或顺序；首次查询错误后耗尽，不为错误状态额外构造成功输出。
pub fn async_debug_results<'g, G, T>(upstream: T) -> Probe<'g, G, T, fn(&T::Position, &T::Context)>
where
    G: GraphBase + Sync + ?Sized + 'g,
    T: AsyncTraversal + TraversalView<'g, Graph = G>,
    T::Position: Debug,
    T::Context: Debug,
{
    traversal_probe_inner::async_debug_results(upstream)
}
