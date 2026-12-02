//! 保持当前位置与固定读取视图的上下文、过滤和错误转换组合器。
#[path = "traversal_adapt_inner.rs"]
mod traversal_adapt_inner;
use crate::{AsyncTraversal, Traversal, TraversalError, TraversalView, Traverser};
use graph_core::GraphBase;
use std::future::Future;

/// # 用途
/// 一对一转换上下文，保留当前位置，不要求旧或新上下文 Clone。
/// 同一表示支持同步和异步上游；回调为同步闭包，不在回调期间 await。
pub struct ContextMap<'g, G: GraphBase + ?Sized, T, F> {
    /// 从上游继承的固定外部视图，终止后仍保持同一身份。
    view: &'g G,
    /// 当前查询及回调；终止时整体释放，None 表示持续耗尽。
    active: Option<(T, F)>,
}
impl<'g, G, T, F> TraversalView<'g> for ContextMap<'g, G, T, F>
where
    G: GraphBase + ?Sized + 'g,
{
    type Graph = G;
    /// # 用途
    /// 返回 self 创建时从上游继承的视图，不执行回调或推进。
    fn view(&self) -> &'g G {
        self.view
    }
}

/// # 用途
/// upstream 为固定视图上的查询；callback 为消费旧上下文并产生新上下文的一对一转换。
/// 创建只消费输入并保存回调，不读取上游；首次错误或耗尽后释放输入与回调。
/// 位置保持不变，旧上下文移交回调，不隐式克隆。
/// 回调按输入顺序执行，panic 恢复不作保证。
pub fn map_context<'g, G, T, F, D>(upstream: T, callback: F) -> ContextMap<'g, G, T, F>
where
    G: GraphBase + ?Sized + 'g,
    T: TraversalView<'g, Graph = G> + Traversal,
    F: FnMut(&T::Position, T::Context) -> D,
    D: Sized,
{
    traversal_adapt_inner::map_context(upstream, callback)
}
impl<'g, G, T, F, D> Traversal for ContextMap<'g, G, T, F>
where
    G: GraphBase + ?Sized + 'g,
    T: TraversalView<'g, Graph = G> + Traversal,
    F: FnMut(&T::Position, T::Context) -> D,
    D: Sized,
{
    type Position = T::Position;
    type Context = D;
    type Error = T::Error;
    /// # 用途
    /// self 按输入顺序推进并执行本适配，保持同一读取视图与当前位置。
    /// 错误报告一次后耗尽；终止释放 active 及其上游资源，不继续执行回调。
    fn next(&mut self) -> Result<Option<Traverser<T::Position, D>>, T::Error> {
        // 设计已确认：无 active 则耗尽；读取一条结果，消费上下文调用 callback，保持位置并交付新值；Err/None 释放 active 后原样返回。
        self.next_inner()
    }
}

/// # 用途
/// upstream 为固定视图上的查询；callback 为消费旧上下文并产生新上下文的一对一转换。
/// 创建只消费输入并保存回调，不读取上游；首次错误或耗尽后释放输入与回调。
/// 位置保持不变，旧上下文移交回调，不隐式克隆。
/// 回调不 await，处理完已就绪输入后同一次 poll 交付或继续；Pending 只能来自取消安全的上游。
pub fn async_map_context<'g, G, T, F, D>(upstream: T, callback: F) -> ContextMap<'g, G, T, F>
where
    G: GraphBase + Sync + ?Sized + 'g,
    T: TraversalView<'g, Graph = G> + AsyncTraversal,
    F: FnMut(&T::Position, T::Context) -> D + Send,
    D: Send,
{
    traversal_adapt_inner::async_map_context(upstream, callback)
}
impl<'g, G, T, F, D> AsyncTraversal for ContextMap<'g, G, T, F>
where
    G: GraphBase + Sync + ?Sized + 'g,
    T: TraversalView<'g, Graph = G> + AsyncTraversal,
    F: FnMut(&T::Position, T::Context) -> D + Send,
    D: Send,
{
    type Position = T::Position;
    type Context = D;
    type Error = T::Error;
    /// # 用途
    /// self 按输入顺序推进并执行本适配，保持同一读取视图与当前位置。
    /// 错误报告一次后耗尽；终止释放 active 及其上游资源，不继续执行回调。
    fn next(
        &mut self,
    ) -> impl Future<Output = Result<Option<Traverser<T::Position, D>>, T::Error>> + Send {
        // 设计已确认：转换流程同 <ContextMap as Traversal>::next；仅上游推进可挂起，就绪后同步转换并交付，Pending 由上游保留。
        self.async_next_inner()
    }
}

/// # 用途
/// 过滤输出结果，不改变上游遍历的邻接发现策略，不代表递归剪枝。
/// 同一表示支持同步和异步上游；回调为同步闭包，不在回调期间 await。
pub struct Filter<'g, G: GraphBase + ?Sized, T, F> {
    /// 从上游继承的固定外部视图，终止后仍保持同一身份。
    view: &'g G,
    /// 当前查询及回调；终止时整体释放，None 表示持续耗尽。
    active: Option<(T, F)>,
}
impl<'g, G, T, F> TraversalView<'g> for Filter<'g, G, T, F>
where
    G: GraphBase + ?Sized + 'g,
{
    type Graph = G;
    /// # 用途
    /// 返回 self 创建时从上游继承的视图，不执行回调或推进。
    fn view(&self) -> &'g G {
        self.view
    }
}

/// # 用途
/// upstream 为固定视图上的查询；callback 为只读判断当前位置与上下文的谓词。
/// 创建只消费输入并保存回调，不读取上游；首次错误或耗尽后释放输入与回调。
/// false 仅丢弃当前输出；一个 next 可能扫描多个不匹配项。
/// 回调按输入顺序执行，panic 恢复不作保证。
pub fn filter_results<'g, G, T, F>(upstream: T, callback: F) -> Filter<'g, G, T, F>
where
    G: GraphBase + ?Sized + 'g,
    T: TraversalView<'g, Graph = G> + Traversal,
    F: FnMut(&T::Position, &T::Context) -> bool,
{
    traversal_adapt_inner::filter_results(upstream, callback)
}
impl<'g, G, T, F> Traversal for Filter<'g, G, T, F>
where
    G: GraphBase + ?Sized + 'g,
    T: TraversalView<'g, Graph = G> + Traversal,
    F: FnMut(&T::Position, &T::Context) -> bool,
{
    type Position = T::Position;
    type Context = T::Context;
    type Error = T::Error;
    /// # 用途
    /// self 按输入顺序推进并执行本适配，保持同一读取视图与当前位置。
    /// 错误报告一次后耗尽；终止释放 active 及其上游资源，不继续执行回调。
    fn next(&mut self) -> Result<Option<Traverser<T::Position, T::Context>>, T::Error> {
        // 设计已确认：循环读取；callback 为 true 交付原结果，false 继续，不剪枝；Err/None 释放 active 后原样返回。
        self.next_inner()
    }
}

/// # 用途
/// upstream 为固定视图上的查询；callback 为只读判断当前位置与上下文的谓词。
/// 创建只消费输入并保存回调，不读取上游；首次错误或耗尽后释放输入与回调。
/// false 仅丢弃当前输出；一个 next 可能扫描多个不匹配项。
/// 回调不 await，处理完已就绪输入后同一次 poll 交付或继续；Pending 只能来自取消安全的上游。
pub fn async_filter_results<'g, G, T, F>(upstream: T, callback: F) -> Filter<'g, G, T, F>
where
    G: GraphBase + Sync + ?Sized + 'g,
    T: TraversalView<'g, Graph = G> + AsyncTraversal,
    F: FnMut(&T::Position, &T::Context) -> bool + Send,
{
    traversal_adapt_inner::async_filter_results(upstream, callback)
}
impl<'g, G, T, F> AsyncTraversal for Filter<'g, G, T, F>
where
    G: GraphBase + Sync + ?Sized + 'g,
    T: TraversalView<'g, Graph = G> + AsyncTraversal,
    F: FnMut(&T::Position, &T::Context) -> bool + Send,
{
    type Position = T::Position;
    type Context = T::Context;
    type Error = T::Error;
    /// # 用途
    /// self 按输入顺序推进并执行本适配，保持同一读取视图与当前位置。
    /// 错误报告一次后耗尽；终止释放 active 及其上游资源，不继续执行回调。
    fn next(
        &mut self,
    ) -> impl Future<Output = Result<Option<Traverser<T::Position, T::Context>>, T::Error>> + Send
    {
        // 设计已确认：过滤流程同 <Filter as Traversal>::next；仅上游推进可挂起，就绪后判断及交付不 await。
        self.async_next_inner()
    }
}

/// # 用途
/// 仅映射 Execution 载荷，一致性错误保持原语义，不恢复或重试失败查询。
/// 同一表示支持同步和异步上游；回调为同步闭包，不在回调期间 await。
pub struct ErrorMap<'g, G: GraphBase + ?Sized, T, F> {
    /// 从上游继承的固定外部视图，终止后仍保持同一身份。
    view: &'g G,
    /// 当前查询及回调；终止时整体释放，None 表示持续耗尽。
    active: Option<(T, F)>,
}
impl<'g, G, T, F> TraversalView<'g> for ErrorMap<'g, G, T, F>
where
    G: GraphBase + ?Sized + 'g,
{
    type Graph = G;
    /// # 用途
    /// 返回 self 创建时从上游继承的视图，不执行回调或推进。
    fn view(&self) -> &'g G {
        self.view
    }
}

/// # 用途
/// upstream 为固定视图上的查询；callback 为链级 Execution 错误的转换。
/// 创建只消费输入并保存回调，不读取上游；首次错误或耗尽后释放输入与回调。
/// 映射错误不能将失败转为成功；所有一致性错误（缺失元素或端点）不调用回调。
/// 回调按输入顺序执行，panic 恢复不作保证。
pub fn map_execution_error<'g, G, T, F, E, D>(upstream: T, callback: F) -> ErrorMap<'g, G, T, F>
where
    G: GraphBase + ?Sized + 'g,
    T: TraversalView<'g, Graph = G> + Traversal<Error = TraversalError<E>>,
    F: FnMut(E) -> D,
{
    traversal_adapt_inner::map_execution_error(upstream, callback)
}
impl<'g, G, T, F, E, D> Traversal for ErrorMap<'g, G, T, F>
where
    G: GraphBase + ?Sized + 'g,
    T: TraversalView<'g, Graph = G> + Traversal<Error = TraversalError<E>>,
    F: FnMut(E) -> D,
{
    type Position = T::Position;
    type Context = T::Context;
    type Error = TraversalError<D>;
    /// # 用途
    /// self 按输入顺序推进并执行本适配，保持同一读取视图与当前位置。
    /// 错误报告一次后耗尽；终止释放 active 及其上游资源，不继续执行回调。
    fn next(&mut self) -> Result<Option<Traverser<T::Position, T::Context>>, TraversalError<D>> {
        // 设计已确认：读取一次上游，仅 Execution 调用 map 转换，一致性错误不映射；成功原样交付，Err/None 释放 active 后返回。
        self.next_inner()
    }
}

/// # 用途
/// upstream 为固定视图上的查询；callback 为链级 Execution 错误的转换。
/// 创建只消费输入并保存回调，不读取上游；首次错误或耗尽后释放输入与回调。
/// 映射错误不能将失败转为成功；所有一致性错误（缺失元素或端点）不调用回调。
/// 回调不 await，处理完已就绪输入后同一次 poll 交付或继续；Pending 只能来自取消安全的上游。
pub fn async_map_execution_error<'g, G, T, F, E, D>(
    upstream: T,
    callback: F,
) -> ErrorMap<'g, G, T, F>
where
    G: GraphBase + Sync + ?Sized + 'g,
    T: TraversalView<'g, Graph = G> + AsyncTraversal<Error = TraversalError<E>>,
    F: FnMut(E) -> D + Send,
{
    traversal_adapt_inner::async_map_execution_error(upstream, callback)
}
impl<'g, G, T, F, E, D> AsyncTraversal for ErrorMap<'g, G, T, F>
where
    G: GraphBase + Sync + ?Sized + 'g,
    T: TraversalView<'g, Graph = G> + AsyncTraversal<Error = TraversalError<E>>,
    F: FnMut(E) -> D + Send,
{
    type Position = T::Position;
    type Context = T::Context;
    type Error = TraversalError<D>;
    /// # 用途
    /// self 按输入顺序推进并执行本适配，保持同一读取视图与当前位置。
    /// 错误报告一次后耗尽；终止释放 active 及其上游资源，不继续执行回调。
    fn next(
        &mut self,
    ) -> impl Future<Output = Result<Option<Traverser<T::Position, T::Context>>, TraversalError<D>>> + Send
    {
        // 设计已确认：错误处理同 <ErrorMap as Traversal>::next；仅上游推进可挂起，就绪后的转换、清理与交付不 await。
        self.async_next_inner()
    }
}
