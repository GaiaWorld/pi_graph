//! 有界递归展开；前序深度优先，后继子查询先经剪枝判定再创建。
#[path = "traversal_expand_inner.rs"]
mod traversal_expand_inner;
use crate::{AsyncTraversal, ExpandControl, Traversal, TraversalView, Traverser};
use graph_core::GraphBase;
use std::future::Future;

/// 一个尚未耗尽的后继子查询及其结果对应的深度。
struct ExpandFrame<S> {
    /// 当前祖先的后继子查询；子树完成后恢复读取下一个兄弟。
    child: S,
    /// 该子查询交付的每个后继对应的跳数；始终不超过 max_hops。
    depth: usize,
}

/// # 用途
/// 按输入顺序作有界前序深度优先展开，保持后继子查询的原顺序。
/// 不自动全局去重；环受 max_hops 限制，显式 dedup 仅影响输出不减少递归工作。
/// 活跃子查询数量随深度增长，后端必须允许这些读取同时存活。
pub struct Expand<'g, G: GraphBase + ?Sized, T, F, D, S, P, C> {
    /// 上游唯一绑定的读取视图。
    view: &'g G,
    /// 上游、后继构造回调和控制回调；结束时整体释放。
    active: Option<(T, F, D)>,
    /// 活动祖先帧，末项最深，按邻接正序深度优先恢复。
    frames: Vec<ExpandFrame<S>>,
    /// 尚未判定或输出的候选及其跳数，异步取消后仍由执行对象持有。
    candidate: Option<(Traverser<P, C>, usize)>,
    /// 已判定需要下降的结果及后继跳数；先交付当前结果，下次推进再创建后继。
    descend: Option<(Traverser<P, C>, usize)>,
    /// 必须显式给定的最大跳数；0 只处理起点，不创建后继查询。
    max_hops: usize,
}
impl<'g, G: GraphBase + ?Sized + 'g, T, F, D, S, P, C> TraversalView<'g>
    for Expand<'g, G, T, F, D, S, P, C>
{
    type Graph = G;
    /// # 用途
    /// 返回绑定视图，不读取后继或改变展开进度。
    fn view(&self) -> &'g G {
        self.view
    }
}
/// # 用途
/// upstream 为起点流；max_hops 是最大跳数，起点深度 0，0 不读取后继。
/// children 同步构造同一 view 上的后继查询，须返回与输入相同的位置及上下文类型。
/// decide 在创建后继前取得候选位置、上下文及深度，分别决定输出和下降或终止本次展开。
/// descend=false 或到达上限时绝不调用 children；需要输出且下降时克隆候选供后续构造。
/// 不跨外层子查询传播 Stop；正常耗尽和首错释放全部帧与上游，不自动重试或去重。
/// 回调不 await，异步版本只异步推进上游及后继；view 必须支持多游标同时存活。
pub fn expand<'g, G, T, F, D, S>(
    upstream: T,
    max_hops: usize,
    children: F,
    decide: D,
) -> Expand<'g, G, T, F, D, S, T::Position, T::Context>
where
    G: GraphBase + ?Sized + 'g,
    T: Traversal + TraversalView<'g, Graph = G>,
    T::Position: Clone,
    T::Context: Clone,
    S: Traversal<Position = T::Position, Context = T::Context, Error = T::Error>
        + TraversalView<'g, Graph = G>,
    F: FnMut(&'g G, Traverser<T::Position, T::Context>) -> S,
    D: FnMut(&T::Position, &T::Context, usize) -> ExpandControl,
{
    traversal_expand_inner::expand(upstream, max_hops, children, decide)
}
impl<'g, G, T, F, D, S> Traversal for Expand<'g, G, T, F, D, S, T::Position, T::Context>
where
    G: GraphBase + ?Sized + 'g,
    T: Traversal + TraversalView<'g, Graph = G>,
    T::Position: Clone,
    T::Context: Clone,
    S: Traversal<Position = T::Position, Context = T::Context, Error = T::Error>
        + TraversalView<'g, Graph = G>,
    F: FnMut(&'g G, Traverser<T::Position, T::Context>) -> S,
    D: FnMut(&T::Position, &T::Context, usize) -> ExpandControl,
{
    type Position = T::Position;
    type Context = T::Context;
    type Error = T::Error;
    /// # 用途
    /// self 按正序 DFS 交付下一被允许输出的候选；循环跳过隐藏候选但仍按决定下降。
    /// Pending 时保留当前候选、待下降结果及祖先帧，不重复调用已完成判定或后继构造。
    fn next(&mut self) -> Result<Option<Traverser<T::Position, T::Context>>, T::Error> {
        // 设计已确认：先处理待下降结果，创建并保存下一层子查询；从最深帧读取候选。
        // 帧耗尽弹出并回退；全部帧耗尽才向起点流取得下一深度 0 结果。
        // 对候选只判定一次：Stop 清空全部状态，可选择交付最后结果。
        // Continue 在深度小于 max_hops 且 descend=true 时保存下降计划；emit=true 先交付当前项。
        // 不输出则继续内部循环；达到上限不创建后继，不增加深度以避免上溢。
        // 任一读取 Err 清理全部活动状态后报告一次；之后持续耗尽。
        self.next_inner()
    }
}
/// # 用途
/// upstream 为起点流；max_hops 是最大跳数，起点深度 0，0 不读取后继。
/// children 同步构造同一 view 上的后继查询，须返回与输入相同的位置及上下文类型。
/// decide 在创建后继前取得候选位置、上下文及深度，分别决定输出和下降或终止本次展开。
/// descend=false 或到达上限时绝不调用 children；需要输出且下降时克隆候选供后续构造。
/// 不跨外层子查询传播 Stop；正常耗尽和首错释放全部帧与上游，不自动重试或去重。
/// 回调不 await，异步版本只异步推进上游及后继；view 必须支持多游标同时存活。
pub fn async_expand<'g, G, T, F, D, S>(
    upstream: T,
    max_hops: usize,
    children: F,
    decide: D,
) -> Expand<'g, G, T, F, D, S, T::Position, T::Context>
where
    G: GraphBase + Sync + ?Sized + 'g,
    T: AsyncTraversal + TraversalView<'g, Graph = G>,
    T::Position: Clone,
    T::Context: Clone,
    S: AsyncTraversal<Position = T::Position, Context = T::Context, Error = T::Error>
        + TraversalView<'g, Graph = G>,
    F: FnMut(&'g G, Traverser<T::Position, T::Context>) -> S + Send,
    D: FnMut(&T::Position, &T::Context, usize) -> ExpandControl + Send,
{
    traversal_expand_inner::async_expand(upstream, max_hops, children, decide)
}
impl<'g, G, T, F, D, S> AsyncTraversal for Expand<'g, G, T, F, D, S, T::Position, T::Context>
where
    G: GraphBase + Sync + ?Sized + 'g,
    T: AsyncTraversal + TraversalView<'g, Graph = G>,
    T::Position: Clone,
    T::Context: Clone,
    S: AsyncTraversal<Position = T::Position, Context = T::Context, Error = T::Error>
        + TraversalView<'g, Graph = G>,
    F: FnMut(&'g G, Traverser<T::Position, T::Context>) -> S + Send,
    D: FnMut(&T::Position, &T::Context, usize) -> ExpandControl + Send,
{
    type Position = T::Position;
    type Context = T::Context;
    type Error = T::Error;
    /// # 用途
    /// self 按正序 DFS 交付下一被允许输出的候选；循环跳过隐藏候选但仍按决定下降。
    /// Pending 时保留当前候选、待下降结果及祖先帧，不重复调用已完成判定或后继构造。
    fn next(
        &mut self,
    ) -> impl Future<Output = Result<Option<Traverser<T::Position, T::Context>>, T::Error>> + Send
    {
        // 设计已确认：前序、剪枝及终止同 <Expand as Traversal>::next。
        // await 前保存 candidate、descend 和 frames，恢复不重复 decide 或 children；就绪同次 poll 交付。
        self.async_next_inner()
    }
}
