//! 从有限结果流选出一条原结果，保留图位置供后续步骤使用。
#[path = "traversal_select_inner.rs"]
mod traversal_select_inner;
use crate::{AsyncTraversal, Traversal, TraversalView, Traverser};
use graph_core::GraphBase;
use std::{cmp::Ordering, future::Future};

/// # 用途
/// 保留比较所得的原结果；成功耗尽后最多交付一项，错误时不交付暂定优胜项。
/// 不要求 Clone，不缓存全部输入。上游须能结束，否则无法交付结果。
pub struct Selected<'g, G: GraphBase + ?Sized, T, F, P, C> {
    /// 与上游绑定的同一读取视图。
    view: &'g G,
    /// 尚未结束的上游及比较器；None 表示永久终止。
    active: Option<(T, F)>,
    /// 当前最优原项；异步等待上游时保存在步骤中。
    best: Option<Traverser<P, C>>,
}
impl<'g, G: GraphBase + ?Sized + 'g, T, F, P, C> TraversalView<'g> for Selected<'g, G, T, F, P, C> {
    type Graph = G;
    /// # 用途
    /// 返回固定视图，不推进查询。
    fn view(&self) -> &'g G {
        self.view
    }
}

/// # 用途
/// upstream 为有限上游；compare 以候选在前、暂定优胜项在后，Greater 才替换。构造不推进。
pub(crate) fn select_by<'g, G, T, F, P, C>(upstream: T, compare: F) -> Selected<'g, G, T, F, P, C>
where
    G: GraphBase + ?Sized + 'g,
    T: Traversal<Position = P, Context = C> + TraversalView<'g, Graph = G>,
    F: FnMut(&Traverser<P, C>, &Traverser<P, C>) -> Ordering,
{
    traversal_select_inner::select_by(upstream, compare)
}
impl<'g, G, T, F, P, C> Traversal for Selected<'g, G, T, F, P, C>
where
    G: GraphBase + ?Sized + 'g,
    T: Traversal<Position = P, Context = C> + TraversalView<'g, Graph = G>,
    F: FnMut(&Traverser<P, C>, &Traverser<P, C>) -> Ordering,
{
    type Position = P;
    type Context = C;
    type Error = T::Error;
    /// # 用途
    /// self 按序消费上游；成功耗尽交付保存的原项一次，首错原样报告，之后持续耗尽。

    fn next(&mut self) -> Result<Option<Traverser<P, C>>, T::Error> {
        // 设计已确认：首项直接存入 best；之后 compare(candidate,best) 为 Greater 才替换。
        // 在拉取下一项前保存比较结果；耗尽释放 active 并移出 best，首错释放两者且不输出。
        self.select_by_next_inner()
    }
}

/// # 用途
/// upstream 为有限上游；compare 以候选在前、暂定优胜项在后，Greater 才替换。构造不推进。
pub(crate) fn async_select_by<'g, G, T, F, P, C>(
    upstream: T,
    compare: F,
) -> Selected<'g, G, T, F, P, C>
where
    G: GraphBase + Sync + ?Sized + 'g,
    T: AsyncTraversal<Position = P, Context = C> + TraversalView<'g, Graph = G>,
    F: FnMut(&Traverser<P, C>, &Traverser<P, C>) -> Ordering + Send,
    P: Send,
    C: Send,
{
    traversal_select_inner::async_select_by(upstream, compare)
}
impl<'g, G, T, F, P, C> AsyncTraversal for Selected<'g, G, T, F, P, C>
where
    G: GraphBase + Sync + ?Sized + 'g,
    T: AsyncTraversal<Position = P, Context = C> + TraversalView<'g, Graph = G>,
    F: FnMut(&Traverser<P, C>, &Traverser<P, C>) -> Ordering + Send,
    P: Send,
    C: Send,
{
    type Position = P;
    type Context = C;
    type Error = T::Error;
    /// # 用途
    /// self 按序消费上游；成功耗尽交付保存的原项一次，首错原样报告，之后持续耗尽。
    /// 取消 Pending 保存暂定项和上游进度，不重做已完成的比较。
    fn next(&mut self) -> impl Future<Output = Result<Option<Traverser<P, C>>, T::Error>> + Send {
        // 设计已确认：首项直接存入 best；之后 compare(candidate,best) 为 Greater 才替换。
        // 在拉取下一项前保存比较结果；耗尽释放 active 并移出 best，首错释放两者且不输出。
        self.async_select_by_next_inner()
    }
}
