//! 将已有 Walker 的节点序列桥接到固定视图查询，不重新定义遍历算法。
#[path = "traversal_walk_inner.rs"]
mod traversal_walk_inner;
use crate::{
    AsyncTraversal, AsyncWalker, NodePosition, Traversal, TraversalError, TraversalView, Traverser,
    Walker,
};
use graph_core::{AsyncOutNeighbors, GraphBase};
use graph_walk::{AsyncBfs, AsyncDfs};
use std::{convert::Infallible, future::Future};

impl<'g, G: AsyncOutNeighbors + ?Sized + 'g> TraversalView<'g> for AsyncBfs<'g, G> {
    type Graph = G;

    /// # 用途
    /// 返回 Walker 创建时绑定的原图，不推进遍历。
    fn view(&self) -> &'g G {
        AsyncBfs::view(self)
    }
}

impl<'g, G: AsyncOutNeighbors + ?Sized + 'g> TraversalView<'g> for AsyncDfs<'g, G> {
    type Graph = G;

    /// # 用途
    /// 返回 Walker 创建时绑定的原图，不推进遍历。
    fn view(&self) -> &'g G {
        AsyncDfs::view(self)
    }
}

/// # 用途
/// 保存同一图及同步 Walker；原顺序、节点去重及当前进度均由 Walker 决定。
pub struct WalkSource<'g, G: GraphBase + ?Sized, W> {
    /// 初始化 Walker 时对应的同一外部图，拓扑须稳定。
    view: &'g G,
    /// 尚未终止的 Walker，耗尽时释放；None 表示永久耗尽。
    walker: Option<W>,
}
/// # 用途
/// 保存固定视图和异步 Walker，取消外层推进后由原 Walker 保留进度。
pub struct AsyncWalkSource<'g, G: GraphBase + ?Sized, W> {
    /// 从 Walker 的 TraversalView 取得的同一外部视图。
    view: &'g G,
    /// 当前 Walker 的唯一所有者；错误或耗尽时释放。
    walker: Option<W>,
}
/// # 用途
/// view 必须为 walker 初始化及此前推进所用的同一图，不能只保证类型相同。
/// walker 可以已经部分推进；构造只转移剩余进度，不重新初始化或验证身份。
/// 输出单位上下文，保留原遍历顺序与去重；同步 DFS 仍保持兄弟逆序。
pub fn walk<'g, G: GraphBase + ?Sized, W: Walker<G>>(
    view: &'g G,
    walker: W,
) -> WalkSource<'g, G, W> {
    traversal_walk_inner::walk(view, walker)
}
/// # 用途
/// walker 为暴露固定视图的异步遍历，构造不推进；视图从其自身取得，不接收替换图。
/// 输出单位上下文，原错误包装为 Execution；保留顺序、去重及取消恢复语义。
pub fn async_walk<'g, G, W>(walker: W) -> AsyncWalkSource<'g, G, W>
where
    G: GraphBase + Sync + ?Sized + 'g,
    W: AsyncWalker<NodeId = G::NodeId> + TraversalView<'g, Graph = G>,
    G::NodeId: Send,
{
    traversal_walk_inner::async_walk(walker)
}
impl<'g, G: GraphBase + ?Sized + 'g, W> TraversalView<'g> for WalkSource<'g, G, W> {
    type Graph = G;
    /// # 用途
    /// self 为桥接状态；返回绑定图，不推进 Walker。
    fn view(&self) -> &'g G {
        self.view
    }
}
impl<'g, G: GraphBase + ?Sized + 'g, W> TraversalView<'g> for AsyncWalkSource<'g, G, W> {
    type Graph = G;
    /// # 用途
    /// self 为桥接状态；返回原 Walker 固定视图，不推进。
    fn view(&self) -> &'g G {
        self.view
    }
}
impl<G: GraphBase + ?Sized, W: Walker<G>> Traversal for WalkSource<'_, G, W> {
    type Position = NodePosition<G::NodeId>;
    type Context = ();
    type Error = TraversalError<Infallible>;
    /// # 用途
    /// self 为剩余遍历进度；返回下一节点或永久耗尽，不更改图、不额外去重。
    fn next(&mut self) -> Result<Option<Traverser<Self::Position>>, Self::Error> {
        // 设计已确认：无 walker 则 None；否则在 view 上推进一次，身份包装为单位上下文结果。
        // 原 Walker 返回 None 时释放状态，后续不再调用 Walker。
        self.next_inner()
    }
}
impl<G, W> AsyncTraversal for AsyncWalkSource<'_, G, W>
where
    G: GraphBase + Sync + ?Sized,
    W: AsyncWalker<NodeId = G::NodeId>,
    G::NodeId: Send,
{
    type Position = NodePosition<G::NodeId>;
    type Context = ();
    type Error = TraversalError<W::Error>;
    /// # 用途
    /// self 为固定视图上的剩余进度；首错包装为 Execution，首错或耗尽释放 Walker。
    /// 取消 Pending 保留原 Walker，不重建；原 Walker 就绪时同次 poll 包装并交付身份。
    fn next(
        &mut self,
    ) -> impl Future<Output = Result<Option<Traverser<Self::Position>>, Self::Error>> + Send {
        // 设计已确认：借当前 walker 调用 next；Pending 取消由原 Walker 维护进度。
        // Some 原样包装；Err 或 None 先释放 walker，再返回，之后持续 None。
        self.next_inner()
    }
}
