//! 指定节点身份的查询起点；同步与异步都在交付前检查当前视图可见性。
#[path = "source_inner.rs"]
mod traversal_source_inner;

use crate::traversal_view::TraversalView;
use crate::{AsyncTraversal, NodePosition, Traversal, TraversalError, Traverser};
use graph_core::{AsyncNodePresence, NodePresence};
use std::convert::Infallible;
use std::future::Future;
use std::pin::Pin;

impl<'g, G: NodePresence + ?Sized + 'g, I> TraversalView<'g> for NodesById<'g, G, I> {
    type Graph = G;
    /// # 用途
    /// 返回 self 创建时绑定的同一视图，不推进输入或检查存在性。
    fn view(&self) -> &'g G {
        self.view
    }
}

impl<'g, G: AsyncNodePresence + ?Sized + 'g, I> TraversalView<'g> for AsyncNodesById<'g, G, I> {
    type Graph = G;
    /// # 用途
    /// 返回 self 创建时绑定的同一视图，不启动读取或推进查询。
    fn view(&self) -> &'g G {
        self.view
    }
}

/// # 用途
/// 按指定顺序枚举存在且可见的节点，保留重复身份，不读取业务属性。
/// 固定借用 view；输入按需拉取，首次耗尽后释放输入并持续耗尽。
pub struct NodesById<'g, G: NodePresence + ?Sized, I> {
    /// 创建时绑定的唯一读取视图，所有起点检查均使用该视图。
    view: &'g G,
    /// 尚未检查的身份；None 表示已经耗尽并释放输入资源。
    ids: Option<I>,
}

/// # 用途
/// 创建指定 ID 的同步查询；view 为稳定读取视图，ids 为按查询顺序输入的身份。
/// 不提前检查身份或预收集输入，不修改图；缺失身份在 next 时跳过。
pub fn nodes_by_id<G, I>(view: &G, ids: I) -> NodesById<'_, G, I::IntoIter>
where
    G: NodePresence + ?Sized,
    I: IntoIterator<Item = G::NodeId>,
{
    traversal_source_inner::nodes_by_id(view, ids)
}

impl<G, I> Traversal for NodesById<'_, G, I>
where
    G: NodePresence + ?Sized,
    I: Iterator<Item = G::NodeId>,
{
    type Position = NodePosition<G::NodeId>;
    type Context = ();
    type Error = TraversalError<Infallible>;

    /// # 用途
    /// self 始终使用创建时的 view；返回下一个可见身份和单位上下文。
    /// 缺失项跳过，重复项保留；输入耗尽释放迭代器，之后持续 Ok(None)。
    fn next(&mut self) -> Result<Option<Traverser<Self::Position>>, Self::Error> {
        // 设计已确认：从 ids 拉取身份；缺失则继续，存在则交付。
        // ids 首次返回 None 后移除迭代器，之后不再读取输入或 view。
        self.next_inner()
    }
}

/// 在途检查只借用外部 view，不借用执行对象自身。
type PresenceCheck<'g, E> = Pin<Box<dyn Future<Output = Result<bool, E>> + Send + 'g>>;

/// 异步起点的真实执行阶段，保留取消后恢复所需的身份和读取操作。
enum NodeSourceStep<'g, N, E> {
    /// 可以从输入迭代器取得下一个身份。
    Ready,
    /// 已拉取身份，存在性读取尚未交付最终结果。
    Checking {
        /// 必须先完成检查再决定交付或跳过的身份。
        node: N,
        /// 已启动的读取；取消外层 next 不丢弃或重新创建它。
        pending: PresenceCheck<'g, E>,
    },
    /// 正常耗尽或已经报告首次错误，不再读取输入与视图。
    Finished,
}

/// # 用途
/// 在同一异步读取视图上逐条检查指定节点；不预收集，不跨输入并发。
/// 当前检查由 step 持有，取消 Pending 后恢复不跳过身份或重启检查。
pub struct AsyncNodesById<'g, G: AsyncNodePresence + ?Sized + 'g, I> {
    /// 整次查询绑定的外部读取视图，调用方负责其一致性。
    view: &'g G,
    /// 尚未开始检查的身份；终止时释放输入及其持有资源。
    ids: Option<I>,
    /// 当前身份、在途检查与终止标志的唯一所有者。
    step: NodeSourceStep<'g, G::NodeId, G::Error>,
}

/// # 用途
/// 创建异步指定 ID 查询；view 为固定读取视图，ids 为有序拥有型输入。
/// 创建时不读取图或提前检查身份；返回对象可移动到异步执行器。
/// 首次读取错误后终止；缺失节点跳过，不把读取错误伪装成缺失。
pub fn async_nodes_by_id<G, I>(view: &G, ids: I) -> AsyncNodesById<'_, G, I::IntoIter>
where
    G: AsyncNodePresence + ?Sized,
    G::NodeId: Send,
    I: IntoIterator<Item = G::NodeId>,
    I::IntoIter: Send,
{
    traversal_source_inner::async_nodes_by_id(view, ids)
}

impl<G, I> AsyncTraversal for AsyncNodesById<'_, G, I>
where
    G: AsyncNodePresence + ?Sized,
    G::NodeId: Send,
    I: Iterator<Item = G::NodeId> + Send,
{
    type Position = NodePosition<G::NodeId>;
    type Context = ();
    type Error = TraversalError<G::Error>;

    /// # 用途
    /// self 保持同一 view；返回下一可见节点、耗尽或首次读取错误。
    /// 取消 Pending 保留当前检查；错误及耗尽时释放输入和读取操作。
    fn next(
        &mut self,
    ) -> impl Future<Output = Result<Option<Traverser<Self::Position>>, Self::Error>> + Send {
        // 设计已确认：Ready 拉取身份并保存 Checking，再等待 pending。
        // true 转 Ready 并交付当前身份；false 转 Ready 并继续查下一项。
        // Err 先释放输入与读取操作、转 Finished，再交付一次错误。
        // 输入耗尽转 Finished 并释放输入；Finished 持续返回 Ok(None)。
        self.next_inner()
    }
}
