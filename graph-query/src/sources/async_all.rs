//! 异步全图身份源，保存游标创建与推进状态。
#[path = "async_all_inner.rs"]
mod traversal_async_all_inner;
use crate::{AsyncTraversal, EdgePosition, NodePosition, TraversalError, TraversalView, Traverser};
use graph_core::{AsyncCursor, AsyncEdgeIds, AsyncNodeIds};
use std::{future::Future, pin::Pin};
/// 单次枚举准备及推进状态，创建操作只借外部视图。
enum AllStep<'g, R: AsyncCursor, E> {
    /// 尚未调用后端。
    New,
    /// 正在创建唯一游标。
    Opening(
        /// 取消外层等待后保留的创建操作。
        Pin<Box<dyn Future<Output = Result<R, E>> + Send + 'g>>,
    ),
    /// 已打开的可取消恢复游标。
    Reading(
        /// 当前枚举及在途分页进度。
        R,
    ),
    /// 首错或耗尽后永久结束。
    Finished,
}
/// # 用途
/// 异步全图nodes源，不重查已由枚举保证可见的身份，不要求业务数据 Clone/static。
pub struct AsyncAllNodes<'g, G: AsyncNodeIds + ?Sized + 'g> {
    /// 整次查询绑定的外部固定视图。
    view: &'g G,
    /// 游标创建、在途读取及终止状态的唯一所有者。
    step: AllStep<'g, G::Cursor<'g>, G::Error>,
}
/// # 用途
/// view 为稳定读取视图，创建只保存借用；首次推进才打开全图枚举。
/// 保留后端顺序，每身份一次，无结果缓存或身份重查；首错包装 Execution 并永久耗尽。
/// 取消 next 保留创建操作或游标，Drop 释放本地状态，远端回收遵循后端契约。
pub fn async_all_nodes<G: AsyncNodeIds + ?Sized>(view: &G) -> AsyncAllNodes<'_, G>
where
    G::NodeId: Send,
{
    traversal_async_all_inner::async_all_nodes(view)
}
impl<'g, G: AsyncNodeIds + ?Sized + 'g> TraversalView<'g> for AsyncAllNodes<'g, G> {
    type Graph = G;
    /// # 用途
    /// 返回 self 的固定视图，不打开枚举。
    fn view(&self) -> &'g G {
        self.view
    }
}
impl<'g, G: AsyncNodeIds + ?Sized + 'g> AsyncTraversal for AsyncAllNodes<'g, G>
where
    G::NodeId: Send,
{
    type Position = NodePosition<G::NodeId>;
    type Context = ();
    type Error = TraversalError<G::Error>;
    /// # 用途
    /// self 按后端顺序交付下一身份；创建或推进首错后释放状态并永久耗尽。
    fn next(
        &mut self,
    ) -> impl Future<Output = Result<Option<Traverser<Self::Position>>, Self::Error>> + Send {
        // 设计已确认：New 启动创建并先保存 Opening 再等待；成功转 Reading，Pending 保留同一次创建。
        // Reading 推进取消安全游标，Some 包装位置和单位上下文同次 poll 交付，不重复检查存在性。
        // 任一 Err 置 Finished 清理资源并报告 Execution；None 清理后永久结束。
        self.next_inner()
    }
}
/// # 用途
/// 异步全图edges源，不重查已由枚举保证可见的身份，不要求业务数据 Clone/static。
pub struct AsyncAllEdges<'g, G: AsyncEdgeIds + ?Sized + 'g> {
    /// 整次查询绑定的外部固定视图。
    view: &'g G,
    /// 游标创建、在途读取及终止状态的唯一所有者。
    step: AllStep<'g, G::Cursor<'g>, G::Error>,
}
/// # 用途
/// view 为稳定读取视图，创建只保存借用；首次推进才打开全图枚举。
/// 保留后端顺序，每身份一次，无结果缓存或身份重查；首错包装 Execution 并永久耗尽。
/// 取消 next 保留创建操作或游标，Drop 释放本地状态，远端回收遵循后端契约。
pub fn async_all_edges<G: AsyncEdgeIds + ?Sized>(view: &G) -> AsyncAllEdges<'_, G>
where
    G::EdgeId: Send,
{
    traversal_async_all_inner::async_all_edges(view)
}
impl<'g, G: AsyncEdgeIds + ?Sized + 'g> TraversalView<'g> for AsyncAllEdges<'g, G> {
    type Graph = G;
    /// # 用途
    /// 返回 self 的固定视图，不打开枚举。
    fn view(&self) -> &'g G {
        self.view
    }
}
impl<'g, G: AsyncEdgeIds + ?Sized + 'g> AsyncTraversal for AsyncAllEdges<'g, G>
where
    G::EdgeId: Send,
{
    type Position = EdgePosition<G::EdgeId>;
    type Context = ();
    type Error = TraversalError<G::Error>;
    /// # 用途
    /// self 按后端顺序交付下一身份；创建或推进首错后释放状态并永久耗尽。
    fn next(
        &mut self,
    ) -> impl Future<Output = Result<Option<Traverser<Self::Position>>, Self::Error>> + Send {
        // 设计已确认：New 启动创建并先保存 Opening 再等待；成功转 Reading，Pending 保留同一次创建。
        // Reading 推进取消安全游标，Some 包装位置和单位上下文同次 poll 交付，不重复检查存在性。
        // 任一 Err 置 Finished 清理资源并报告 Execution；None 清理后永久结束。
        self.next_inner()
    }
}
