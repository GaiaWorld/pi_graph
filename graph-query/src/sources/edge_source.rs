//! 指定边身份的起点，复用端点能力检查存在性，不读取业务属性。
#[path = "edge_source_inner.rs"]
mod traversal_edge_source_inner;
use crate::{AsyncTraversal, EdgePosition, Traversal, TraversalError, TraversalView, Traverser};
use graph_core::{AsyncEdgeEndpoints, EdgeEndpoints};
use std::{convert::Infallible, future::Future, pin::Pin};
/// 边存在性检查进度，端点不进入结果。
enum EdgeSourceStep<'g, N, I, E> {
    /// 可以取下一输入身份。
    Ready,
    /// 已开始端点读取，取消外层等待后恢复同一操作。
    Checking {
        /// 当前尚未交付的边身份。
        edge: I,
        /// 只借外部视图的端点操作。
        pending: Pin<Box<dyn Future<Output = Result<Option<(N, N)>, E>> + Send + 'g>>,
    },
    /// 正常耗尽或首次错误后永久终止。
    Finished,
}
/// # 用途
/// 按输入顺序检查边端点，缺失跳过、重复保留，结果只含边 ID 与单位上下文。
pub struct EdgesById<'g, G: EdgeEndpoints + ?Sized + 'g, I> {
    /// 整次查询绑定的同一固定视图。
    view: &'g G,
    /// 尚未检查的身份输入；终止时释放。
    ids: Option<I>,
}
/// # 用途
/// view 为稳定读取视图，ids 为有序身份输入，创建不读取或预收集。
/// 首次推进才通过端点检查可见性；缺失、不可见或代际失效跳过，重复逐条检查。
/// 端点只用于检查并随即释放，不缓存；后续 source/target 重新读取同一视图。
/// 耗尽释放输入并永久停止，不读业务属性，不修改图。
pub fn edges_by_id<'g, G, I>(view: &'g G, ids: I) -> EdgesById<'g, G, I::IntoIter>
where
    G: EdgeEndpoints + ?Sized + 'g,
    I: IntoIterator<Item = G::EdgeId>,
{
    traversal_edge_source_inner::edges_by_id(view, ids)
}
impl<'g, G: EdgeEndpoints + ?Sized + 'g, I> TraversalView<'g> for EdgesById<'g, G, I> {
    type Graph = G;
    /// # 用途
    /// 返回 self 绑定视图，不检查身份或推进。
    fn view(&self) -> &'g G {
        self.view
    }
}
impl<'g, G, I> Traversal for EdgesById<'g, G, I>
where
    G: EdgeEndpoints + ?Sized + 'g,
    I: Iterator<Item = G::EdgeId>,
{
    type Position = EdgePosition<G::EdgeId>;
    type Context = ();
    type Error = TraversalError<Infallible>;
    /// # 用途
    /// self 按输入顺序交付下一个可见边，缺失继续，首错或耗尽清理后永久停止。
    fn next(&mut self) -> Result<Option<Traverser<Self::Position>>, Self::Error> {
        // 设计已确认：循环拉取边身份并通过同一 view 的 endpoints 检查。
        // Some 释放端点后交付原身份及单位上下文，None 继续；输入耗尽释放输入并永久停止。
        self.next_inner()
    }
}
/// # 用途
/// 按输入顺序检查边端点，缺失跳过、重复保留，结果只含边 ID 与单位上下文。
pub struct AsyncEdgesById<'g, G: AsyncEdgeEndpoints + ?Sized + 'g, I> {
    /// 整次查询绑定的同一固定视图。
    view: &'g G,
    /// 尚未检查的身份输入；终止时释放。
    ids: Option<I>,
    /// 当前身份和在途端点读取的唯一所有者。
    step: EdgeSourceStep<'g, G::NodeId, G::EdgeId, G::Error>,
}
/// # 用途
/// view 为稳定读取视图，ids 为有序身份输入，创建不读取或预收集。
/// 首次推进才通过端点检查可见性；缺失、不可见或代际失效跳过，重复逐条检查。
/// 端点只用于检查并随即释放，不缓存；后续 source/target 重新读取同一视图。
/// 耗尽释放输入并永久停止，不读业务属性，不修改图。读取首错报告一次后停止；取消 next 保存当前身份和读取操作。
pub fn async_edges_by_id<'g, G, I>(view: &'g G, ids: I) -> AsyncEdgesById<'g, G, I::IntoIter>
where
    G: AsyncEdgeEndpoints + ?Sized + 'g,
    I: IntoIterator<Item = G::EdgeId>,
    I::IntoIter: Send,
    G::EdgeId: Send,
{
    traversal_edge_source_inner::async_edges_by_id(view, ids)
}
impl<'g, G: AsyncEdgeEndpoints + ?Sized + 'g, I> TraversalView<'g> for AsyncEdgesById<'g, G, I> {
    type Graph = G;
    /// # 用途
    /// 返回 self 绑定视图，不检查身份或推进。
    fn view(&self) -> &'g G {
        self.view
    }
}
impl<'g, G, I> AsyncTraversal for AsyncEdgesById<'g, G, I>
where
    G: AsyncEdgeEndpoints + ?Sized + 'g,
    I: Iterator<Item = G::EdgeId> + Send,
    G::EdgeId: Send,
{
    type Position = EdgePosition<G::EdgeId>;
    type Context = ();
    type Error = TraversalError<G::Error>;
    /// # 用途
    /// self 按输入顺序交付下一个可见边，缺失继续，首错或耗尽清理后永久停止。
    fn next(
        &mut self,
    ) -> impl Future<Output = Result<Option<Traverser<Self::Position>>, Self::Error>> + Send {
        // 设计已确认：Ready 拉取边身份并保存 Checking 的边和端点 Future 后等待；Pending 保留。
        // Some 释放端点后交付原身份及单位上下文，None 继续；输入耗尽释放输入并永久停止。
        // 读取错误包装 Execution，先清理输入及操作再报告，之后不再读取。
        self.next_inner()
    }
}
