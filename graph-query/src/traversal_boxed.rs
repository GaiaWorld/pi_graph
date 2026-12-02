//! 擦除查询组合类型，保留结果、错误和固定读取视图。
#[path = "traversal_boxed_inner.rs"]
mod traversal_boxed_inner;
use crate::{AsyncTraversal, Traversal, TraversalView, Traverser};
use graph_core::GraphBase;
use std::future::Future;
use std::pin::Pin;

/// # 用途
/// 擦除同步查询的具体组合类型，不要求结果 Clone 或查询 Send。
pub struct BoxedTraversal<'g, 'q, G: GraphBase + ?Sized, P, C, E> {
    /// 从原查询继承的同一外部视图，不因装箱更换。
    view: &'g G,
    /// 动态查询的唯一所有者；终止后释放，None 表示永久耗尽。
    active: Option<Box<dyn Traversal<Position = P, Context = C, Error = E> + 'q>>,
}

/// 为非 dyn 兼容的 AsyncTraversal 提供内部对象安全桥接，不改变推进语义。
trait ErasedAsync<P, C, E>: Send {
    /// # 用途
    /// self 为原查询状态；返回仅借用当前推进期的 Send Future。
    /// 丢弃 Future 不丢弃原查询，恢复依赖原 AsyncTraversal 的取消安全契约。
    fn next_erased(
        &mut self,
    ) -> Pin<Box<dyn Future<Output = Result<Option<Traverser<P, C>>, E>> + Send + '_>>;
}

/// # 用途
/// 擦除异步查询具体组合类型；不装箱或字符串化业务错误，保持结果类型。
pub struct BoxedAsyncTraversal<'g, 'q, G: GraphBase + ?Sized, P, C, E> {
    /// 原查询绑定的唯一读取视图。
    view: &'g G,
    /// 保留取消恢复状态的原查询；只在错误、耗尽或 Drop 时释放。
    active: Option<Box<dyn ErasedAsync<P, C, E> + 'q>>,
}

/// # 用途
/// query 为固定视图上的同步查询；装箱只转移所有权，不提前推进。
/// 'q 为查询及捕获闭包的有效期，'g 为外部视图有效期；不强制静态生命周期。
/// 后续结果与顺序不变；错误和耗尽时释放内部查询，之后持续耗尽。
pub fn boxed<'g, 'q, G, T>(query: T) -> BoxedTraversal<'g, 'q, G, T::Position, T::Context, T::Error>
where
    G: GraphBase + ?Sized + 'g,
    T: Traversal + TraversalView<'g, Graph = G> + 'q,
{
    traversal_boxed_inner::boxed(query)
}

/// # 用途
/// query 为取消安全的异步查询；装箱不创建读取请求或并发推进。
/// 取消 next 仅丢弃转接 Future，原查询状态仍由包装对象持有；Drop 则释放查询。
/// 'q 不要求等于 'g，也不要求 'static；只在需要时为每次推进装箱 Future。
pub fn boxed_async<'g, 'q, G, T>(
    query: T,
) -> BoxedAsyncTraversal<'g, 'q, G, T::Position, T::Context, T::Error>
where
    G: GraphBase + Sync + ?Sized + 'g,
    T: AsyncTraversal + TraversalView<'g, Graph = G> + 'q,
{
    traversal_boxed_inner::boxed_async(query)
}

impl<G: GraphBase + ?Sized, P, C, E> Traversal for BoxedTraversal<'_, '_, G, P, C, E> {
    type Position = P;
    type Context = C;
    type Error = E;
    /// # 用途
    /// 推进 self 中的动态查询；首次 Err 或 None 后释放，之后持续耗尽。
    fn next(&mut self) -> Result<Option<Traverser<P, C>>, E> {
        // 设计已确认：无 active 耗尽；转接一次，Some 原样交付，None/Err 释放 active 后返回。
        self.next_inner()
    }
}
impl<G: GraphBase + Sync + ?Sized, P: Send, C: Send, E> AsyncTraversal
    for BoxedAsyncTraversal<'_, '_, G, P, C, E>
{
    type Position = P;
    type Context = C;
    type Error = E;
    /// # 用途
    /// self 保有原异步状态；Pending 取消可恢复，终止时释放动态查询。
    fn next(&mut self) -> impl Future<Output = Result<Option<Traverser<P, C>>, E>> + Send {
        // 设计已确认：无 active 耗尽；调用对象安全转接，Pending 的进度保存在原查询。
        // Some 同次 poll 交付；None/Err 先释放 active，再返回最终状态。
        self.next_inner()
    }
}
impl<'g, G: GraphBase + ?Sized + 'g, P, C, E> TraversalView<'g>
    for BoxedTraversal<'g, '_, G, P, C, E>
{
    type Graph = G;
    /// # 用途
    /// 返回装箱前查询绑定的同一视图，不推进。
    fn view(&self) -> &'g G {
        self.view
    }
}
impl<'g, G: GraphBase + ?Sized + 'g, P, C, E> TraversalView<'g>
    for BoxedAsyncTraversal<'g, '_, G, P, C, E>
{
    type Graph = G;
    /// # 用途
    /// 返回装箱前查询绑定的同一视图，不推进。
    fn view(&self) -> &'g G {
        self.view
    }
}
