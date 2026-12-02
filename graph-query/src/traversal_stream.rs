//! 标准 Stream 桥接：在途操作拥有查询，禁止保存借用自身的 Future。
//!
//! 外部借用输出不能被桥接接口延长为 static：
//! ```compile_fail
//! use graph_query::{AsyncTraversal,async_values,values_stream};
//! use futures_core::Stream;
//! fn cannot_escape<'a,T>(query:T,text:&'a str)->impl Stream<Item=Result<&'static str,T::Error>>
//! where T:AsyncTraversal+'a,T::Error:'a {
//!     values_stream(async_values(query,move |_|text))
//! }
//! ```
#[path = "traversal_stream_inner.rs"]
mod traversal_stream_inner;
use crate::{AsyncTraversal, AsyncTryValues, AsyncValues, AwaitValues, Traverser};
use futures_core::Stream;
use std::{
    future::Future,
    pin::Pin,
    task::{Context, Poll},
};
/// 单次拥有型推进操作，结束时归还查询及结果；仅借外部会话。
type Advance<'q, Q, V, E> = Pin<Box<dyn Future<Output = (Q, Result<Option<V>, E>)> + Send + 'q>>;
/// Stream 唯一执行状态；不存在借用自身的查询或临时结果。
enum StreamStep<'q, Q, V, E> {
    /// 可以将拥有查询转入一次推进操作。
    Ready(
        /// 下一次推进使用的查询。
        Q,
    ),
    /// 正在推进，查询完全由 Future 拥有。
    Polling(
        /// 取消等待后仍保留的同一操作。
        Advance<'q, Q, V, E>,
    ),
    /// 首错或正常耗尽后永久结束。
    Finished,
}
/// # 用途
/// 运行时无关的标准 Stream，逐项交付 Result；保留重复、顺序和首次错误。
/// Q 可借外部视图，生命周期为 'q；不要求 Q、结果或回调 Clone/static/Unpin。
pub struct QueryStream<'q, Q, V, E> {
    /// 当前查询或拥有查询的在途推进操作。
    step: StreamStep<'q, Q, V, E>,
    /// 只负责启动一次拥有型推进，不持有额外业务状态。
    advance: fn(Q) -> Advance<'q, Q, V, E>,
}
// 查询只在未固定位置的 Ready 中移动，在途 Future 已独立固定于 Box，无结构性 pin 字段。
impl<Q, V, E> Unpin for QueryStream<'_, Q, V, E> {}
impl<'q, Q, V, E> Stream for QueryStream<'q, Q, V, E>
where
    Q: Send + 'q,
    V: Send + 'q,
    E: 'q,
{
    type Item = Result<V, E>;
    /// # 用途
    /// self 是唯一 Stream 状态，cx 为当前任务唤醒上下文；返回下一值、一次错误或持续耗尽。
    /// Pending 保留同一推进 Future，并沿用其 waker 注册；不忙轮询、不预取下一结果。
    /// 丢弃 next 等待不丢操作，Drop 整个 Stream 释放本地状态，不撤销远端副作用。
    fn poll_next(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        // 设计已确认：Ready 将 Q 移入 advance 返回的 Future，保存 Polling 后才 poll。
        // Pending 保持同一 Future；Ready((query,Ok(Some(value)))) 保存 Ready(query)，同次 poll 交付值。
        // Ready 的 Err/None 丢弃归还的 query 并置 Finished，报告一次错误或耗尽；Finished 持续 None。
        self.poll_next_inner(cx)
    }
}
/// # 用途
/// query 为被消费的异步查询，输出完整位置及上下文；创建不推进，不引入回调或新错误。
/// 首错报告一次后永久耗尽；轮询状态和取消语义见 QueryStream::poll_next。
/// 支持非 static 外部借用及非 Unpin 查询；Stream 生命周期不超过 query 捕获资源。
pub fn traversal_stream<'q, T>(
    query: T,
) -> QueryStream<'q, T, Traverser<T::Position, T::Context>, T::Error>
where
    T: AsyncTraversal + 'q,
    T::Error: 'q,
{
    traversal_stream_inner::traversal_stream(query)
}
/// # 用途
/// query 为被消费的异步业务值流，输出业务值；创建不推进，不引入回调或新错误。
/// 首错报告一次后永久耗尽；轮询状态和取消语义见 QueryStream::poll_next。
/// 支持非 static 外部借用及非 Unpin 查询；Stream 生命周期不超过 query 捕获资源。
pub fn values_stream<'q, T, F, V>(
    query: AsyncValues<T, F>,
) -> QueryStream<'q, AsyncValues<T, F>, V, T::Error>
where
    T: AsyncTraversal + 'q,
    F: FnMut(Traverser<T::Position, T::Context>) -> V + Send + 'q,
    V: Send + 'q,
    T::Error: 'q,
{
    traversal_stream_inner::values_stream(query)
}
/// # 用途
/// query 为被消费的异步业务值流，输出业务值；创建不推进，不引入回调或新错误。
/// 首错报告一次后永久耗尽；轮询状态和取消语义见 QueryStream::poll_next。
/// 支持非 static 外部借用及非 Unpin 查询；Stream 生命周期不超过 query 捕获资源。
pub fn try_values_stream<'q, T, F, V>(
    query: AsyncTryValues<T, F>,
) -> QueryStream<'q, AsyncTryValues<T, F>, V, T::Error>
where
    T: AsyncTraversal + 'q,
    F: FnMut(Traverser<T::Position, T::Context>) -> Result<V, T::Error> + Send + 'q,
    V: Send + 'q,
    T::Error: 'q,
{
    traversal_stream_inner::try_values_stream(query)
}
/// # 用途
/// query 为被消费的异步业务值流，输出业务值；创建不推进，不引入回调或新错误。
/// 首错报告一次后永久耗尽；轮询状态和取消语义见 QueryStream::poll_next。
/// 支持非 static 外部借用及非 Unpin 查询；Stream 生命周期不超过 query 捕获资源。
pub fn await_values_stream<'q, T, F, U, V>(
    query: AwaitValues<T, F, U>,
) -> QueryStream<'q, AwaitValues<T, F, U>, V, T::Error>
where
    T: AsyncTraversal + 'q,
    F: FnMut(Traverser<T::Position, T::Context>) -> U + Send + 'q,
    U: Future<Output = Result<V, T::Error>> + Send + 'q,
    V: Send + 'q,
    T::Error: 'q,
{
    traversal_stream_inner::await_values_stream(query)
}
