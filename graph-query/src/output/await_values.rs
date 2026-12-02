//! 持有业务 Future 的可取消恢复值映射，不借用执行对象自身。
#[path = "await_values_inner.rs"]
mod traversal_await_values_inner;
use crate::{AsyncTraversal, Traverser};
use std::{future::Future, pin::Pin};
/// 一条输入的业务映射进度；上游读取取消由 AsyncTraversal 契约保证。
enum ValueStep<U: Future> {
    /// 没有未完成业务，可取下一输入。
    Ready,
    /// 完整输入已移入业务 Future，取消外层等待不重调构造器。
    Applying(
        /// 固定地址的业务操作，允许非 Unpin Future。
        Pin<Box<U>>,
    ),
    /// 首错或上游耗尽后永久结束。
    Finished,
}
/// # 用途
/// 串行 await 业务值映射，原输入由业务 Future 拥有；不再提供图移动能力。
pub struct AwaitValues<T, F, U: Future> {
    /// 上游及业务操作构造器；首次终止时释放。
    active: Option<(T, F)>,
    /// 当前业务操作的唯一所有者，不要求 Future Clone/Unpin/static。
    step: ValueStep<U>,
}
/// # 用途
/// query 为被消费异步查询；map 消费完整项并返回拥有输入的 Send Future。
/// Future 不得借 map 构造器自身，可借外部会话；输出为 Result<V,T::Error>，错误同型传播。
/// 创建不推进；按序串行，每条输入只构造一次业务操作，不克隆、不去重、不预取下一输入。
/// 首错报告一次后永久耗尽；取消 next 保留业务操作，不重复调用 map；Drop 释放本地资源。
/// 回调副作用不回滚，远端请求可能已生效，不自动重试；V 可借外部数据但不可悬借临时 Guard。
pub fn await_values<T, F, U, V>(query: T, map: F) -> AwaitValues<T, F, U>
where
    T: AsyncTraversal,
    F: FnMut(Traverser<T::Position, T::Context>) -> U + Send,
    U: Future<Output = Result<V, T::Error>> + Send,
    V: Send,
{
    traversal_await_values_inner::await_values(query, map)
}
impl<T, F, U, V> AwaitValues<T, F, U>
where
    T: AsyncTraversal,
    F: FnMut(Traverser<T::Position, T::Context>) -> U + Send,
    U: Future<Output = Result<V, T::Error>> + Send,
    V: Send,
{
    /// # 用途
    /// self 交付下一业务值；首次上游或业务错误清理后返回原错误，随后持续耗尽。
    /// Pending 可来自上游或保存的业务 Future；取消后不丢输入或重调 map，返回 Send Future。
    pub fn next(
        &mut self,
    ) -> impl Future<Output = Result<Option<V>, T::Error>> + Send + use<'_, T, F, U, V> {
        // 设计已确认：Ready 等待上游；Some 消费完整项调用 map，并先保存 Applying 再 poll。
        // Applying 持续轮询同一 Future；Ok 将状态置 Ready 并同次 poll 交付，期间不读取下一输入。
        // 上游或业务首错、上游 None 先清理 active 和 step，随后报告一次错误或耗尽。
        self.next_inner()
    }
    /// # 用途
    /// self 为被拥有值流，B 默认初始化后逐条扩展；首错释放部分集合并返回原错误。
    /// 空流返回默认集合；集合自行决定顺序和去重，不经完整 Vec 中转。
    /// 创建 Future 不推进；取消整个终结 Future 放弃查询、当前业务操作及部分集合。
    pub fn collect_into_async<B>(self) -> impl Future<Output = Result<B, T::Error>> + Send
    where
        B: Default + Extend<V> + Send,
    {
        self.collect_into_async_inner()
    }
}
