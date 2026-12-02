//! 可失败的业务值输出；不包装或字符串化上游错误。
#[path = "try_values_inner.rs"]
mod traversal_try_values_inner;
use crate::{AsyncTraversal, Traversal, Traverser};
use std::future::Future;
/// # 用途
/// 可失败同步值映射；按顺序消费完整查询项，不克隆、不去重。
pub struct TryValues<T, F> {
    /// 活动上游及同步映射器；首错或耗尽后释放。
    active: Option<(T, F)>,
}
/// # 用途
/// query 为被消费查询；map 同步消费完整结果并返回业务值或同一链级错误。
/// 上游错误原样传播，不调用 map；回调错误原样报告一次后永久耗尽，无部分成功集合。
/// 创建不推进，输出可借外部稳定数据但不能悬借临时对象；回调副作用不回滚。
pub fn try_values<T, F, V>(query: T, map: F) -> TryValues<T, F>
where
    T: Traversal,
    F: FnMut(Traverser<T::Position, T::Context>) -> Result<V, T::Error>,
{
    traversal_try_values_inner::try_values(query, map)
}
impl<T, F, V> Iterator for TryValues<T, F>
where
    T: Traversal,
    F: FnMut(Traverser<T::Position, T::Context>) -> Result<V, T::Error>,
{
    type Item = Result<V, T::Error>;
    /// # 用途
    /// self 每次拉取一条上游并映射，首个上游或回调错误报告一次后永久耗尽。
    fn next(&mut self) -> Option<Self::Item> {
        // 设计已确认：拉取一条原项，成功才调用 map；map Ok 交付值，Err 清理后交付一次错误。
        // 上游 Err/None 同样先清理 active 再返回；保持重复与顺序。
        self.next_inner()
    }
}
/// # 用途
/// 可失败异步值映射；按顺序消费完整查询项，不克隆、不去重。
pub struct AsyncTryValues<T, F> {
    /// 活动上游及同步映射器；首错或耗尽后释放。
    active: Option<(T, F)>,
}
/// # 用途
/// query 为被消费查询；map 同步消费完整结果并返回业务值或同一链级错误。
/// 上游错误原样传播，不调用 map；回调错误原样报告一次后永久耗尽，无部分成功集合。
/// 创建不推进，输出可借外部稳定数据但不能悬借临时对象；回调副作用不回滚。
/// 取消 next 仅可能发生于上游等待，map 与交付同次 poll 完成；不要求 Clone/static。
pub fn async_try_values<T, F, V>(query: T, map: F) -> AsyncTryValues<T, F>
where
    T: AsyncTraversal,
    F: FnMut(Traverser<T::Position, T::Context>) -> Result<V, T::Error> + Send,
    V: Send,
{
    traversal_try_values_inner::async_try_values(query, map)
}
impl<T, F, V> AsyncTryValues<T, F>
where
    T: AsyncTraversal,
    F: FnMut(Traverser<T::Position, T::Context>) -> Result<V, T::Error> + Send,
    V: Send,
{
    /// # 用途
    /// self 推进一条业务值，读取及回调首错后清理并永久耗尽；取消保留上游进度。
    /// map 同步执行且每条成功输入最多一次，返回 Send Future，不提供图移动能力。
    pub fn next(
        &mut self,
    ) -> impl Future<Output = Result<Option<V>, T::Error>> + Send + use<'_, T, F, V> {
        // 设计已确认：成功读取后调用 map 并同次 poll 交付；回调失败清理 active 后报告。
        // 上游 Err/None 清理后原样返回，不重调 map；Pending 由上游保存。
        self.next_inner()
    }
    /// # 用途
    /// self 为被消费值流，B 默认初始化后逐条扩展；首错丢弃部分集合并返回原错误。
    /// 创建 Future 不推进，取消放弃整个流与部分集合；B 自行决定排序、去重和分配。
    pub fn collect_into_async<B>(self) -> impl Future<Output = Result<B, T::Error>> + Send
    where
        B: Default + Extend<V> + Send,
    {
        self.collect_into_async_inner()
    }
}
