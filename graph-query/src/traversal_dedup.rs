//! 显式按键去重，保留各键首次出现的完整结果。
#[path = "traversal_dedup_inner.rs"]
mod traversal_dedup_inner;
use crate::{AsyncTraversal, Traversal, TraversalView, Traverser};
use graph_core::GraphBase;
use std::collections::HashSet;
use std::future::Future;
use std::hash::Hash;

/// # 用途
/// 按调用者选定的键显式去重，不隐式比较整个上下文；保留首结果及其上下文。
/// visited 随不同键数量增长，不能视为常量空间操作。
pub struct DedupBy<'g, G: GraphBase + ?Sized, T, F, K> {
    /// 上游绑定的固定读取视图。
    view: &'g G,
    /// 上游、取键闭包及已见键；终止时一起释放，None 表示已耗尽。
    active: Option<(T, F, HashSet<K>)>,
}
impl<'g, G: GraphBase + ?Sized + 'g, T, F, K> TraversalView<'g> for DedupBy<'g, G, T, F, K> {
    type Graph = G;
    /// # 用途
    /// 返回固定 view，不推进查询或计算键。
    fn view(&self) -> &'g G {
        self.view
    }
}
/// # 用途
/// upstream 为待去重查询，key 从位置及上下文计算拥有型键；键的 Eq/Hash 在保存期间须稳定。
/// 创建不读取，按首次出现顺序交付；重复键跳过，不剪枝、不修改已交付上下文。
/// 正常耗尽及首个错误释放上游、回调和键集合；不自动淘汰键或跨查询复用集合。
/// 不要求位置或上下文 Clone，键类型也不要求 Clone。
pub fn dedup_by<'g, G, T, F, K>(upstream: T, key: F) -> DedupBy<'g, G, T, F, K>
where
    G: GraphBase + ?Sized + 'g,
    T: Traversal + TraversalView<'g, Graph = G>,
    F: FnMut(&T::Position, &T::Context) -> K,
    K: Eq + Hash,
{
    traversal_dedup_inner::dedup_by(upstream, key)
}
impl<'g, G, T, F, K> Traversal for DedupBy<'g, G, T, F, K>
where
    G: GraphBase + ?Sized + 'g,
    T: Traversal + TraversalView<'g, Graph = G>,
    F: FnMut(&T::Position, &T::Context) -> K,
    K: Eq + Hash,
{
    type Position = T::Position;
    type Context = T::Context;
    type Error = T::Error;
    /// # 用途
    /// self 推进至下一个首次出现键的结果；错误只报告一次，随后持续耗尽。
    /// 大量重复可能消费多条上游结果；终止清理键集合及上游，保持原始顺序。
    fn next(&mut self) -> Result<Option<Traverser<T::Position, T::Context>>, T::Error> {
        // 设计已确认：无 active 则耗尽；循环读取，首次键插入并交付原结果，重复键跳过。
        // 上游 None 或 Err 先清理 active，再返回耗尽或错误；异步取消沿用上游恢复状态。
        self.next_inner()
    }
}
/// # 用途
/// upstream 为待去重查询，key 从位置及上下文计算拥有型键；键的 Eq/Hash 在保存期间须稳定。
/// 创建不读取，按首次出现顺序交付；重复键跳过，不剪枝、不修改已交付上下文。
/// 正常耗尽及首个错误释放上游、回调和键集合；不自动淘汰键或跨查询复用集合。
/// key 为同步闭包；Pending 仅来自上游，计算键及决定交付之间不引入 await。
pub fn async_dedup_by<'g, G, T, F, K>(upstream: T, key: F) -> DedupBy<'g, G, T, F, K>
where
    G: GraphBase + Sync + ?Sized + 'g,
    T: AsyncTraversal + TraversalView<'g, Graph = G>,
    F: FnMut(&T::Position, &T::Context) -> K + Send,
    K: Eq + Hash + Send,
{
    traversal_dedup_inner::async_dedup_by(upstream, key)
}
impl<'g, G, T, F, K> AsyncTraversal for DedupBy<'g, G, T, F, K>
where
    G: GraphBase + Sync + ?Sized + 'g,
    T: AsyncTraversal + TraversalView<'g, Graph = G>,
    F: FnMut(&T::Position, &T::Context) -> K + Send,
    K: Eq + Hash + Send,
{
    type Position = T::Position;
    type Context = T::Context;
    type Error = T::Error;
    /// # 用途
    /// self 推进至下一个首次出现键的结果；错误只报告一次，随后持续耗尽。
    /// 大量重复可能消费多条上游结果；终止清理键集合及上游，保持原始顺序。
    fn next(
        &mut self,
    ) -> impl Future<Output = Result<Option<Traverser<T::Position, T::Context>>, T::Error>> + Send
    {
        // 设计已确认：无 active 则耗尽；循环读取，首次键插入并交付原结果，重复键跳过。
        // 上游 None 或 Err 先清理 active，再返回耗尽或错误；异步取消沿用上游恢复状态。
        self.async_next_inner()
    }
}
