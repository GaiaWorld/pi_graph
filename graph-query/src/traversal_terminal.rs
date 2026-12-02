//! 消费式终结操作；异步取消放弃查询及部分累积值。
#[path = "traversal_terminal_inner.rs"]
mod traversal_terminal_inner;
use crate::{AsyncTraversal, Traversal, Traverser};
use std::future::Future;

/// # 用途
/// query 为固定视图上的有限查询，initial 为初值；fold 每次消费累积值及当前完整项，返回下一累积值的 Future。
/// fold 可借固定读取视图并自行异步读取，读取和业务错误用链级错误表示；回调 Future 不借构造器自身。
/// 串行等待，不预取；空流返回初值，首错丢弃累积值和查询。创建不推进；取消终结放弃整条查询，不回滚副作用。
pub(crate) fn await_fold<'g, G, T, A, F, U>(
    query: T,
    initial: A,
    fold: F,
) -> impl Future<Output = Result<A, T::Error>> + Send + use<'g, G, T, A, F, U>
where
    G: graph_core::GraphBase + Sync + ?Sized + 'g,
    T: AsyncTraversal + crate::TraversalView<'g, Graph = G>,
    A: Send,
    F: FnMut(&'g G, A, Traverser<T::Position, T::Context>) -> U + Send,
    U: Future<Output = Result<A, T::Error>> + Send,
{
    // 设计已确认：读取固定视图；逐项推进，每次把当前累积值及项交给 fold 后等待。
    // 成功更新累积值；耗尽交付，任一错误释放查询和累积值后返回。
    traversal_terminal_inner::await_fold(query, initial, fold)
}

/// # 用途
/// query 为被消费的查询；B 指定集合，使用 Default 初始化并按交付顺序逐条 Extend。
/// 不隐式克隆或额外缓存 Vec；集合是否保序、去重由 B 自身语义决定。
/// 首错返回原错误并释放集合与查询，不返回部分结果；空查询返回 B::default()。
/// 构造集合及扩展的 panic 原样传播，不保证回调副作用回滚。
pub fn collect_into<T, B>(query: T) -> Result<B, T::Error>
where
    T: Traversal,
    B: Default + Extend<Traverser<T::Position, T::Context>>,
{
    // 设计已确认：以 B::default 初始化；逐次推进，Some 用单元素迭代扩展，不缓存全部结果。
    // None 释放查询并返回集合；Err 释放部分集合和查询后返回原错误。
    traversal_terminal_inner::collect_into(query)
}
/// # 用途
/// query 为被拥有的异步查询；B 为 Send 集合，初始化、扩展及错误规则同 collect_into。
/// 创建 Future 不推进；取消终结 Future 放弃查询及部分集合，不支持本次收集恢复。
/// 不要求结果 Clone；不对集合自身的排序、去重或分配策略作额外承诺。
pub fn collect_into_async<T, B>(query: T) -> impl Future<Output = Result<B, T::Error>> + Send
where
    T: AsyncTraversal,
    B: Default + Extend<Traverser<T::Position, T::Context>> + Send,
{
    // 设计已确认：收集流程同 collect_into，仅推进上游时 await；集合由终结 Future 拥有。
    traversal_terminal_inner::collect_into_async(query)
}

/// # 用途
/// 区分查询失败与结果条数无法由 usize 表示；不改变查询链的错误类型。
#[derive(Debug, PartialEq, Eq)]
pub enum CountError<E> {
    /// 计数期间的查询错误，不返回部分计数。
    Query(
        /// 原查询的完整错误，包含原有一致性或执行错误分类。
        E,
    ),
    /// 已读取超过 usize::MAX 条成功结果，不返回截断、饱和或回绕计数。
    Overflow,
}

/// # 用途
/// query 为被消费的查询；逐条计数成功结果，重复也计数，空查询返回 0。
/// 不保存结果集合，每条结果计数后释放；不对上游状态空间作常量内存承诺。
/// 首次查询错误返回 Query；第 usize::MAX + 1 条成功结果返回 Overflow。
/// 计数到 usize::MAX 后仍须推进以区分耗尽、查询错误和溢出；不提前饱和终止。
/// 任一错误释放查询和部分计数；不回滚回调副作用，panic 原样传播。
pub fn count<T: Traversal>(query: T) -> Result<usize, CountError<T::Error>> {
    // 设计已确认：计数初始化为 0；循环推进 query。
    // Some 用 checked_add 增加，溢出则清理查询并返回 Overflow。
    // Err 清理后返回 Query；None 清理后返回精确计数。
    traversal_terminal_inner::count(query)
}

/// # 用途
/// query 为被消费的异步查询；成功、重复计数、溢出和错误规则同 count。
/// 创建 Future 不推进；取消等待丢弃查询及部分计数，不支持本终结操作续跑。
/// 需要恢复计数时自行持有查询及计数器，使用取消安全的 AsyncTraversal::next。
/// 返回 Send Future，不额外要求结果或上下文 Clone，不修改图。
pub fn count_async<T: AsyncTraversal>(
    query: T,
) -> impl Future<Output = Result<usize, CountError<T::Error>>> + Send {
    // 设计已确认：计数流程复用 count 的语义；异步推进由被拥有的 query 完成。
    traversal_terminal_inner::count_async(query)
}

/// # 用途
/// query 为将被消费的查询；按交付顺序收集完整结果到 Vec，不预分配全图规模，不隐式去重。
/// 首次查询错误立即返回 Err，释放查询和部分结果，不提供部分成功集合或累积值。
/// 不主动修改图；闭包副作用及 panic 不保证回滚。
pub fn collect<T>(query: T) -> Result<Vec<Traverser<T::Position, T::Context>>, T::Error>
where
    T: Traversal,
{
    // 设计已确认：循环推进；Some 按操作收集或归约，None 释放查询并返回成功，Err 清理部分值后返回错误。
    // 异步终结拥有全部执行状态，取消 Future 即放弃整次操作；不承诺保留部分结果。
    traversal_terminal_inner::collect(query)
}

/// # 用途
/// query 为将被消费的查询；只推进一次取得首条结果，空查询返回 None，拿到结果后立即释放查询。
/// 首次查询错误立即返回 Err，释放查询和部分结果，不提供部分成功集合或累积值。
/// 不主动修改图；闭包副作用及 panic 不保证回滚。
pub fn first<T>(query: T) -> Result<Option<Traverser<T::Position, T::Context>>, T::Error>
where
    T: Traversal,
{
    // 设计已确认：仅一次推进，保存其结果后释放 query，再返回。
    // 异步终结拥有全部执行状态，取消 Future 即放弃整次操作；不承诺保留部分结果。
    traversal_terminal_inner::first(query)
}

/// # 用途
/// query 为将被消费的查询；按交付顺序消费每条结果并更新累积值，空查询返回 initial。
/// initial 为初始累积值，fold 为同步归约闭包，不接受异步 Future。
/// 首次查询错误立即返回 Err，释放查询和部分结果，不提供部分成功集合或累积值。
/// 不主动修改图；闭包副作用及 panic 不保证回滚。
pub fn fold<T, A, F>(query: T, initial: A, fold: F) -> Result<A, T::Error>
where
    T: Traversal,
    F: FnMut(A, Traverser<T::Position, T::Context>) -> A,
{
    // 设计已确认：循环推进；Some 按操作收集或归约，None 释放查询并返回成功，Err 清理部分值后返回错误。
    // 异步终结拥有全部执行状态，取消 Future 即放弃整次操作；不承诺保留部分结果。
    traversal_terminal_inner::fold(query, initial, fold)
}

/// # 用途
/// query 为将被消费的查询；用首条结果作初值逐项归约，空查询返回 None；归约保持位置及上下文类型。
/// reduce 为同步归约闭包，消费两个拥有型结果，不要求 Clone。
/// 首次查询错误立即返回 Err，释放查询和部分结果，不提供部分成功集合或累积值。
/// 不主动修改图；闭包副作用及 panic 不保证回滚。
pub fn reduce<T, F>(
    query: T,
    reduce: F,
) -> Result<Option<Traverser<T::Position, T::Context>>, T::Error>
where
    T: Traversal,
    F: FnMut(
        Traverser<T::Position, T::Context>,
        Traverser<T::Position, T::Context>,
    ) -> Traverser<T::Position, T::Context>,
{
    // 设计已确认：循环推进；Some 按操作收集或归约，None 释放查询并返回成功，Err 清理部分值后返回错误。
    // 异步终结拥有全部执行状态，取消 Future 即放弃整次操作；不承诺保留部分结果。
    traversal_terminal_inner::reduce(query, reduce)
}

/// # 用途
/// query 为将被消费的查询；按交付顺序收集完整结果到 Vec，不预分配全图规模，不隐式去重。
/// 首次查询错误立即返回 Err，释放查询和部分结果，不提供部分成功集合或累积值。
/// 不主动修改图；闭包副作用及 panic 不保证回滚。
/// 创建 Future 不推进；首次 poll 后才执行。取消会丢弃查询及部分累积值，不支持终结操作续跑。
/// 需要可恢复累积时应自行持有查询和累积值并调用 AsyncTraversal::next。
pub fn collect_async<T>(
    query: T,
) -> impl Future<Output = Result<Vec<Traverser<T::Position, T::Context>>, T::Error>> + Send
where
    T: AsyncTraversal,
{
    // 设计已确认：循环推进；Some 按操作收集或归约，None 释放查询并返回成功，Err 清理部分值后返回错误。
    // 异步终结拥有全部执行状态，取消 Future 即放弃整次操作；不承诺保留部分结果。
    traversal_terminal_inner::collect_async(query)
}

/// # 用途
/// query 为将被消费的查询；只推进一次取得首条结果，空查询返回 None，拿到结果后立即释放查询。
/// 首次查询错误立即返回 Err，释放查询和部分结果，不提供部分成功集合或累积值。
/// 不主动修改图；闭包副作用及 panic 不保证回滚。
/// 创建 Future 不推进；首次 poll 后才执行。取消会丢弃查询及部分累积值，不支持终结操作续跑。
/// 需要可恢复累积时应自行持有查询和累积值并调用 AsyncTraversal::next。
pub fn first_async<T>(
    query: T,
) -> impl Future<Output = Result<Option<Traverser<T::Position, T::Context>>, T::Error>> + Send
where
    T: AsyncTraversal,
{
    // 设计已确认：仅一次推进，保存其结果后释放 query，再返回。
    // 异步终结拥有全部执行状态，取消 Future 即放弃整次操作；不承诺保留部分结果。
    traversal_terminal_inner::first_async(query)
}

/// # 用途
/// query 为将被消费的查询；按交付顺序消费每条结果并更新累积值，空查询返回 initial。
/// initial 为初始累积值，fold 为同步归约闭包，不接受异步 Future。
/// 首次查询错误立即返回 Err，释放查询和部分结果，不提供部分成功集合或累积值。
/// 不主动修改图；闭包副作用及 panic 不保证回滚。
/// 创建 Future 不推进；首次 poll 后才执行。取消会丢弃查询及部分累积值，不支持终结操作续跑。
/// 需要可恢复累积时应自行持有查询和累积值并调用 AsyncTraversal::next。
pub fn fold_async<T, A, F>(
    query: T,
    initial: A,
    fold: F,
) -> impl Future<Output = Result<A, T::Error>> + Send
where
    T: AsyncTraversal,
    F: FnMut(A, Traverser<T::Position, T::Context>) -> A + Send,
    A: Send,
{
    // 设计已确认：循环推进；Some 按操作收集或归约，None 释放查询并返回成功，Err 清理部分值后返回错误。
    // 异步终结拥有全部执行状态，取消 Future 即放弃整次操作；不承诺保留部分结果。
    traversal_terminal_inner::fold_async(query, initial, fold)
}

/// # 用途
/// query 为将被消费的查询；用首条结果作初值逐项归约，空查询返回 None；归约保持位置及上下文类型。
/// reduce 为同步归约闭包，消费两个拥有型结果，不要求 Clone。
/// 首次查询错误立即返回 Err，释放查询和部分结果，不提供部分成功集合或累积值。
/// 不主动修改图；闭包副作用及 panic 不保证回滚。
/// 创建 Future 不推进；首次 poll 后才执行。取消会丢弃查询及部分累积值，不支持终结操作续跑。
/// 需要可恢复累积时应自行持有查询和累积值并调用 AsyncTraversal::next。
pub fn reduce_async<T, F>(
    query: T,
    reduce: F,
) -> impl Future<Output = Result<Option<Traverser<T::Position, T::Context>>, T::Error>> + Send
where
    T: AsyncTraversal,
    F: FnMut(
            Traverser<T::Position, T::Context>,
            Traverser<T::Position, T::Context>,
        ) -> Traverser<T::Position, T::Context>
        + Send,
{
    // 设计已确认：循环推进；Some 按操作收集或归约，None 释放查询并返回成功，Err 清理部分值后返回错误。
    // 异步终结拥有全部执行状态，取消 Future 即放弃整次操作；不承诺保留部分结果。
    traversal_terminal_inner::reduce_async(query, reduce)
}
