//! 查询到任意业务值的输出边界；映射后不再提供图移动能力。
#[path = "values_inner.rs"]
mod traversal_values_inner;
use crate::{AsyncTraversal, Traversal, Traverser};
use std::future::Future;

/// # 用途
/// 消费节点查询；map 借当前对象并消费其上下文，返回一个业务值或执行错误。
/// 构造不推进；保留上游顺序和重复，首错后耗尽；缺失报告 MissingNode，值不得借用临时对象。
/// 输出不再支持图移动。返回标准可失败迭代器。
pub(crate) fn map_node<'g, G, T, F, V, E>(
    upstream: T,
    map: F,
) -> impl Iterator<Item = Result<V, crate::TraversalError<E>>> + use<'g, G, T, F, V, E>
where
    G: graph_core::NodeAccess + ?Sized + 'g,
    T: Traversal<Position = crate::NodePosition<G::NodeId>, Error = crate::TraversalError<E>>
        + crate::TraversalView<'g, Graph = G>,
    F: FnMut(&<G as graph_core::NodeAccess>::NodeRef<'g>, T::Context) -> Result<V, E>,
{
    // 设计已确认：复用属性读取，把成功值暂存为上下文，再交给现有值流取出；不新增推进状态。
    traversal_values_inner::map_node(upstream, map)
}

/// # 用途
/// 消费节点查询；map 借当前对象并消费其上下文，返回一个业务值或执行错误。
/// 构造不推进；保留上游顺序和重复，首错后耗尽；缺失报告 MissingNode，值不得借用临时对象。
/// 输出不再支持图移动。map_error 仅转换读取错误；取消 next 恢复同次读取，map 同步执行。
pub(crate) fn async_map_node<'g, G, T, F, V, E, M>(
    upstream: T,
    map: F,
    map_error: M,
) -> crate::AsyncValues<
    crate::AsyncNodeReadContext<
        'g,
        G,
        T,
        impl FnMut(
                &<G as graph_core::AsyncNodeAccess>::NodeRef<'g>,
                T::Context,
            ) -> Result<Option<V>, E>
            + Send,
        M,
    >,
    fn(crate::Traverser<crate::NodePosition<G::NodeId>, V>) -> V,
>
where
    G: graph_core::AsyncNodeAccess + ?Sized + 'g,
    T: AsyncTraversal<Position = crate::NodePosition<G::NodeId>, Error = crate::TraversalError<E>>
        + crate::TraversalView<'g, Graph = G>,
    F: FnMut(&<G as graph_core::AsyncNodeAccess>::NodeRef<'g>, T::Context) -> Result<V, E> + Send,
    M: FnMut(<G as graph_core::AsyncNodeAccess>::Error) -> E + Send,
    G::NodeId: Send,
    V: Send,
{
    // 设计已确认：复用属性读取，把成功值暂存为上下文，再交给现有值流取出；不新增推进状态。
    traversal_values_inner::async_map_node(upstream, map, map_error)
}

/// # 用途
/// 消费边查询；map 借当前对象并消费其上下文，返回一个业务值或执行错误。
/// 构造不推进；保留上游顺序和重复，首错后耗尽；缺失报告 MissingEdge，值不得借用临时对象。
/// 输出不再支持图移动。返回标准可失败迭代器。
pub(crate) fn map_edge<'g, G, T, F, V, E>(
    upstream: T,
    map: F,
) -> impl Iterator<Item = Result<V, crate::TraversalError<E>>> + use<'g, G, T, F, V, E>
where
    G: graph_core::EdgeAccess + ?Sized + 'g,
    T: Traversal<Position = crate::EdgePosition<G::EdgeId>, Error = crate::TraversalError<E>>
        + crate::TraversalView<'g, Graph = G>,
    F: FnMut(&<G as graph_core::EdgeAccess>::EdgeRef<'g>, T::Context) -> Result<V, E>,
{
    // 设计已确认：复用属性读取，把成功值暂存为上下文，再交给现有值流取出；不新增推进状态。
    traversal_values_inner::map_edge(upstream, map)
}

/// # 用途
/// 消费边查询；map 借当前对象并消费其上下文，返回一个业务值或执行错误。
/// 构造不推进；保留上游顺序和重复，首错后耗尽；缺失报告 MissingEdge，值不得借用临时对象。
/// 输出不再支持图移动。map_error 仅转换读取错误；取消 next 恢复同次读取，map 同步执行。
pub(crate) fn async_map_edge<'g, G, T, F, V, E, M>(
    upstream: T,
    map: F,
    map_error: M,
) -> crate::AsyncValues<
    crate::AsyncEdgeReadContext<
        'g,
        G,
        T,
        impl FnMut(
                &<G as graph_core::AsyncEdgeAccess>::EdgeRef<'g>,
                T::Context,
            ) -> Result<Option<V>, E>
            + Send,
        M,
    >,
    fn(crate::Traverser<crate::EdgePosition<G::EdgeId>, V>) -> V,
>
where
    G: graph_core::AsyncEdgeAccess + ?Sized + 'g,
    T: AsyncTraversal<Position = crate::EdgePosition<G::EdgeId>, Error = crate::TraversalError<E>>
        + crate::TraversalView<'g, Graph = G>,
    F: FnMut(&<G as graph_core::AsyncEdgeAccess>::EdgeRef<'g>, T::Context) -> Result<V, E> + Send,
    M: FnMut(<G as graph_core::AsyncEdgeAccess>::Error) -> E + Send,
    G::EdgeId: Send,
    V: Send,
{
    // 设计已确认：复用属性读取，把成功值暂存为上下文，再交给现有值流取出；不新增推进状态。
    traversal_values_inner::async_map_edge(upstream, map, map_error)
}
/// # 用途
/// 将同步查询逐项映射为业务值的标准迭代器；首错报告一次后永久耗尽。
pub struct Values<T, F> {
    /// 活动查询与同步映射器；终止时一起释放。
    active: Option<(T, F)>,
}
/// # 用途
/// 将异步查询逐项映射为业务值；回调同步执行，不创建额外异步业务操作。
pub struct AsyncValues<T, F> {
    /// 活动查询与映射器；Pending 进度由查询自身保存，终止时释放。
    active: Option<(T, F)>,
}
/// # 用途
/// query 为被拥有查询；map 消费完整结果并产生 V，可显式从结果提取上下文或身份。
/// 创建不推进；不克隆、不去重；成功按上游顺序交付，错误原样报告一次后耗尽。
/// 输出脱离图位置协议，不再提供图移动；V 可借外部稳定数据，不可悬借临时 Guard。
pub fn values<T, F, V>(query: T, map: F) -> Values<T, F>
where
    T: Traversal,
    F: FnMut(Traverser<T::Position, T::Context>) -> V,
{
    traversal_values_inner::values(query, map)
}
impl<T, F, V> Iterator for Values<T, F>
where
    T: Traversal,
    F: FnMut(Traverser<T::Position, T::Context>) -> V,
{
    type Item = Result<V, T::Error>;
    /// # 用途
    /// self 每次只拉一条上游；成功调用 map 一次，错误报告一次并清理，耗尽持续 None。
    /// 可用标准 collect::<Result<B,_>>() 收集业务值；panic 原样传播，不保证恢复。
    fn next(&mut self) -> Option<Self::Item> {
        // 设计已确认：无 active 返回 None；取上游，Some 消费完整项调用 map 并交付 Ok。
        // Err/None 先释放 active，再报告一次错误或耗尽；不为探测耗尽多读。
        self.next_inner()
    }
}
/// # 用途
/// query 为被拥有异步查询；map 为同步业务值映射，输入消费、顺序和错误规则同 values。
/// 创建不推进；取消 Pending 的 next 后恢复同一上游；成功映射及交付在同一次 poll 完成。
/// V 需 Send，不要求 Clone/static；map 不 await，真正 await 映射另属独立入口。
pub fn async_values<T, F, V>(query: T, map: F) -> AsyncValues<T, F>
where
    T: AsyncTraversal,
    F: FnMut(Traverser<T::Position, T::Context>) -> V + Send,
    V: Send,
{
    traversal_values_inner::async_values(query, map)
}
impl<T, F, V> AsyncValues<T, F>
where
    T: AsyncTraversal,
    F: FnMut(Traverser<T::Position, T::Context>) -> V + Send,
    V: Send,
{
    /// # 用途
    /// self 返回下一业务值；首错后永久耗尽，取消等待保留上游进度，不重复调用就绪映射。
    /// 返回 Send Future；图位置被 map 消费，本对象不实现 AsyncTraversal。
    pub fn next(
        &mut self,
    ) -> impl Future<Output = Result<Option<V>, T::Error>> + Send + use<'_, T, F, V> {
        // 设计已确认：映射流程同 Values::next；仅等待上游可 Pending。
        // 上游 Some 后同步 map 并同次 poll 返回；Err/None 先释放 active 再报告。
        self.next_inner()
    }
    /// # 用途
    /// self 为被消费值流；B 是 Send 集合，默认初始化后按值交付顺序逐条 Extend。
    /// 首错释放集合并返回原错误，空流返回默认集合；集合自行决定排序及去重。
    /// 创建 Future 不推进；取消放弃整个值流及部分集合，不支持本次终结恢复。
    pub fn collect_into_async<B>(self) -> impl Future<Output = Result<B, T::Error>> + Send
    where
        B: Default + Extend<V> + Send,
    {
        // 设计已确认：默认集合循环等待 next，Some 单项扩展，None 返回集合，Err 清理后返回。
        self.collect_into_async_inner()
    }
}
