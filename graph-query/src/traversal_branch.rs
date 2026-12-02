//! 关联子查询：存在性保留原结果，展开交付子结果。
#[path = "traversal_branch_inner.rs"]
mod traversal_branch_inner;
use crate::{AsyncTraversal, Traversal, TraversalView, Traverser};
use graph_core::GraphBase;
use std::future::Future;

/// # 用途
/// 逐项交付子结果的上下文，输出位置始终为当前父节点。
pub struct Detour<'g, G: GraphBase + ?Sized, T, F, S> {
    /// 与父查询绑定的同一读取视图。
    view: &'g G,
    /// 父查询和子查询构造器；整体终止时一起释放。
    active: Option<(T, F)>,
    /// 当前父位置和活动子查询；异步挂起时保留两者。
    child: Option<(crate::NodePosition<G::NodeId>, S)>,
}
impl<'g, G: GraphBase + ?Sized + 'g, T, F, S> TraversalView<'g> for Detour<'g, G, T, F, S> {
    type Graph = G;
    /// # 用途
    /// 返回原读取视图，不推进父或子查询。
    fn view(&self) -> &'g G {
        self.view
    }
}

/// # 用途
/// upstream 为父节点流；build 每条父记录调用一次，消费原项并构造同一视图的子查询。
/// 每个子结果保留父位置、转移子上下文；空子流不输出，不克隆上下文。
/// 创建不推进；父或子首错原样报告并释放状态，之后永久耗尽。
pub fn detour<'g, G, T, F, S>(upstream: T, build: F) -> Detour<'g, G, T, F, S>
where
    G: GraphBase + ?Sized + 'g,
    T: Traversal<Position = crate::NodePosition<G::NodeId>> + TraversalView<'g, Graph = G>,
    S: Traversal<Error = T::Error> + TraversalView<'g, Graph = G>,
    F: FnMut(&'g G, Traverser<crate::NodePosition<G::NodeId>, T::Context>) -> S,
{
    traversal_branch_inner::detour(upstream, build)
}
impl<'g, G, T, F, S> Traversal for Detour<'g, G, T, F, S>
where
    G: GraphBase + ?Sized + 'g,
    T: Traversal<Position = crate::NodePosition<G::NodeId>> + TraversalView<'g, Graph = G>,
    S: Traversal<Error = T::Error> + TraversalView<'g, Graph = G>,
    F: FnMut(&'g G, Traverser<crate::NodePosition<G::NodeId>, T::Context>) -> S,
{
    type Position = crate::NodePosition<G::NodeId>;
    type Context = S::Context;
    type Error = T::Error;
    /// # 用途
    /// self 先推进当前子查询；耗尽后才取下一父输入。首错终止，不预取下一个子结果。
    fn next(
        &mut self,
    ) -> Result<Option<Traverser<crate::NodePosition<G::NodeId>, S::Context>>, T::Error> {
        // 设计已确认：子 Some 用父位置和子上下文交付；子 None 释放并继续取父项。
        // 父 Some 保存其位置，原项交 build 并保存子查询；父 None 或任一 Err 释放全部状态。

        self.detour_next_inner()
    }
}

/// # 用途
/// upstream 为父节点流；build 每条父记录调用一次，消费原项并构造同一视图的子查询。
/// 每个子结果保留父位置、转移子上下文；空子流不输出，不克隆上下文。
/// 创建不推进；父或子首错原样报告并释放状态，之后永久耗尽。取消保留活动子查询和父位置。
pub fn async_detour<'g, G, T, F, S>(upstream: T, build: F) -> Detour<'g, G, T, F, S>
where
    G: GraphBase + Sync + ?Sized + 'g,
    T: AsyncTraversal<Position = crate::NodePosition<G::NodeId>> + TraversalView<'g, Graph = G>,
    S: AsyncTraversal<Error = T::Error> + TraversalView<'g, Graph = G>,
    F: FnMut(&'g G, Traverser<crate::NodePosition<G::NodeId>, T::Context>) -> S + Send,
    G::NodeId: Send,
{
    traversal_branch_inner::async_detour(upstream, build)
}
impl<'g, G, T, F, S> AsyncTraversal for Detour<'g, G, T, F, S>
where
    G: GraphBase + Sync + ?Sized + 'g,
    T: AsyncTraversal<Position = crate::NodePosition<G::NodeId>> + TraversalView<'g, Graph = G>,
    S: AsyncTraversal<Error = T::Error> + TraversalView<'g, Graph = G>,
    F: FnMut(&'g G, Traverser<crate::NodePosition<G::NodeId>, T::Context>) -> S + Send,
    G::NodeId: Send,
{
    type Position = crate::NodePosition<G::NodeId>;
    type Context = S::Context;
    type Error = T::Error;
    /// # 用途
    /// self 先推进当前子查询；耗尽后才取下一父输入。首错终止，不预取下一个子结果。
    fn next(
        &mut self,
    ) -> impl Future<
        Output = Result<Option<Traverser<crate::NodePosition<G::NodeId>, S::Context>>, T::Error>,
    > + Send {
        // 设计已确认：子 Some 用父位置和子上下文交付；子 None 释放并继续取父项。
        // 父 Some 保存其位置，原项交 build 并保存子查询；父 None 或任一 Err 释放全部状态。
        // Pending 由父或已保存的子查询维持；恢复不重建子查询。
        self.async_detour_next_inner()
    }
}

/// # 用途
/// 首匹配短路的存在性查询；主输入与子查询状态分别拥有，不写回临时上下文。
pub struct Exists<'g, G: GraphBase + ?Sized, T, F, S, P, C> {
    /// 从主输入继承的同一视图。
    view: &'g G,
    /// 主输入和构造回调；整体终止时释放。
    active: Option<(T, F)>,
    /// 当前尚未判定的原结果和活动子查询；取消 Pending 不丢弃。
    checking: Option<(Traverser<P, C>, S)>,
    /// true 保留存在匹配的原结果，false 保留无匹配的原结果。
    keep_matches: bool,
}

/// # 用途
/// 逐输入展开子查询；当前子查询耗尽后才读取下一输入。
pub struct FlatMap<'g, G: GraphBase + ?Sized, T, F, S> {
    /// 主查询绑定的唯一读取视图。
    view: &'g G,
    /// 尚未终止的上游与构造闭包，终止时释放。
    active: Option<(T, F)>,
    /// 当前输入所创建的子查询，持有跨取消所需全部进度。
    child: Option<S>,
}
/// # 用途
/// upstream 为主查询；build 接收已绑定 view 与原结果副本，同步构造同一视图上的子查询。
/// build 返回的查询必须绑定传入的同一 view 实例，不能替换为同类型的其他视图。
/// 首匹配立即释放子查询并保留原结果一次；正常耗尽无匹配则丢弃原结果。子上下文修改不赋回原结果。
/// 创建不推进；子查询错误直接传播并终止主查询，不当作无匹配。
/// 执行顺序按输入，当前子查询完成后再读下一条。
pub fn where_exists<'g, G, T, F, S>(
    upstream: T,
    build: F,
) -> Exists<'g, G, T, F, S, T::Position, T::Context>
where
    G: GraphBase + ?Sized + 'g,
    T: Traversal + TraversalView<'g, Graph = G>,
    S: Traversal<Error = T::Error> + TraversalView<'g, Graph = G>,
    F: FnMut(&'g G, Traverser<T::Position, T::Context>) -> S,
    T::Position: Clone,
    T::Context: Clone,
{
    traversal_branch_inner::where_exists(upstream, build)
}
/// # 用途
/// upstream 为主查询；build 接收已绑定 view 与原结果副本，同步构造同一视图上的子查询。
/// build 返回的查询必须绑定传入的同一 view 实例，不能替换为同类型的其他视图。
/// 首匹配立即释放子查询并丢弃原结果；只有正常耗尽无匹配才保留原结果一次。子上下文修改不赋回原结果。
/// 创建不推进；子查询错误直接传播并终止主查询，不当作无匹配。
/// 执行顺序按输入，当前子查询完成后再读下一条。
pub fn where_not_exists<'g, G, T, F, S>(
    upstream: T,
    build: F,
) -> Exists<'g, G, T, F, S, T::Position, T::Context>
where
    G: GraphBase + ?Sized + 'g,
    T: Traversal + TraversalView<'g, Graph = G>,
    S: Traversal<Error = T::Error> + TraversalView<'g, Graph = G>,
    F: FnMut(&'g G, Traverser<T::Position, T::Context>) -> S,
    T::Position: Clone,
    T::Context: Clone,
{
    traversal_branch_inner::where_not_exists(upstream, build)
}
/// # 用途
/// upstream 为主查询；build 接收已绑定 view 与原结果所有权，同步构造同一视图上的子查询。
/// build 返回的查询必须绑定传入的同一 view 实例，不能替换为同类型的其他视图。
/// 逐项交付子结果及其上下文，不额外克隆；无子结果则无输出。
/// 创建不推进；子查询错误直接传播并终止主查询，不当作无匹配。
/// 执行顺序按输入，当前子查询完成后再读下一条。
pub fn flat_map<'g, G, T, F, S>(upstream: T, build: F) -> FlatMap<'g, G, T, F, S>
where
    G: GraphBase + ?Sized + 'g,
    T: Traversal + TraversalView<'g, Graph = G>,
    S: Traversal<Error = T::Error> + TraversalView<'g, Graph = G>,
    F: FnMut(&'g G, Traverser<T::Position, T::Context>) -> S,
{
    traversal_branch_inner::flat_map(upstream, build)
}
impl<'g, G, T, F, S> Traversal for Exists<'g, G, T, F, S, T::Position, T::Context>
where
    G: GraphBase + ?Sized + 'g,
    T: Traversal + TraversalView<'g, Graph = G>,
    S: Traversal<Error = T::Error> + TraversalView<'g, Graph = G>,
    F: FnMut(&'g G, Traverser<T::Position, T::Context>) -> S,
    T::Position: Clone,
    T::Context: Clone,
{
    type Position = T::Position;
    type Context = T::Context;
    type Error = T::Error;
    /// # 用途
    /// self 先推进活动子查询，再按需要读取主输入；错误报告一次后耗尽。
    /// 耗尽、错误及首匹配短路均及时释放相应子查询；共享上下文不保证副作用隔离。
    fn next(&mut self) -> Result<Option<Traverser<T::Position, T::Context>>, T::Error> {
        // 设计已确认：原输入与副本子查询保存于 checking；子查询 Some 首匹配短路，keep_matches=true 保留原结果，否则丢弃。
        // 子查询 None 仅结束当前判定：keep_matches=false 保留原结果，否则丢弃；清理 checking 后继续下一主输入。
        // 仅主输入 None 结束整条流；任一主/子查询 Err 清理 checking 与 active 后报告一次并耗尽。
        self.next_inner()
    }
}
impl<'g, G, T, F, S> Traversal for FlatMap<'g, G, T, F, S>
where
    G: GraphBase + ?Sized + 'g,
    T: Traversal + TraversalView<'g, Graph = G>,
    S: Traversal<Error = T::Error> + TraversalView<'g, Graph = G>,
    F: FnMut(&'g G, Traverser<T::Position, T::Context>) -> S,
{
    type Position = S::Position;
    type Context = S::Context;
    type Error = T::Error;
    /// # 用途
    /// self 先推进活动子查询，再按需要读取主输入；错误报告一次后耗尽。
    /// 逐项交付全部子结果，子查询耗尽后释放并继续下一主输入，不按首匹配短路；错误清理后终止。
    fn next(&mut self) -> Result<Option<Traverser<S::Position, S::Context>>, T::Error> {
        // 设计已确认：优先读取 child，交付子结果；耗尽后释放并取下一主输入，转移输入给 build 并保存 child。不额外交付原输入；Err 或整体耗尽清理 child 与 active。
        self.next_inner()
    }
}
/// # 用途
/// upstream 为主查询；build 接收已绑定 view 与原结果副本，同步构造同一视图上的子查询。
/// build 返回的查询必须绑定传入的同一 view 实例，不能替换为同类型的其他视图。
/// 首匹配立即释放子查询并保留原结果一次；正常耗尽无匹配则丢弃原结果。子上下文修改不赋回原结果。
/// 创建不推进；子查询错误直接传播并终止主查询，不当作无匹配。
/// 子查询可异步推进，构造回调不可 await；取消时活动子查询及原结果保存在 self。
pub fn async_where_exists<'g, G, T, F, S>(
    upstream: T,
    build: F,
) -> Exists<'g, G, T, F, S, T::Position, T::Context>
where
    G: GraphBase + Sync + ?Sized + 'g,
    T: AsyncTraversal + TraversalView<'g, Graph = G>,
    S: AsyncTraversal<Error = T::Error> + TraversalView<'g, Graph = G>,
    F: FnMut(&'g G, Traverser<T::Position, T::Context>) -> S + Send,
    T::Position: Clone,
    T::Context: Clone,
{
    traversal_branch_inner::async_where_exists(upstream, build)
}
/// # 用途
/// upstream 为主查询；build 接收已绑定 view 与原结果副本，同步构造同一视图上的子查询。
/// build 返回的查询必须绑定传入的同一 view 实例，不能替换为同类型的其他视图。
/// 首匹配立即释放子查询并丢弃原结果；只有正常耗尽无匹配才保留原结果一次。子上下文修改不赋回原结果。
/// 创建不推进；子查询错误直接传播并终止主查询，不当作无匹配。
/// 子查询可异步推进，构造回调不可 await；取消时活动子查询及原结果保存在 self。
pub fn async_where_not_exists<'g, G, T, F, S>(
    upstream: T,
    build: F,
) -> Exists<'g, G, T, F, S, T::Position, T::Context>
where
    G: GraphBase + Sync + ?Sized + 'g,
    T: AsyncTraversal + TraversalView<'g, Graph = G>,
    S: AsyncTraversal<Error = T::Error> + TraversalView<'g, Graph = G>,
    F: FnMut(&'g G, Traverser<T::Position, T::Context>) -> S + Send,
    T::Position: Clone,
    T::Context: Clone,
{
    traversal_branch_inner::async_where_not_exists(upstream, build)
}
/// # 用途
/// upstream 为主查询；build 接收已绑定 view 与原结果所有权，同步构造同一视图上的子查询。
/// build 返回的查询必须绑定传入的同一 view 实例，不能替换为同类型的其他视图。
/// 逐项交付子结果及其上下文，不额外克隆；无子结果则无输出。
/// 创建不推进；子查询错误直接传播并终止主查询，不当作无匹配。
/// 子查询可异步推进，构造回调不可 await；取消时活动子查询及原结果保存在 self。
pub fn async_flat_map<'g, G, T, F, S>(upstream: T, build: F) -> FlatMap<'g, G, T, F, S>
where
    G: GraphBase + Sync + ?Sized + 'g,
    T: AsyncTraversal + TraversalView<'g, Graph = G>,
    S: AsyncTraversal<Error = T::Error> + TraversalView<'g, Graph = G>,
    F: FnMut(&'g G, Traverser<T::Position, T::Context>) -> S + Send,
{
    traversal_branch_inner::async_flat_map(upstream, build)
}
impl<'g, G, T, F, S> AsyncTraversal for Exists<'g, G, T, F, S, T::Position, T::Context>
where
    G: GraphBase + Sync + ?Sized + 'g,
    T: AsyncTraversal + TraversalView<'g, Graph = G>,
    S: AsyncTraversal<Error = T::Error> + TraversalView<'g, Graph = G>,
    F: FnMut(&'g G, Traverser<T::Position, T::Context>) -> S + Send,
    T::Position: Clone,
    T::Context: Clone,
{
    type Position = T::Position;
    type Context = T::Context;
    type Error = T::Error;
    /// # 用途
    /// self 先推进活动子查询，再按需要读取主输入；错误报告一次后耗尽。
    /// 耗尽、错误及首匹配短路均及时释放相应子查询；共享上下文不保证副作用隔离。
    fn next(
        &mut self,
    ) -> impl Future<Output = Result<Option<Traverser<T::Position, T::Context>>, T::Error>> + Send
    {
        // 设计已确认：短路选择同 <Exists as Traversal>::next；checking 保存后再 await，Pending 不重建子查询，就绪后的判断、清理和交付同次 poll 完成。
        self.async_next_inner()
    }
}
impl<'g, G, T, F, S> AsyncTraversal for FlatMap<'g, G, T, F, S>
where
    G: GraphBase + Sync + ?Sized + 'g,
    T: AsyncTraversal + TraversalView<'g, Graph = G>,
    S: AsyncTraversal<Error = T::Error> + TraversalView<'g, Graph = G>,
    F: FnMut(&'g G, Traverser<T::Position, T::Context>) -> S + Send,
{
    type Position = S::Position;
    type Context = S::Context;
    type Error = T::Error;
    /// # 用途
    /// self 先推进活动子查询，再按需要读取主输入；错误报告一次后耗尽。
    /// 逐项交付全部子结果，子查询耗尽后释放并继续下一主输入，不按首匹配短路；错误清理后终止。
    fn next(
        &mut self,
    ) -> impl Future<Output = Result<Option<Traverser<S::Position, S::Context>>, T::Error>> + Send
    {
        // 设计已确认：展开流程同 <FlatMap as Traversal>::next；child 保存后再 await，Pending 由主/子查询保留，不重新调用 build。
        self.async_next_inner()
    }
}
impl<'g, G: GraphBase + ?Sized + 'g, T, F, S, P, C> TraversalView<'g>
    for Exists<'g, G, T, F, S, P, C>
{
    type Graph = G;
    /// # 用途
    /// 返回主输入继承的固定读取视图，不推进主查询或子查询。
    fn view(&self) -> &'g G {
        self.view
    }
}
impl<'g, G: GraphBase + ?Sized + 'g, T, F, S> TraversalView<'g> for FlatMap<'g, G, T, F, S> {
    type Graph = G;
    /// # 用途
    /// 返回主输入继承的固定读取视图，不推进主查询或子查询。
    fn view(&self) -> &'g G {
        self.view
    }
}
