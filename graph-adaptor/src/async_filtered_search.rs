//! 边过滤视图的异步条件搜索；同步谓词不在挂起点持有临时身份。
#[path = "async_filtered_search_inner.rs"]
mod async_filtered_search_inner;
use crate::{EdgeFiltered, SelectionIndependent};
use graph_core::{
    AsyncAdjacentEdgeSearch, AsyncCursor, AsyncEdgeSearch, AsyncNodeSearch, EdgeDirection,
};
use std::future::Future;
/// # 用途
/// 在可取消恢复的身份游标上同步过滤，保留顺序及底层唯一性；首错或耗尽后释放游标。
pub struct AsyncFilteredEdges<'a, R, F> {
    /// 唯一活动游标；None 表示永久终止，不再调用底层或谓词。
    active: Option<R>,
    /// 借当前过滤视图的稳定边谓词，不拥有或克隆选择状态。
    predicate: &'a F,
}
impl<R, F> AsyncCursor for AsyncFilteredEdges<'_, R, F>
where
    R: AsyncCursor,
    R::Item: Copy + Send,
    F: Fn(R::Item) -> bool + Sync,
{
    type Item = R::Item;
    type Error = R::Error;
    /// # 用途
    /// self 串行读取到下一可见身份；false 继续、true 同次 poll 交付，首错原样报告一次后耗尽。
    /// 取消 Pending 由持有的底层游标保存进度；不在被取消的 Future 暂存已读身份，不重调已完成谓词。
    /// 不预取下一匹配、不修改图；谓词须稳定，panic 原样传播，不承诺恢复。
    fn next(&mut self) -> impl Future<Output = Result<Option<Self::Item>, Self::Error>> + Send {
        // 设计已确认：无 active 持续 None；等待游标 next，Pending 由游标保存。
        // Some 同步判定，true 同次 poll 交付，false 继续；Err/None 移除 active 再报告，不重试。
        self.next_inner()
    }
}
impl<'q, G, F, Q: ?Sized> AsyncNodeSearch<SelectionIndependent<'q, Q>> for EdgeFiltered<G, F>
where
    G: AsyncNodeSearch<Q>,
    F: Fn(G::EdgeId) -> bool + Sync,
{
    type Error = G::Error;
    type Cursor<'a>
        = G::Cursor<'a>
    where
        Self: 'a,
        SelectionIndependent<'q, Q>: 'a;
    /// # 用途
    /// self 为稳定边过滤视图，condition 保证搜索与选择取交集等价；原条件交给底层准备搜索。
    /// 节点集合保持不变，不调用边谓词，直接保留底层游标。
    /// 准备及推进错误原样传播，不物化结果；取消创建沿用底层，查询组合器持有同一创建 Future。
    fn search_nodes<'a>(
        &'a self,
        condition: &'a SelectionIndependent<'q, Q>,
    ) -> impl Future<Output = Result<Self::Cursor<'a>, Self::Error>> + Send + 'a {
        // 设计已确认：同步阶段取得底层 search_nodes Future；成功原样返回游标，错误原样返回。
        self.async_filtered_search_nodes_inner(condition)
    }
}
impl<'q, G, F, Q: ?Sized> AsyncEdgeSearch<SelectionIndependent<'q, Q>> for EdgeFiltered<G, F>
where
    G: AsyncEdgeSearch<Q>,
    F: Fn(G::EdgeId) -> bool + Sync,
    G::EdgeId: Send,
{
    type Error = G::Error;
    type Cursor<'a>
        = AsyncFilteredEdges<'a, G::Cursor<'a>, F>
    where
        Self: 'a,
        SelectionIndependent<'q, Q>: 'a;
    /// # 用途
    /// self 为稳定边过滤视图，condition 保证搜索与选择取交集等价；原条件交给底层准备搜索。
    /// 成功游标按边谓词筛选身份，不重新执行条件，保持底层相对顺序和唯一性。
    /// 准备及推进错误原样传播，不物化结果；取消创建沿用底层，查询组合器持有同一创建 Future。
    fn search_edges<'a>(
        &'a self,
        condition: &'a SelectionIndependent<'q, Q>,
    ) -> impl Future<Output = Result<Self::Cursor<'a>, Self::Error>> + Send + 'a {
        // 设计已确认：同步阶段取得底层 search_edges Future；成功包装 AsyncFilteredEdges，错误原样返回。
        self.async_filtered_search_edges_inner(condition)
    }
}
impl<'q, G, F, Q: ?Sized> AsyncAdjacentEdgeSearch<SelectionIndependent<'q, Q>>
    for EdgeFiltered<G, F>
where
    G: AsyncAdjacentEdgeSearch<Q>,
    F: Fn(G::EdgeId) -> bool + Sync,
    G::EdgeId: Send,
{
    type Error = G::Error;
    type Cursor<'a>
        = AsyncFilteredEdges<'a, G::Cursor<'a>, F>
    where
        Self: 'a,
        SelectionIndependent<'q, Q>: 'a;
    /// # 用途
    /// self 为稳定边过滤视图，condition 保证搜索与选择取交集等价；anchor 和 direction 沿用当前视图范围。
    /// 成功游标按边谓词筛选身份，不重新执行条件，保持底层相对顺序和唯一性。
    /// 准备及推进错误原样传播，不物化结果；取消创建沿用底层，查询组合器持有同一创建 Future。
    fn search_adjacent_edges<'a>(
        &'a self,
        anchor: Self::NodeId,
        direction: EdgeDirection,
        condition: &'a SelectionIndependent<'q, Q>,
    ) -> impl Future<Output = Result<Self::Cursor<'a>, Self::Error>> + Send + 'a {
        // 设计已确认：同步阶段取得底层 search_adjacent_edges Future；成功包装 AsyncFilteredEdges，错误原样返回。
        self.async_filtered_search_adjacent_edges_inner(anchor, direction, condition)
    }
}
