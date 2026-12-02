//! 后端搜索到固定视图查询流的惰性桥接，不额外验证身份。
#[path = "search_inner.rs"]
mod traversal_search_inner;
use crate::{
    AsyncEdgeSearch, AsyncNodeSearch, AsyncTraversal, EdgePosition, EdgeSearch, NodePosition,
    NodeSearch, Traversal, TraversalError, TraversalView, Traverser,
};

use std::{future::Future, pin::Pin};

/// 同步搜索的准备、迭代与永久终止状态。
enum SearchStep<I> {
    /// 第一次推进才调用后端搜索。
    New,
    /// 已准备的身份迭代器。
    Reading {
        /// 保持后端顺序，不额外去重。
        iter: I,
    },
    /// 首错或耗尽后不再调用后端。
    Finished,
}
/// 异步搜索的取消安全状态，准备 Future 不借执行对象自身。
enum AsyncSearchStep<'g, R, E> {
    /// 尚未启动后端准备。
    New,
    /// 后端准备已启动，取消推进不释放该操作。
    Opening {
        /// 借外部视图与条件的同一次准备。
        pending: Pin<Box<dyn Future<Output = Result<R, E>> + Send + 'g>>,
    },
    /// 准备完成，游标自身保证取消安全。
    Reading {
        /// 固定视图上的身份结果游标。
        cursor: R,
    },
    /// 错误或耗尽后永久终止。
    Finished,
}

/// # 用途
/// 同步节点搜索起点；单位上下文，保持后端顺序和按身份唯一性。
/// 视图与条件借用覆盖查询使用期，不隐含属性快照。
pub struct NodeSearchSource<'g, G, Q>
where
    G: NodeSearch<Q> + ?Sized + 'g,
    Q: ?Sized + 'g,
{
    /// 整个执行期的同一读取视图。
    view: &'g G,
    /// 后端类型化条件，执行期间保持稳定。
    query: &'g Q,
    /// 准备及迭代资源的唯一所有者。
    step: SearchStep<G::Iter<'g>>,
}
/// # 用途
/// view 为一致读取视图，query 为借用条件；仅保存借用，不调用后端。
/// 首次推进才准备，准备失败交付一次 Execution 错误；不额外检查身份存在性。
/// 同步后端可能物化完整结果，限量输出不承诺降低准备成本。
pub fn nodes_by_query<'g, G, Q>(view: &'g G, query: &'g Q) -> NodeSearchSource<'g, G, Q>
where
    G: NodeSearch<Q> + ?Sized + 'g,
    Q: ?Sized + 'g,
{
    traversal_search_inner::nodes_by_query(view, query)
}
impl<'g, G, Q> TraversalView<'g> for NodeSearchSource<'g, G, Q>
where
    G: NodeSearch<Q> + ?Sized + 'g,
    Q: ?Sized + 'g,
{
    type Graph = G;
    /// # 用途
    /// self 保存的同一外部视图，不推进搜索或读取属性。
    fn view(&self) -> &'g G {
        self.view
    }
}
impl<'g, G, Q> Traversal for NodeSearchSource<'g, G, Q>
where
    G: NodeSearch<Q> + ?Sized + 'g,
    Q: ?Sized + 'g,
{
    type Position = NodePosition<G::NodeId>;
    type Context = ();
    type Error = TraversalError<G::Error>;
    /// # 用途
    /// self 为当前搜索状态；成功交付下一身份或耗尽，首错后持续耗尽并释放资源。
    /// 不修改图；不额外排序、去重或读取属性。
    fn next(
        &mut self,
    ) -> Result<Option<Traverser<NodePosition<G::NodeId>>>, TraversalError<G::Error>> {
        // 设计已确认：New 调用 search_nodes，成功保存 Reading，失败转 Finished 并报告 Execution；Reading 的 Some 包装节点及单位上下文，None 释放迭代器并终止，无逐项错误。
        self.next_inner()
    }
}

/// # 用途
/// 异步节点搜索起点；单位上下文，保持后端顺序和按身份唯一性。
/// 视图与条件借用覆盖查询使用期，不隐含属性快照。
pub struct AsyncNodeSearchSource<'g, G, Q>
where
    G: AsyncNodeSearch<Q> + ?Sized + 'g,
    Q: ?Sized + Sync + 'g,
{
    /// 整个执行期的同一读取视图。
    view: &'g G,
    /// 后端类型化条件，执行期间保持稳定。
    query: &'g Q,
    /// 准备及迭代资源的唯一所有者。
    step: AsyncSearchStep<'g, G::Cursor<'g>, G::Error>,
}
/// # 用途
/// view 为一致读取视图，query 为借用条件；仅保存借用，不调用后端。
/// 首次推进才准备，准备失败交付一次 Execution 错误；不额外检查身份存在性。
/// 同步后端可能物化完整结果，限量输出不承诺降低准备成本。
pub fn async_nodes_by_query<'g, G, Q>(view: &'g G, query: &'g Q) -> AsyncNodeSearchSource<'g, G, Q>
where
    G: AsyncNodeSearch<Q> + ?Sized + 'g,
    Q: ?Sized + Sync + 'g,
{
    traversal_search_inner::async_nodes_by_query(view, query)
}
impl<'g, G, Q> TraversalView<'g> for AsyncNodeSearchSource<'g, G, Q>
where
    G: AsyncNodeSearch<Q> + ?Sized + 'g,
    Q: ?Sized + Sync + 'g,
{
    type Graph = G;
    /// # 用途
    /// self 保存的同一外部视图，不推进搜索或读取属性。
    fn view(&self) -> &'g G {
        self.view
    }
}
impl<'g, G, Q> AsyncTraversal for AsyncNodeSearchSource<'g, G, Q>
where
    G: AsyncNodeSearch<Q> + ?Sized + 'g,
    Q: ?Sized + Sync + 'g,
    G::NodeId: Send,
{
    type Position = NodePosition<G::NodeId>;
    type Context = ();
    type Error = TraversalError<G::Error>;
    /// # 用途
    /// self 为当前搜索状态；成功交付下一身份或耗尽，首错后持续耗尽并释放资源。
    /// 取消 Pending 保留准备 Future 或结果游标，恢复不重新发起准备。
    fn next(
        &mut self,
    ) -> impl Future<
        Output = Result<Option<Traverser<NodePosition<G::NodeId>>>, TraversalError<G::Error>>,
    > + Send {
        // 设计已确认：New 启动 search_nodes 并保存 Opening 后 await；成功保存 Reading 游标，Some 同次 poll 包装交付。准备或逐项 Err 清理后报告 Execution；None 转 Finished；Pending 保留操作。
        self.next_inner()
    }
}

/// # 用途
/// 同步边搜索起点；单位上下文，保持后端顺序和按身份唯一性。
/// 视图与条件借用覆盖查询使用期，不隐含属性快照。
pub struct EdgeSearchSource<'g, G, Q>
where
    G: EdgeSearch<Q> + ?Sized + 'g,
    Q: ?Sized + 'g,
{
    /// 整个执行期的同一读取视图。
    view: &'g G,
    /// 后端类型化条件，执行期间保持稳定。
    query: &'g Q,
    /// 准备及迭代资源的唯一所有者。
    step: SearchStep<G::Iter<'g>>,
}
/// # 用途
/// view 为一致读取视图，query 为借用条件；仅保存借用，不调用后端。
/// 首次推进才准备，准备失败交付一次 Execution 错误；不额外检查身份存在性。
/// 同步后端可能物化完整结果，限量输出不承诺降低准备成本。
pub fn edges_by_query<'g, G, Q>(view: &'g G, query: &'g Q) -> EdgeSearchSource<'g, G, Q>
where
    G: EdgeSearch<Q> + ?Sized + 'g,
    Q: ?Sized + 'g,
{
    traversal_search_inner::edges_by_query(view, query)
}
impl<'g, G, Q> TraversalView<'g> for EdgeSearchSource<'g, G, Q>
where
    G: EdgeSearch<Q> + ?Sized + 'g,
    Q: ?Sized + 'g,
{
    type Graph = G;
    /// # 用途
    /// self 保存的同一外部视图，不推进搜索或读取属性。
    fn view(&self) -> &'g G {
        self.view
    }
}
impl<'g, G, Q> Traversal for EdgeSearchSource<'g, G, Q>
where
    G: EdgeSearch<Q> + ?Sized + 'g,
    Q: ?Sized + 'g,
{
    type Position = EdgePosition<G::EdgeId>;
    type Context = ();
    type Error = TraversalError<G::Error>;
    /// # 用途
    /// self 为当前搜索状态；成功交付下一身份或耗尽，首错后持续耗尽并释放资源。
    /// 不修改图；不额外排序、去重或读取属性。
    fn next(
        &mut self,
    ) -> Result<Option<Traverser<EdgePosition<G::EdgeId>>>, TraversalError<G::Error>> {
        // 设计已确认：流程同 <NodeSearchSource as Traversal>::next；改用 search_edges 与边位置包装，同步 SearchStep 无逐项错误。
        self.next_inner()
    }
}

/// # 用途
/// 异步边搜索起点；单位上下文，保持后端顺序和按身份唯一性。
/// 视图与条件借用覆盖查询使用期，不隐含属性快照。
pub struct AsyncEdgeSearchSource<'g, G, Q>
where
    G: AsyncEdgeSearch<Q> + ?Sized + 'g,
    Q: ?Sized + Sync + 'g,
{
    /// 整个执行期的同一读取视图。
    view: &'g G,
    /// 后端类型化条件，执行期间保持稳定。
    query: &'g Q,
    /// 准备及迭代资源的唯一所有者。
    step: AsyncSearchStep<'g, G::Cursor<'g>, G::Error>,
}
/// # 用途
/// view 为一致读取视图，query 为借用条件；仅保存借用，不调用后端。
/// 首次推进才准备，准备失败交付一次 Execution 错误；不额外检查身份存在性。
/// 同步后端可能物化完整结果，限量输出不承诺降低准备成本。
pub fn async_edges_by_query<'g, G, Q>(view: &'g G, query: &'g Q) -> AsyncEdgeSearchSource<'g, G, Q>
where
    G: AsyncEdgeSearch<Q> + ?Sized + 'g,
    Q: ?Sized + Sync + 'g,
{
    traversal_search_inner::async_edges_by_query(view, query)
}
impl<'g, G, Q> TraversalView<'g> for AsyncEdgeSearchSource<'g, G, Q>
where
    G: AsyncEdgeSearch<Q> + ?Sized + 'g,
    Q: ?Sized + Sync + 'g,
{
    type Graph = G;
    /// # 用途
    /// self 保存的同一外部视图，不推进搜索或读取属性。
    fn view(&self) -> &'g G {
        self.view
    }
}
impl<'g, G, Q> AsyncTraversal for AsyncEdgeSearchSource<'g, G, Q>
where
    G: AsyncEdgeSearch<Q> + ?Sized + 'g,
    Q: ?Sized + Sync + 'g,
    G::EdgeId: Send,
{
    type Position = EdgePosition<G::EdgeId>;
    type Context = ();
    type Error = TraversalError<G::Error>;
    /// # 用途
    /// self 为当前搜索状态；成功交付下一身份或耗尽，首错后持续耗尽并释放资源。
    /// 取消 Pending 保留准备 Future 或结果游标，恢复不重新发起准备。
    fn next(
        &mut self,
    ) -> impl Future<
        Output = Result<Option<Traverser<EdgePosition<G::EdgeId>>>, TraversalError<G::Error>>,
    > + Send {
        // 设计已确认：流程同 <AsyncNodeSearchSource as AsyncTraversal>::next；改用 search_edges 与边位置包装，沿用 Opening/Reading 取消及终止语义。
        self.next_inner()
    }
}
