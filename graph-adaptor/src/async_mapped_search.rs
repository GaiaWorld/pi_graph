//! 映射视图全图及局部邻接异步谓词扫描，保留候选和对象读取的独立错误。

/// # 用途
/// 保留出入邻接创建及推进的独立错误，不强制两方向同型。
#[derive(Debug, PartialEq, Eq)]
pub enum AdjacentCandidateError<O, I> {
    /// 出邻接创建或推进失败。
    Outgoing(
        /// 底层出邻接错误。
        O,
    ),
    /// 入邻接创建或推进失败。
    Incoming(
        /// 底层入邻接错误。
        I,
    ),
}
/// # 用途
/// 局部邻接身份合并游标，Both 先出后入，读取模型之前按身份去重。
/// 仅由映射搜索构造；终止时两游标与去重集合均释放。
pub struct AsyncMappedAdjacentCandidates<O, I, E> {
    /// 尚未耗尽的出边游标，未请求该方向或终止时为 None。
    outgoing: Option<O>,
    /// 尚未耗尽的入边游标，出边耗尽后才推进。
    incoming: Option<I>,
    /// Both 已见身份，包括谓词后来拒绝的边；单向为 None，终止时释放。
    seen: Option<std::collections::HashSet<E>>,
}
impl<O, I, E> AsyncCursor for AsyncMappedAdjacentCandidates<O, I, E>
where
    O: AsyncCursor<Item = E>,
    I: AsyncCursor<Item = E>,
    E: Copy + Eq + std::hash::Hash + Send,
{
    type Item = E;
    type Error = AdjacentCandidateError<O::Error, I::Error>;
    /// # 用途
    /// self 为固定锚点候选游标；先出后入，Both 每身份至多交付一次，自环一次，平行边保留。
    /// 取消等待保留底层进度；取得身份后同次 poll 记录并交付或跳过，不在局部变量挂起时丢失身份。
    /// 方向错误分类交付一次，随后释放两游标及集合并永久耗尽；正常耗尽同样释放，不读取对象或端点。
    fn next(&mut self) -> impl Future<Output = Result<Option<E>, Self::Error>> + Send {
        // 设计已确认：先推进 outgoing，耗尽移除；再推进 incoming；Some 在同次 poll 检查/记录 seen，重复继续，否则交付。
        // 方向 Err 分类，清空两游标及 seen 后交付；两游标均空则清理 seen 并永久返回 None，不打开新游标。
        self.next_inner()
    }
}
impl<G, F, Q> AsyncAdjacentEdgeSearch<Q> for MapNodes<G, F>
where
    G: GraphBase,
    MapNodes<G, F>: AsyncOutEdges
        + AsyncInEdges
        + AsyncEdgeAccess
        + GraphBase<NodeId = G::NodeId, EdgeId = G::EdgeId>,
    G::EdgeId: Send,
    G::NodeId: Send,
    Q: Fn(&<MapNodes<G, F> as AsyncEdgeAccess>::Edge) -> bool + Sync + ?Sized,
{
    type Error = AsyncMappedSearchError<
        AdjacentCandidateError<<Self as AsyncOutEdges>::Error, <Self as AsyncInEdges>::Error>,
        <Self as AsyncEdgeAccess>::Error,
        G::EdgeId,
    >;
    type Cursor<'a>
        = AsyncMappedEdgeSearch<
        'a,
        Self,
        AsyncMappedAdjacentCandidates<
            <Self as AsyncOutEdges>::Cursor<'a>,
            <Self as AsyncInEdges>::Cursor<'a>,
            G::EdgeId,
        >,
        Q,
    >
    where
        Self: 'a,
        Q: 'a;
    /// # 用途
    /// self 为稳定映射视图；anchor 为当前视图节点；direction 为局部范围；query 判断当前视图边值。
    /// 准备只打开请求方向的游标，Both 按出后入顺序创建；不启动未请求方向、不扫描全图或读取锚点模型。
    /// 无效或不可见锚点沿用底层空邻接；创建失败分类为 Candidate(Outgoing/Incoming)，释放已创建资源后返回 Err。
    /// 候选由 AsyncMappedAdjacentCandidates 在对象读取前去重；读取和判定沿用 AsyncMappedEdgeSearch::next，Missing/Read 保留来源。
    /// Both 需后端允许两邻接游标共存，扫描需候选与单次对象读取共存；拓扑、属性、mapper、query 须稳定。
    /// 不修改图；取消准备不交付游标，已创建本地资源释放，远端回收沿用后端；取消 next 保留同一读取。
    fn search_adjacent_edges<'a>(
        &'a self,
        anchor: G::NodeId,
        direction: EdgeDirection,
        query: &'a Q,
    ) -> impl Future<Output = Result<Self::Cursor<'a>, Self::Error>> + Send + 'a {
        // Both 等出游标创建成功后才调用入边接口；等待期间保留可跨线程移动的锚点。
        // 两个方向游标装入局部候选，Both 分配空 seen；构造边扫描游标，Ready，不预读模型；不引入自引用。
        self.mapped_async_search_adjacent_inner(anchor, direction, query)
    }
}
impl<G, F, Q> AsyncAdjacentEdgeSearch<Q> for MapEdges<G, F>
where
    G: GraphBase,
    MapEdges<G, F>: AsyncOutEdges
        + AsyncInEdges
        + AsyncEdgeAccess
        + GraphBase<NodeId = G::NodeId, EdgeId = G::EdgeId>,
    G::EdgeId: Send,
    G::NodeId: Send,
    Q: Fn(&<MapEdges<G, F> as AsyncEdgeAccess>::Edge) -> bool + Sync + ?Sized,
{
    type Error = AsyncMappedSearchError<
        AdjacentCandidateError<<Self as AsyncOutEdges>::Error, <Self as AsyncInEdges>::Error>,
        <Self as AsyncEdgeAccess>::Error,
        G::EdgeId,
    >;
    type Cursor<'a>
        = AsyncMappedEdgeSearch<
        'a,
        Self,
        AsyncMappedAdjacentCandidates<
            <Self as AsyncOutEdges>::Cursor<'a>,
            <Self as AsyncInEdges>::Cursor<'a>,
            G::EdgeId,
        >,
        Q,
    >
    where
        Self: 'a,
        Q: 'a;
    /// # 用途
    /// self 为稳定映射视图；anchor 为当前视图节点；direction 为局部范围；query 判断当前视图边值。
    /// 准备只打开请求方向的游标，Both 按出后入顺序创建；不启动未请求方向、不扫描全图或读取锚点模型。
    /// 无效或不可见锚点沿用底层空邻接；创建失败分类为 Candidate(Outgoing/Incoming)，释放已创建资源后返回 Err。
    /// 候选由 AsyncMappedAdjacentCandidates 在对象读取前去重；读取和判定沿用 AsyncMappedEdgeSearch::next，Missing/Read 保留来源。
    /// Both 需后端允许两邻接游标共存，扫描需候选与单次对象读取共存；拓扑、属性、mapper、query 须稳定。
    /// 不修改图；取消准备不交付游标，已创建本地资源释放，远端回收沿用后端；取消 next 保留同一读取。
    fn search_adjacent_edges<'a>(
        &'a self,
        anchor: G::NodeId,
        direction: EdgeDirection,
        query: &'a Q,
    ) -> impl Future<Output = Result<Self::Cursor<'a>, Self::Error>> + Send + 'a {
        // Both 等出游标创建成功后才调用入边接口；等待期间保留可跨线程移动的锚点。
        // 两个方向游标装入局部候选，Both 分配空 seen；构造边扫描游标，Ready，不预读模型；不引入自引用。
        self.mapped_async_search_adjacent_inner(anchor, direction, query)
    }
}
#[path = "async_mapped_search_inner.rs"]
mod async_mapped_search_inner;
use crate::{MapEdges, MapNodes};
use graph_core::*;
use std::{future::Future, pin::Pin};
/// # 用途
/// 区分扫描游标故障、属性读取故障与已枚举身份缺失，不要求底层错误同型。
#[derive(Debug, PartialEq, Eq)]
pub enum AsyncMappedSearchError<C, R, I> {
    /// 候选游标创建或推进失败。
    Candidate(
        /// 底层候选错误，原样保留。
        C,
    ),
    /// 当前对象读取失败。
    Read(
        /// 底层读取错误，原样保留。
        R,
    ),
    /// 稳定视图已枚举的身份无法读取，不是不匹配。
    Missing(
        /// 当前节点或边的身份。
        I,
    ),
}
/// 单次对象读取状态；候选推进取消由底层 AsyncCursor 保存。
enum MappedReadStep<'a, I, O, E> {
    /// 尚无在途对象读取，可以请求下一个候选。
    Ready,
    /// 已取得候选，读取 Future 属于游标而非本次 next 调用。
    Reading {
        /// 尚未交付的身份，取消后不能丢失。
        id: I,
        /// 借外部稳定视图的固定 Future，不借游标自身字段，无自引用。
        pending: Pin<Box<dyn Future<Output = Result<Option<O>, E>> + Send + 'a>>,
    },
    /// 首错或耗尽后永久终止，不再访问后端。
    Finished,
}

/// # 用途
/// 借稳定映射视图逐项读取节点并筛选，只交付身份；不持有临时模型借用。
pub struct AsyncMappedNodeSearch<'a, V: AsyncNodeAccess, R, Q: ?Sized> {
    /// 固定外部视图，不能把视图搬入产生自引用。
    view: &'a V,
    /// 固定只读条件，可借调用方会话，不要求 static。
    query: &'a Q,
    /// 唯一候选游标，终止时移除并释放。
    active: Option<R>,
    /// 当前候选与对象读取 Future；对象只在就绪判定期间存活。
    step: MappedReadStep<'a, V::NodeId, V::NodeRef<'a>, V::Error>,
}
impl<'a, V, R, Q> AsyncCursor for AsyncMappedNodeSearch<'a, V, R, Q>
where
    V: AsyncNodeAccess,
    R: AsyncCursor<Item = V::NodeId>,
    V::NodeId: Send,
    Q: Fn(&V::Node) -> bool + Sync + ?Sized,
{
    type Item = V::NodeId;
    type Error = AsyncMappedSearchError<R::Error, V::Error, V::NodeId>;
    /// # 用途
    /// self 为当前扫描游标；保持候选顺序，逐项读取当前视图值并判断，匹配只交付身份。
    /// 不匹配继续扫描，无预取；mapper 在访问侧执行，query 同步执行，完成判定后立即释放对象。
    /// 取消保留候选进度及 Reading 内同一个 Future，恢复不重建读取，不重复调用 mapper 或 query。
    /// Candidate/Read/Missing 各原样分类报告一次后移除 active、释放在途资源并 Finished；None 同样永久耗尽。
    /// 不修改图；Drop 释放本地资源，远端回收沿用后端；panic 不保证可恢复。
    fn next(&mut self) -> impl Future<Output = Result<Option<Self::Item>, Self::Error>> + Send {
        // 设计已确认：Finished 返回 None；Ready 等待 active.next，Err/None 清理后终止，Some 保存身份及 view.node(id) 的固定 Future。
        // Reading 只轮询已保存 Future；Pending 不变，Err 报 Read，None 报 Missing；Some 在同次 poll 借 weight 调用 query 并释放对象。
        // 判定后回到 Ready；匹配交付当前身份，不匹配再取下一候选；任意正常错误先清理再交付且不重试。
        self.next_inner()
    }
}
impl<G, F, Q> AsyncNodeSearch<Q> for MapNodes<G, F>
where
    G: GraphBase,
    MapNodes<G, F>:
        AsyncNodeIds + AsyncNodeAccess + GraphBase<NodeId = G::NodeId, EdgeId = G::EdgeId>,
    G::NodeId: Send,
    Q: Fn(&<MapNodes<G, F> as AsyncNodeAccess>::Node) -> bool + Sync + ?Sized,
{
    type Error = AsyncMappedSearchError<
        <Self as AsyncNodeIds>::Error,
        <Self as AsyncNodeAccess>::Error,
        G::NodeId,
    >;
    type Cursor<'a>
        = AsyncMappedNodeSearch<'a, Self, <Self as AsyncNodeIds>::Cursor<'a>, Q>
    where
        Self: 'a,
        Q: 'a;
    /// # 用途
    /// self 为稳定映射视图；query 判断当前视图节点值，不转发原模型条件或使用原模型索引。
    /// 准备仅打开身份游标，不读取模型、不调用 query；创建失败返回 Candidate，成功后由 AsyncMappedNodeSearch::next 逐项读取与筛选。
    /// 保持候选顺序，每身份一次，不排序或全量收集；后续访问重新映射，无结果值缓存。
    /// 拓扑、属性、mapper 和 query 在使用期须稳定；不修改图，取消准备不交付游标，资源回收沿用后端。
    fn search_nodes<'a>(
        &'a self,
        query: &'a Q,
    ) -> impl Future<Output = Result<Self::Cursor<'a>, Self::Error>> + Send + 'a {
        // 设计已确认：打开本视图 AsyncNodeIds，创建失败映射 Candidate；成功以外部 view/query 借用、Some(cursor)、Ready 构造扫描游标。
        self.mapped_async_search_nodes_inner(query)
    }
}
impl<G, F, Q> AsyncNodeSearch<Q> for MapEdges<G, F>
where
    G: GraphBase,
    MapEdges<G, F>:
        AsyncNodeIds + AsyncNodeAccess + GraphBase<NodeId = G::NodeId, EdgeId = G::EdgeId>,
    G::NodeId: Send,
    Q: Fn(&<MapEdges<G, F> as AsyncNodeAccess>::Node) -> bool + Sync + ?Sized,
{
    type Error = AsyncMappedSearchError<
        <Self as AsyncNodeIds>::Error,
        <Self as AsyncNodeAccess>::Error,
        G::NodeId,
    >;
    type Cursor<'a>
        = AsyncMappedNodeSearch<'a, Self, <Self as AsyncNodeIds>::Cursor<'a>, Q>
    where
        Self: 'a,
        Q: 'a;
    /// # 用途
    /// self 为稳定映射视图；query 判断当前视图节点值，不转发原模型条件或使用原模型索引。
    /// 准备仅打开身份游标，不读取模型、不调用 query；创建失败返回 Candidate，成功后由 AsyncMappedNodeSearch::next 逐项读取与筛选。
    /// 保持候选顺序，每身份一次，不排序或全量收集；后续访问重新映射，无结果值缓存。
    /// 拓扑、属性、mapper 和 query 在使用期须稳定；不修改图，取消准备不交付游标，资源回收沿用后端。
    fn search_nodes<'a>(
        &'a self,
        query: &'a Q,
    ) -> impl Future<Output = Result<Self::Cursor<'a>, Self::Error>> + Send + 'a {
        // 设计已确认：打开本视图 AsyncNodeIds，创建失败映射 Candidate；成功以外部 view/query 借用、Some(cursor)、Ready 构造扫描游标。
        self.mapped_async_search_nodes_inner(query)
    }
}

/// # 用途
/// 借稳定映射视图逐项读取边并筛选，只交付身份；不持有临时模型借用。
pub struct AsyncMappedEdgeSearch<'a, V: AsyncEdgeAccess, R, Q: ?Sized> {
    /// 固定外部视图，不能把视图搬入产生自引用。
    view: &'a V,
    /// 固定只读条件，可借调用方会话，不要求 static。
    query: &'a Q,
    /// 唯一候选游标，终止时移除并释放。
    active: Option<R>,
    /// 当前候选与对象读取 Future；对象只在就绪判定期间存活。
    step: MappedReadStep<'a, V::EdgeId, V::EdgeRef<'a>, V::Error>,
}
impl<'a, V, R, Q> AsyncCursor for AsyncMappedEdgeSearch<'a, V, R, Q>
where
    V: AsyncEdgeAccess,
    R: AsyncCursor<Item = V::EdgeId>,
    V::EdgeId: Send,
    Q: Fn(&V::Edge) -> bool + Sync + ?Sized,
{
    type Item = V::EdgeId;
    type Error = AsyncMappedSearchError<R::Error, V::Error, V::EdgeId>;
    /// # 用途
    /// self 为当前扫描游标；保持候选顺序，逐项读取当前视图值并判断，匹配只交付身份。
    /// 不匹配继续扫描，无预取；mapper 在访问侧执行，query 同步执行，完成判定后立即释放对象。
    /// 取消保留候选进度及 Reading 内同一个 Future，恢复不重建读取，不重复调用 mapper 或 query。
    /// Candidate/Read/Missing 各原样分类报告一次后移除 active、释放在途资源并 Finished；None 同样永久耗尽。
    /// 不修改图；Drop 释放本地资源，远端回收沿用后端；panic 不保证可恢复。
    fn next(&mut self) -> impl Future<Output = Result<Option<Self::Item>, Self::Error>> + Send {
        // 设计已确认：Finished 返回 None；Ready 等待 active.next，Err/None 清理后终止，Some 保存身份及 view.edge(id) 的固定 Future。
        // Reading 只轮询已保存 Future；Pending 不变，Err 报 Read，None 报 Missing；Some 在同次 poll 借 weight 调用 query 并释放对象。
        // 判定后回到 Ready；匹配交付当前身份，不匹配再取下一候选；任意正常错误先清理再交付且不重试。
        self.next_inner()
    }
}
impl<G, F, Q> AsyncEdgeSearch<Q> for MapNodes<G, F>
where
    G: GraphBase,
    MapNodes<G, F>:
        AsyncEdgeIds + AsyncEdgeAccess + GraphBase<NodeId = G::NodeId, EdgeId = G::EdgeId>,
    G::EdgeId: Send,
    Q: Fn(&<MapNodes<G, F> as AsyncEdgeAccess>::Edge) -> bool + Sync + ?Sized,
{
    type Error = AsyncMappedSearchError<
        <Self as AsyncEdgeIds>::Error,
        <Self as AsyncEdgeAccess>::Error,
        G::EdgeId,
    >;
    type Cursor<'a>
        = AsyncMappedEdgeSearch<'a, Self, <Self as AsyncEdgeIds>::Cursor<'a>, Q>
    where
        Self: 'a,
        Q: 'a;
    /// # 用途
    /// self 为稳定映射视图；query 判断当前视图边值，不转发原模型条件或使用原模型索引。
    /// 准备仅打开身份游标，不读取模型、不调用 query；创建失败返回 Candidate，成功后由 AsyncMappedEdgeSearch::next 逐项读取与筛选。
    /// 保持候选顺序，每身份一次，不排序或全量收集；后续访问重新映射，无结果值缓存。
    /// 拓扑、属性、mapper 和 query 在使用期须稳定；不修改图，取消准备不交付游标，资源回收沿用后端。
    fn search_edges<'a>(
        &'a self,
        query: &'a Q,
    ) -> impl Future<Output = Result<Self::Cursor<'a>, Self::Error>> + Send + 'a {
        // 设计已确认：打开本视图 AsyncEdgeIds，创建失败映射 Candidate；成功以外部 view/query 借用、Some(cursor)、Ready 构造扫描游标。
        self.mapped_async_search_edges_inner(query)
    }
}
impl<G, F, Q> AsyncEdgeSearch<Q> for MapEdges<G, F>
where
    G: GraphBase,
    MapEdges<G, F>:
        AsyncEdgeIds + AsyncEdgeAccess + GraphBase<NodeId = G::NodeId, EdgeId = G::EdgeId>,
    G::EdgeId: Send,
    Q: Fn(&<MapEdges<G, F> as AsyncEdgeAccess>::Edge) -> bool + Sync + ?Sized,
{
    type Error = AsyncMappedSearchError<
        <Self as AsyncEdgeIds>::Error,
        <Self as AsyncEdgeAccess>::Error,
        G::EdgeId,
    >;
    type Cursor<'a>
        = AsyncMappedEdgeSearch<'a, Self, <Self as AsyncEdgeIds>::Cursor<'a>, Q>
    where
        Self: 'a,
        Q: 'a;
    /// # 用途
    /// self 为稳定映射视图；query 判断当前视图边值，不转发原模型条件或使用原模型索引。
    /// 准备仅打开身份游标，不读取模型、不调用 query；创建失败返回 Candidate，成功后由 AsyncMappedEdgeSearch::next 逐项读取与筛选。
    /// 保持候选顺序，每身份一次，不排序或全量收集；后续访问重新映射，无结果值缓存。
    /// 拓扑、属性、mapper 和 query 在使用期须稳定；不修改图，取消准备不交付游标，资源回收沿用后端。
    fn search_edges<'a>(
        &'a self,
        query: &'a Q,
    ) -> impl Future<Output = Result<Self::Cursor<'a>, Self::Error>> + Send + 'a {
        // 设计已确认：打开本视图 AsyncEdgeIds，创建失败映射 Candidate；成功以外部 view/query 借用、Some(cursor)、Ready 构造扫描游标。
        self.mapped_async_search_edges_inner(query)
    }
}
