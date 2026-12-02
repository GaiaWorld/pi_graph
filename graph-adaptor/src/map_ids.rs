//! 双向身份翻译适配器；不分配存储 ID，不过滤原图，不复制业务数据。
//!
//! 未显式保证身份无关的条件不能自动转发：
//! ```compile_fail
//! use graph_adaptor::{MapIds,IdMapping};
//! use graph_core::NodeSearch;
//! fn unwrapped<G,NM,EM,Q:?Sized>(view:&MapIds<G,NM,EM>,condition:&Q)
//! where G:NodeSearch<Q>,NM:IdMapping<G::NodeId>,EM:IdMapping<G::EdgeId>{
//!     let _ = NodeSearch::search_nodes(view,condition);
//! }
//! ```

/// # 用途
/// 显式保证条件匹配与要求的顺序不依赖身份表示；与方向无关/选择无关是独立保证。
/// 纯属性判断/排序通常适用，含节点/边 ID、源目标身份或按外部 ID 排序的条件不适用。
/// 底层按原 ID 破同分不自动成为按外部 ID 破同分；构造不验证，错误声明可能产生错误结果。
pub struct IdentityIndependent<'q, Q: ?Sized> {
    /// 原条件借用，须覆盖结果使用期，相关属性及条件保持稳定。
    condition: &'q Q,
}
impl<'q, Q: ?Sized> IdentityIndependent<'q, Q> {
    /// # 用途
    /// condition 为身份重命名前后匹配和要求顺序均不变的条件；只借用，不执行、不翻译或复制条件。
    pub fn new(condition: &'q Q) -> Self {
        Self::identity_independent_new_inner(condition)
    }
}
impl<'q, G, NM, EM, Q: ?Sized> NodeSearch<IdentityIndependent<'q, Q>> for MapIds<G, NM, EM>
where
    G: NodeSearch<Q>,
    NM: IdMapping<G::NodeId>,
    EM: IdMapping<G::EdgeId>,
{
    type Error = G::Error;
    type Iter<'a>
        = TranslatedIds<'a, NM, std::iter::Flatten<std::option::IntoIter<G::Iter<'a>>>>
    where
        Self: 'a,
        IdentityIndependent<'q, Q>: 'a;
    /// # 用途
    /// self 为稳定双向身份视图；condition 显式保证原条件在身份重命名前后含义及要求顺序不变。
    /// 原条件交给底层搜索，不重新扫描、不改写条件或重排。
    /// 结果经 TranslatedIds 翻译节点 ID，保留底层顺序/唯一性/错误，现存结果映射缺失或往返违约 panic，不静默过滤。
    /// 不读取额外属性，不缓存结果模型，不改变底层索引选择。
    /// 映射、拓扑及查询相关属性须稳定；不修改图，所有正常执行错误在返回迭代器前报告。
    fn search_nodes<'a>(
        &'a self,
        condition: &'a IdentityIndependent<'q, Q>,
    ) -> Result<Self::Iter<'a>, Self::Error> {
        // 设计已确认：取包装原条件交给底层对应搜索。
        // 底层失败原样保留；成功用稳定节点映射借用包装结果，不预取或二次判定条件。
        self.search_nodes_translated_inner(condition)
    }
}
impl<'q, G, NM, EM, Q: ?Sized> EdgeSearch<IdentityIndependent<'q, Q>> for MapIds<G, NM, EM>
where
    G: EdgeSearch<Q>,
    NM: IdMapping<G::NodeId>,
    EM: IdMapping<G::EdgeId>,
{
    type Error = G::Error;
    type Iter<'a>
        = TranslatedIds<'a, EM, std::iter::Flatten<std::option::IntoIter<G::Iter<'a>>>>
    where
        Self: 'a,
        IdentityIndependent<'q, Q>: 'a;
    /// # 用途
    /// self 为稳定双向身份视图；condition 显式保证原条件在身份重命名前后含义及要求顺序不变。
    /// 原条件交给底层搜索，不重新扫描、不改写条件或重排。
    /// 结果经 TranslatedIds 翻译边 ID，保留底层顺序/唯一性/错误，现存结果映射缺失或往返违约 panic，不静默过滤。
    /// 不读取额外属性，不缓存结果模型，不改变底层索引选择。
    /// 映射、拓扑及查询相关属性须稳定；不修改图，所有正常执行错误在返回迭代器前报告。
    fn search_edges<'a>(
        &'a self,
        condition: &'a IdentityIndependent<'q, Q>,
    ) -> Result<Self::Iter<'a>, Self::Error> {
        // 设计已确认：取包装原条件交给底层对应搜索。
        // 底层失败原样保留；成功用稳定边映射借用包装结果，不预取或二次判定条件。
        self.search_edges_translated_inner(condition)
    }
}
impl<'q, G, NM, EM, Q: ?Sized> AdjacentEdgeSearch<IdentityIndependent<'q, Q>> for MapIds<G, NM, EM>
where
    G: AdjacentEdgeSearch<Q>,
    NM: IdMapping<G::NodeId>,
    EM: IdMapping<G::EdgeId>,
{
    type Error = G::Error;
    type Iter<'a>
        = TranslatedIds<'a, EM, std::iter::Flatten<std::option::IntoIter<G::Iter<'a>>>>
    where
        Self: 'a,
        IdentityIndependent<'q, Q>: 'a;
    /// # 用途
    /// self 为稳定双向身份视图；condition 显式保证原条件在身份重命名前后含义及要求顺序不变。
    /// anchor 为外部节点身份，direction 沿用当前视图方向；无反查为空且不启动底层搜索，命中反查须正向还原，否则 panic。
    /// 结果经 TranslatedIds 翻译边 ID，保留底层顺序/唯一性/错误，现存结果映射缺失或往返违约 panic，不静默过滤。
    /// Both 身份去重及自环一次由底层搜索保证；翻译不改变方向或端点，不读取业务属性。
    /// 映射、拓扑及查询相关属性须稳定；不修改图，所有正常执行错误在返回迭代器前报告。
    fn search_adjacent_edges<'a>(
        &'a self,
        anchor: NM::External,
        direction: EdgeDirection,
        condition: &'a IdentityIndependent<'q, Q>,
    ) -> Result<Self::Iter<'a>, Self::Error> {
        // 设计已确认：同步反查 anchor，未命中构造空翻译流；命中校验往返并把内部 anchor 与原方向交给底层搜索 Future/调用。
        // 底层失败原样保留；成功用稳定边映射借用包装结果，不预取或二次判定条件。
        self.search_adjacent_edges_translated_inner(anchor, direction, condition)
    }
}
impl<'q, G, NM, EM, Q: ?Sized> AsyncNodeSearch<IdentityIndependent<'q, Q>> for MapIds<G, NM, EM>
where
    G: AsyncNodeSearch<Q>,
    NM: IdMapping<G::NodeId> + Sync,
    EM: IdMapping<G::EdgeId> + Sync,
{
    type Error = G::Error;
    type Cursor<'a>
        = AsyncTranslatedIds<'a, NM, G::Cursor<'a>>
    where
        Self: 'a,
        IdentityIndependent<'q, Q>: 'a;
    /// # 用途
    /// self 为稳定双向身份视图；condition 显式保证原条件在身份重命名前后含义及要求顺序不变。
    /// 原条件交给底层搜索，不重新扫描、不改写条件或重排。
    /// 结果经 AsyncTranslatedIds 翻译节点 ID，保留底层顺序/唯一性/错误，现存结果映射缺失或往返违约 panic，不静默过滤。
    /// 不读取额外属性，不缓存结果模型，不改变底层索引选择。
    /// 映射、拓扑及查询相关属性须稳定；不修改图，取消准备不交付游标，恢复推进及资源回收沿用底层。
    fn search_nodes<'a>(
        &'a self,
        condition: &'a IdentityIndependent<'q, Q>,
    ) -> impl std::future::Future<Output = Result<Self::Cursor<'a>, Self::Error>> + Send + 'a {
        // 设计已确认：取包装原条件交给底层对应搜索。
        // 底层失败原样保留；成功用稳定节点映射借用包装结果，不预取或二次判定条件。
        self.async_search_nodes_translated_inner(condition)
    }
}
impl<'q, G, NM, EM, Q: ?Sized> AsyncEdgeSearch<IdentityIndependent<'q, Q>> for MapIds<G, NM, EM>
where
    G: AsyncEdgeSearch<Q>,
    NM: IdMapping<G::NodeId> + Sync,
    EM: IdMapping<G::EdgeId> + Sync,
{
    type Error = G::Error;
    type Cursor<'a>
        = AsyncTranslatedIds<'a, EM, G::Cursor<'a>>
    where
        Self: 'a,
        IdentityIndependent<'q, Q>: 'a;
    /// # 用途
    /// self 为稳定双向身份视图；condition 显式保证原条件在身份重命名前后含义及要求顺序不变。
    /// 原条件交给底层搜索，不重新扫描、不改写条件或重排。
    /// 结果经 AsyncTranslatedIds 翻译边 ID，保留底层顺序/唯一性/错误，现存结果映射缺失或往返违约 panic，不静默过滤。
    /// 不读取额外属性，不缓存结果模型，不改变底层索引选择。
    /// 映射、拓扑及查询相关属性须稳定；不修改图，取消准备不交付游标，恢复推进及资源回收沿用底层。
    fn search_edges<'a>(
        &'a self,
        condition: &'a IdentityIndependent<'q, Q>,
    ) -> impl std::future::Future<Output = Result<Self::Cursor<'a>, Self::Error>> + Send + 'a {
        // 设计已确认：取包装原条件交给底层对应搜索。
        // 底层失败原样保留；成功用稳定边映射借用包装结果，不预取或二次判定条件。
        self.async_search_edges_translated_inner(condition)
    }
}
impl<'q, G, NM, EM, Q: ?Sized> AsyncAdjacentEdgeSearch<IdentityIndependent<'q, Q>>
    for MapIds<G, NM, EM>
where
    G: AsyncAdjacentEdgeSearch<Q>,
    NM: IdMapping<G::NodeId> + Sync,
    EM: IdMapping<G::EdgeId> + Sync,
{
    type Error = G::Error;
    type Cursor<'a>
        = AsyncTranslatedIds<'a, EM, G::Cursor<'a>>
    where
        Self: 'a,
        IdentityIndependent<'q, Q>: 'a;
    /// # 用途
    /// self 为稳定双向身份视图；condition 显式保证原条件在身份重命名前后含义及要求顺序不变。
    /// anchor 为外部节点身份，direction 沿用当前视图方向；无反查为空且不启动底层搜索，命中反查须正向还原，否则 panic。
    /// 结果经 AsyncTranslatedIds 翻译边 ID，保留底层顺序/唯一性/错误，现存结果映射缺失或往返违约 panic，不静默过滤。
    /// Both 身份去重及自环一次由底层搜索保证；翻译不改变方向或端点，不读取业务属性。
    /// 映射、拓扑及查询相关属性须稳定；不修改图，取消准备不交付游标，恢复推进及资源回收沿用底层。
    fn search_adjacent_edges<'a>(
        &'a self,
        anchor: NM::External,
        direction: EdgeDirection,
        condition: &'a IdentityIndependent<'q, Q>,
    ) -> impl std::future::Future<Output = Result<Self::Cursor<'a>, Self::Error>> + Send + 'a {
        // 设计已确认：同步反查 anchor，未命中构造空翻译流；命中校验往返并把内部 anchor 与原方向交给底层搜索 Future/调用。
        // 底层失败原样保留；成功用稳定边映射借用包装结果，不预取或二次判定条件。
        self.async_search_adjacent_edges_translated_inner(anchor, direction, condition)
    }
}

impl<R, N, P> Project<P> for TranslatedNodeRef<R, N>
where
    R: Project<P>,
{
    type Output<'a>
        = R::Output<'a>
    where
        Self: 'a;
    /// # 用途
    /// self 拥有底层引用或 Guard；返回底层 P 投影或 None，借用不得超过 self。
    /// 只投影底层业务表示，不翻译投影中潜在身份字段；外部身份及端点由 NodeRef/EdgeRef 取得。
    /// 不重读图、不重新求值映射、不复制 Guard、不修改数据；panic 沿用底层。
    fn project(&self) -> Option<Self::Output<'_>> {
        self.translated_project_inner::<P>()
    }
}

impl<R, N, E, P> Project<P> for TranslatedEdgeRef<R, N, E>
where
    R: Project<P>,
{
    type Output<'a>
        = R::Output<'a>
    where
        Self: 'a;
    /// # 用途
    /// self 拥有底层引用或 Guard；返回底层 P 投影或 None，借用不得超过 self。
    /// 只投影底层业务表示，不翻译投影中潜在身份字段；外部身份及端点由 NodeRef/EdgeRef 取得。
    /// 不重读图、不重新求值映射、不复制 Guard、不修改数据；panic 沿用底层。
    fn project(&self) -> Option<Self::Output<'_>> {
        self.translated_project_inner::<P>()
    }
}

/// # 用途
/// 翻译异步候选身份，保留原顺序及重复；映射违约 panic，不静默过滤。
pub struct AsyncTranslatedIds<'a, M, R> {
    /// 稳定双向映射，覆盖游标使用期。
    mapping: &'a M,
    /// 唯一候选游标，首错或耗尽后释放，None 永久终止。
    active: Option<R>,
}
impl<M, R> AsyncCursor for AsyncTranslatedIds<'_, M, R>
where
    R: AsyncCursor,
    R::Item: Copy + Eq,
    M: IdMapping<R::Item> + Sync,
{
    type Item = M::External;
    type Error = R::Error;
    /// # 用途
    /// self 为当前身份流；等待候选，同次 poll 正向转换并核对反查，缺失或不一致 panic。
    /// 取消保留底层推进进度，不暂存身份跨挂起点；首错原样交付一次后释放并永久耗尽，None 同样终止。
    /// 不读属性或复制 Guard，不修改图；panic 不保证恢复，Drop 与远端回收沿用底层。
    fn next(
        &mut self,
    ) -> impl std::future::Future<Output = Result<Option<Self::Item>, Self::Error>> + Send {
        // 设计已确认：active 为空返回 None；等待 next；Some 同次 poll 翻译并校验反查；Err/None 移除 active 后交付。
        self.async_translated_next_inner()
    }
}
impl<G, NM, EM> AsyncNodeIds for MapIds<G, NM, EM>
where
    G: AsyncNodeIds,
    NM: IdMapping<G::NodeId> + Sync,
    EM: IdMapping<G::EdgeId> + Sync,
{
    type Error = G::Error;
    type Cursor<'a>
        = AsyncTranslatedIds<'a, NM, G::Cursor<'a>>
    where
        Self: 'a;
    /// # 用途
    /// self 为稳定双向身份视图；枚举底层全部可见身份，保持原顺序及唯一性。
    /// 不读属性，候选经 AsyncTranslatedIds::next 翻译；底层创建/推进错误原样保留，不要求映射 Clone 或 static。
    /// 映射及拓扑须稳定；取消创建不交付游标，本地资源释放及远端回收沿用底层，不修改图。
    fn node_ids(
        &self,
    ) -> impl std::future::Future<Output = Result<Self::Cursor<'_>, Self::Error>> + Send {
        // 设计已确认：取得底层全图创建 Future。
        // 等待创建后用本视图映射借用和 Some(cursor) 构造翻译游标；错误原样传播，不预取候选。
        self.async_ids_node_ids_inner()
    }
}
impl<G, NM, EM> AsyncEdgeIds for MapIds<G, NM, EM>
where
    G: AsyncEdgeIds,
    NM: IdMapping<G::NodeId> + Sync,
    EM: IdMapping<G::EdgeId> + Sync,
{
    type Error = G::Error;
    type Cursor<'a>
        = AsyncTranslatedIds<'a, EM, G::Cursor<'a>>
    where
        Self: 'a;
    /// # 用途
    /// self 为稳定双向身份视图；枚举底层全部可见身份，保持原顺序及唯一性。
    /// 不读属性，候选经 AsyncTranslatedIds::next 翻译；底层创建/推进错误原样保留，不要求映射 Clone 或 static。
    /// 映射及拓扑须稳定；取消创建不交付游标，本地资源释放及远端回收沿用底层，不修改图。
    fn edge_ids(
        &self,
    ) -> impl std::future::Future<Output = Result<Self::Cursor<'_>, Self::Error>> + Send {
        // 设计已确认：取得底层全图创建 Future。
        // 等待创建后用本视图映射借用和 Some(cursor) 构造翻译游标；错误原样传播，不预取候选。
        self.async_ids_edge_ids_inner()
    }
}
impl<G, NM, EM> AsyncOutEdges for MapIds<G, NM, EM>
where
    G: AsyncOutEdges,
    NM: IdMapping<G::NodeId> + Sync,
    EM: IdMapping<G::EdgeId> + Sync,
{
    type Error = G::Error;
    type Cursor<'a>
        = AsyncTranslatedIds<'a, EM, G::Cursor<'a>>
    where
        Self: 'a;
    /// # 用途
    /// self 为稳定双向身份视图；node 是外部锚点，反查失败返回空游标且不启动底层请求；反查命中校验正向还原，违约 panic。
    /// 不读属性，候选经 AsyncTranslatedIds::next 翻译；底层创建/推进错误原样保留，不要求映射 Clone 或 static。
    /// 映射及拓扑须稳定；取消创建不交付游标，本地资源释放及远端回收沿用底层，不修改图。
    fn out_edges(
        &self,
        node: Self::NodeId,
    ) -> impl std::future::Future<Output = Result<Self::Cursor<'_>, Self::Error>> + Send {
        // 设计已确认：同步反查外部锚点并检查往返；无反查立即空游标，否则把内部锚点交给底层创建 Future。
        // 等待创建后用本视图映射借用和 Some(cursor) 构造翻译游标；错误原样传播，不预取候选。
        self.async_ids_out_edges_inner(node)
    }
}
impl<G, NM, EM> AsyncInEdges for MapIds<G, NM, EM>
where
    G: AsyncInEdges,
    NM: IdMapping<G::NodeId> + Sync,
    EM: IdMapping<G::EdgeId> + Sync,
{
    type Error = G::Error;
    type Cursor<'a>
        = AsyncTranslatedIds<'a, EM, G::Cursor<'a>>
    where
        Self: 'a;
    /// # 用途
    /// self 为稳定双向身份视图；node 是外部锚点，反查失败返回空游标且不启动底层请求；反查命中校验正向还原，违约 panic。
    /// 不读属性，候选经 AsyncTranslatedIds::next 翻译；底层创建/推进错误原样保留，不要求映射 Clone 或 static。
    /// 映射及拓扑须稳定；取消创建不交付游标，本地资源释放及远端回收沿用底层，不修改图。
    fn in_edges(
        &self,
        node: Self::NodeId,
    ) -> impl std::future::Future<Output = Result<Self::Cursor<'_>, Self::Error>> + Send {
        // 设计已确认：同步反查外部锚点并检查往返；无反查立即空游标，否则把内部锚点交给底层创建 Future。
        // 等待创建后用本视图映射借用和 Some(cursor) 构造翻译游标；错误原样传播，不预取候选。
        self.async_ids_in_edges_inner(node)
    }
}
impl<G, NM, EM> AsyncNodePresence for MapIds<G, NM, EM>
where
    G: AsyncNodePresence,
    NM: IdMapping<G::NodeId> + Sync,
    EM: IdMapping<G::EdgeId> + Sync,
    NM::External: Send,
{
    type Error = G::Error;
    /// # 用途
    /// self 为稳定身份映射视图；id 是外部节点身份；反查缺失不启动后端请求，返回 false。
    /// 后端缺失同样返回 false，Err 原样保留；存在时正向必须还原请求身份，否则 panic，不静默隐藏。
    /// 节点身份按请求翻译，不读取边映射。
    /// 不读取业务属性。
    /// 映射及读取相关数据须稳定；不修改图，取消不交付结果，本地资源释放及远端回收沿用底层。
    fn contains_node(
        &self,
        id: NM::External,
    ) -> impl std::future::Future<Output = Result<bool, Self::Error>> + Send {
        // 设计已确认：同步反查 id，无反查返回缺失；命中把内部身份交给底层 Future，不在 Future 中保存内部请求身份。
        // 等待后 Err 原样保留，缺失返回；存在校验正向请求及成功元数据往返，访问对象包装拥有原 Guard。
        self.async_ids_contains_node_inner(id)
    }
}
impl<G, NM, EM> AsyncNodeAccess for MapIds<G, NM, EM>
where
    G: AsyncNodeAccess,
    NM: IdMapping<G::NodeId> + Sync,
    EM: IdMapping<G::EdgeId> + Sync,
    NM::External: Send,
{
    type Error = G::Error;
    type Node = G::Node;
    type NodeRef<'a>
        = TranslatedNodeRef<G::NodeRef<'a>, NM::External>
    where
        Self: 'a;
    /// # 用途
    /// self 为稳定身份映射视图；id 是外部节点身份；反查缺失不启动后端请求，返回 None。
    /// 后端缺失同样返回 None，Err 原样保留；存在时正向必须还原请求身份，否则 panic，不静默隐藏。
    /// 节点身份按请求翻译，不读取边映射。
    /// 复用 TranslatedNodeRef/TranslatedEdgeRef 拥有原对象，不复制模型或 Guard，不延长属性借用。
    /// 映射及读取相关数据须稳定；不修改图，取消不交付结果，本地资源释放及远端回收沿用底层。
    fn node(
        &self,
        id: NM::External,
    ) -> impl std::future::Future<Output = Result<Option<Self::NodeRef<'_>>, Self::Error>> + Send
    {
        // 设计已确认：同步反查 id，无反查返回缺失；命中把内部身份交给底层 Future，不在 Future 中保存内部请求身份。
        // 等待后 Err 原样保留，缺失返回；存在校验正向请求及成功元数据往返，访问对象包装拥有原 Guard。
        self.async_ids_node_inner(id)
    }
}
impl<G, NM, EM> AsyncEdgeAccess for MapIds<G, NM, EM>
where
    G: AsyncEdgeAccess,
    NM: IdMapping<G::NodeId> + Sync,
    EM: IdMapping<G::EdgeId> + Sync,
    NM::External: Send,
    EM::External: Send,
{
    type Error = G::Error;
    type Edge = G::Edge;
    type EdgeRef<'a>
        = TranslatedEdgeRef<G::EdgeRef<'a>, NM::External, EM::External>
    where
        Self: 'a;
    /// # 用途
    /// self 为稳定身份映射视图；id 是外部边身份；反查缺失不启动后端请求，返回 None。
    /// 后端缺失同样返回 None，Err 原样保留；存在时正向必须还原请求身份，否则 panic，不静默隐藏。
    /// 成功端点按当前底层方向转换为外部节点并校验往返；不另读端点。
    /// 复用 TranslatedNodeRef/TranslatedEdgeRef 拥有原对象，不复制模型或 Guard，不延长属性借用。
    /// 映射及读取相关数据须稳定；不修改图，取消不交付结果，本地资源释放及远端回收沿用底层。
    fn edge(
        &self,
        id: EM::External,
    ) -> impl std::future::Future<Output = Result<Option<Self::EdgeRef<'_>>, Self::Error>> + Send
    {
        // 设计已确认：同步反查 id，无反查返回缺失；命中把内部身份交给底层 Future，不在 Future 中保存内部请求身份。
        // 等待后 Err 原样保留，缺失返回；存在校验正向请求及成功元数据往返，访问对象包装拥有原 Guard。
        self.async_ids_edge_inner(id)
    }
}
impl<G, NM, EM> AsyncEdgeEndpoints for MapIds<G, NM, EM>
where
    G: AsyncEdgeEndpoints,
    NM: IdMapping<G::NodeId> + Sync,
    EM: IdMapping<G::EdgeId> + Sync,
    EM::External: Send,
{
    type Error = G::Error;
    /// # 用途
    /// self 为稳定身份映射视图；id 是外部边身份；反查缺失不启动后端请求，返回 None。
    /// 后端缺失同样返回 None，Err 原样保留；存在时正向必须还原请求身份，否则 panic，不静默隐藏。
    /// 成功端点按当前底层方向转换为外部节点并校验往返；不另读端点。
    /// 不读取业务属性。
    /// 映射及读取相关数据须稳定；不修改图，取消不交付结果，本地资源释放及远端回收沿用底层。
    fn endpoints(
        &self,
        id: EM::External,
    ) -> impl std::future::Future<Output = Result<Option<(Self::NodeId, Self::NodeId)>, Self::Error>>
           + Send {
        // 设计已确认：同步反查 id，无反查返回缺失；命中把内部身份交给底层 Future，不在 Future 中保存内部请求身份。
        // 等待后 Err 原样保留，缺失返回；存在校验正向请求及成功元数据往返，访问对象包装拥有原 Guard。
        self.async_ids_endpoints_inner(id)
    }
}
#[path = "map_ids_inner.rs"]
mod map_ids_inner;
use crate::*;
impl<G: NodePresence, NM: IdMapping<G::NodeId>, EM: IdMapping<G::EdgeId>> NodePresence
    for MapIds<G, NM, EM>
{
    /// # 用途
    /// self 为稳定双向身份视图，id 为外部节点身份；无反查或源节点不存在返回 false。
    /// 源节点存在时正向转换必须还原 id，否则按既有映射契约 panic，不静默隐藏元素。
    /// 不读取业务数据、不求值边映射、不修改图，映射与拓扑须在查询期间稳定。
    fn contains_node(&self, id: Self::NodeId) -> bool {
        // 设计已确认：外部 id 反查，None 返回 false；源图不存在返回 false。
        // 存在时正向转换须为 Some(id)，否则 panic；合法往返返回 true。
        self.inner_contains_node(id)
    }
}
use std::hash::Hash;

/// 身份的稳定双向表示；映射须覆盖当前可见元素，且在其上为双射。
/// 对成功转换的身份必须满足正反往返一致；无对应身份返回 None。
/// 遍历期间映射与底层身份不得改变，不保证在底层删除或复用后继续有效。
pub trait IdMapping<I> {
    /// 对外身份，须满足 GraphBase 的身份约束。
    type External: Copy + Eq + Hash;
    /// id：内部身份；有对应表示则返回外部身份，无对应关系 None，不修改状态。
    fn to_external(&self, id: I) -> Option<Self::External>;
    /// id：外部身份；有对应表示则返回内部身份，无对应关系 None，不修改状态。
    fn to_internal(&self, id: Self::External) -> Option<I>;
}

/// 拥有底层图和两类映射，拓扑不变，所有对外身份与端点均翻译。
/// 构造不穷举验证；完备性与单射由调用方和映射实现保证。
/// 已存在元素无法转换时必须 panic，不得静默跳过造成隐式子图。
/// 不自动转发写入、GraphVersion 或 GraphSnapshot；Search 仅接受显式 IdentityIndependent 条件。
pub struct MapIds<G, NM, EM> {
    /// 底层图、图引用或上一层适配器。
    _graph: G,
    /// 节点双向映射，覆盖全部当前可见节点。
    _nodes: NM,
    /// 边双向映射，覆盖全部当前可见边。
    _edges: EM,
}
impl<G, NM, EM> MapIds<G, NM, EM> {
    /// graph、nodes、edges：转移底层及映射所有权，不复制图或生成身份。
    /// 调用方保证映射覆盖全部可见元素且为双射；构造本身不验证，不读图。
    pub fn new(graph: G, nodes: NM, edges: EM) -> Self {
        Self::inner_new(graph, nodes, edges)
    }
}
impl<G: GraphBase, NM: IdMapping<G::NodeId>, EM: IdMapping<G::EdgeId>> GraphBase
    for MapIds<G, NM, EM>
{
    type NodeId = NM::External;
    type EdgeId = EM::External;
}
/// 翻译身份的惰性迭代器，顺序和重复计数保持不变。
/// 迭代要求内部候选为 Copy + Eq，以在输出前核验正反往返回到原身份。
pub struct TranslatedIds<'a, M, I> {
    /// 当前稳定映射的借用。
    _mapping: &'a M,
    /// 底层已存在身份的候选状态。
    _iter: I,
}
impl<I: Iterator, M: IdMapping<I::Item>> Iterator for TranslatedIds<'_, M, I>
where
    I::Item: Copy + Eq,
{
    type Item = M::External;
    /// 返回翻译后的下一身份或 None；映射缺失或反查不等于原候选为契约违例，panic，不跳过元素。
    fn next(&mut self) -> Option<Self::Item> {
        // 设计已确认：底层 next -> None 则结束；Some 必须成功翻译且反查等于原候选，否则 panic。
        self.inner_next()
    }
}
/// 翻译后的节点引用，拥有底层引用或 Guard，不复制权重。
pub struct TranslatedNodeRef<R, N> {
    /// 底层引用的唯一所有者，数据借用不超过它的生命周期。
    _reference: R,
    /// 已验证转换的外部节点身份。
    _id: N,
}
/// 翻译后的边引用，方向沿用当前底层视图。
pub struct TranslatedEdgeRef<R, N, E> {
    /// 底层边引用或 Guard 的所有者。
    _reference: R,
    /// 外部边身份。
    _id: E,
    /// 外部源节点身份。
    _source: N,
    /// 外部目标节点身份。
    _target: N,
}
/// 不借用图的翻译访问集合，拥有底层标记和等价映射副本。
/// 副本须与创建时映射完全等价且稳定，不能因 Clone 后共享可变状态改变映射。
pub struct TranslatedVisitMap<I, M, V> {
    /// 对节点身份的稳定映射副本。
    _mapping: M,
    /// 内部身份类型标记，不拥有或分配节点。
    _identity: std::marker::PhantomData<fn(I)>,
    /// 底层图创建的全新空标记集合。
    _visited: V,
}

impl<R: NodeRef, N: Copy> NodeRef for TranslatedNodeRef<R, N> {
    type NodeId = N;

    type Weight = R::Weight;
    /// 返回已翻译的身份/端点或底层权重借用，不修改状态、不延长 Guard 生命周期。
    fn id(&self) -> N {
        self.inner_id()
    }
    /// 返回已翻译的身份/端点或底层权重借用，不修改状态、不延长 Guard 生命周期。
    fn weight(&self) -> &R::Weight {
        self.inner_weight()
    }
}

impl<R: EdgeRef, N: Copy, E: Copy> EdgeRef for TranslatedEdgeRef<R, N, E> {
    type NodeId = N;
    type EdgeId = E;
    type Weight = R::Weight;
    /// 返回已翻译的身份/端点或底层权重借用，不修改状态、不延长 Guard 生命周期。
    fn id(&self) -> E {
        self.inner_id()
    }
    /// 返回已翻译的身份/端点或底层权重借用，不修改状态、不延长 Guard 生命周期。
    fn source(&self) -> N {
        self.inner_source()
    }
    /// 返回已翻译的身份/端点或底层权重借用，不修改状态、不延长 Guard 生命周期。
    fn target(&self) -> N {
        self.inner_target()
    }
    /// 返回已翻译的身份/端点或底层权重借用，不修改状态、不延长 Guard 生命周期。
    fn weight(&self) -> &R::Weight {
        self.inner_weight()
    }
}

impl<G: NodeIds, NM: IdMapping<G::NodeId>, EM: IdMapping<G::EdgeId>> NodeIds for MapIds<G, NM, EM> {
    type NodeIds<'a>
        = TranslatedIds<'a, NM, std::iter::Flatten<std::option::IntoIter<G::NodeIds<'a>>>>
    where
        Self: 'a;
    /// 保留底层顺序，已有身份映射缺失或正反往返不一致时 panic。
    fn node_ids(&self) -> Self::NodeIds<'_> {
        // 设计已确认：底层 node_ids 候选交给 TranslatedIds::next，使用节点映射翻译。
        self.inner_node_ids()
    }
}

impl<G: EdgeIds, NM: IdMapping<G::NodeId>, EM: IdMapping<G::EdgeId>> EdgeIds for MapIds<G, NM, EM> {
    type EdgeIds<'a>
        = TranslatedIds<'a, EM, std::iter::Flatten<std::option::IntoIter<G::EdgeIds<'a>>>>
    where
        Self: 'a;
    /// 保留底层顺序，已有身份映射缺失或正反往返不一致时 panic。
    fn edge_ids(&self) -> Self::EdgeIds<'_> {
        // 设计已确认：底层 edge_ids 候选交给 TranslatedIds::next，使用边映射翻译。
        self.inner_edge_ids()
    }
}

impl<G: OutNeighbors, NM: IdMapping<G::NodeId>, EM: IdMapping<G::EdgeId>> OutNeighbors
    for MapIds<G, NM, EM>
{
    type OutNeighbors<'a>
        = TranslatedIds<'a, NM, std::iter::Flatten<std::option::IntoIter<G::OutNeighbors<'a>>>>
    where
        Self: 'a;
    /// node：外部起点，反查未命中为空，底层不存在也为空；保留底层顺序，已有身份映射缺失或正反往返不一致时 panic。
    fn out_neighbors(&self, node: Self::NodeId) -> Self::OutNeighbors<'_> {
        // 设计已确认：用节点映射反查起点并校验往返；无反查则返回空迭代器。
        // 候选取底层 out_neighbors(内部起点)，沿当前视图出邻居方向；
        // 候选交给 TranslatedIds::next，使用节点映射翻译。
        self.inner_out_neighbors(node)
    }
}

impl<G: InNeighbors, NM: IdMapping<G::NodeId>, EM: IdMapping<G::EdgeId>> InNeighbors
    for MapIds<G, NM, EM>
{
    type InNeighbors<'a>
        = TranslatedIds<'a, NM, std::iter::Flatten<std::option::IntoIter<G::InNeighbors<'a>>>>
    where
        Self: 'a;
    /// node：外部起点，反查未命中为空，底层不存在也为空；保留底层顺序，已有身份映射缺失或正反往返不一致时 panic。
    fn in_neighbors(&self, node: Self::NodeId) -> Self::InNeighbors<'_> {
        // 设计已确认：复用 MapIds::out_neighbors 的关联查询主体；
        // 差异为候选取底层 in_neighbors(内部起点)，沿当前视图入邻居方向，
        // 使用节点映射翻译候选。
        self.inner_in_neighbors(node)
    }
}

impl<G: OutEdges, NM: IdMapping<G::NodeId>, EM: IdMapping<G::EdgeId>> OutEdges
    for MapIds<G, NM, EM>
{
    type OutEdges<'a>
        = TranslatedIds<'a, EM, std::iter::Flatten<std::option::IntoIter<G::OutEdges<'a>>>>
    where
        Self: 'a;
    /// node：外部起点，反查未命中为空，底层不存在也为空；保留底层顺序，已有身份映射缺失或正反往返不一致时 panic。
    fn out_edges(&self, node: Self::NodeId) -> Self::OutEdges<'_> {
        // 设计已确认：复用 MapIds::out_neighbors 的关联查询主体；
        // 差异为候选取底层 out_edges(内部起点)，沿当前视图出边方向，
        // 使用边映射翻译候选。
        self.inner_out_edges(node)
    }
}

impl<G: InEdges, NM: IdMapping<G::NodeId>, EM: IdMapping<G::EdgeId>> InEdges for MapIds<G, NM, EM> {
    type InEdges<'a>
        = TranslatedIds<'a, EM, std::iter::Flatten<std::option::IntoIter<G::InEdges<'a>>>>
    where
        Self: 'a;
    /// node：外部起点，反查未命中为空，底层不存在也为空；保留底层顺序，已有身份映射缺失或正反往返不一致时 panic。
    fn in_edges(&self, node: Self::NodeId) -> Self::InEdges<'_> {
        // 设计已确认：复用 MapIds::out_neighbors 的关联查询主体；
        // 差异为候选取底层 in_edges(内部起点)，沿当前视图入边方向，
        // 使用边映射翻译候选。
        self.inner_in_edges(node)
    }
}

impl<G: NodeAccess, NM: IdMapping<G::NodeId>, EM: IdMapping<G::EdgeId>> NodeAccess
    for MapIds<G, NM, EM>
{
    type Node = G::Node;
    type NodeRef<'a>
        = TranslatedNodeRef<G::NodeRef<'a>, NM::External>
    where
        Self: 'a;
    /// id：外部身份；无反查或底层不存在 None，否则拥有底层引用并翻译身份。
    /// 已有元素正反转换不一致或缺失为契约违例，panic；异常路径由 RAII 释放 Guard。
    fn node(&self, id: Self::NodeId) -> Option<Self::NodeRef<'_>> {
        // 设计已确认：节点映射反查 id，无反查返回 None；底层 node 不存在也返回 None。
        // 已有节点校验正反往返并转换引用身份；缺失或不一致则 panic，由 RAII 释放 Guard。
        // 成功时 TranslatedNodeRef 拥有底层引用或 Guard，不复制 weight。
        self.inner_node(id)
    }
}

impl<G: EdgeAccess, NM: IdMapping<G::NodeId>, EM: IdMapping<G::EdgeId>> EdgeAccess
    for MapIds<G, NM, EM>
{
    type Edge = G::Edge;
    type EdgeRef<'a>
        = TranslatedEdgeRef<G::EdgeRef<'a>, NM::External, EM::External>
    where
        Self: 'a;
    /// id：外部身份；无反查或底层不存在 None，否则拥有底层引用并翻译身份与双端点。
    /// 已有元素正反转换不一致或缺失为契约违例，panic；异常路径由 RAII 释放 Guard。
    fn edge(&self, id: Self::EdgeId) -> Option<Self::EdgeRef<'_>> {
        // 设计已确认：复用 MapIds::node 的反查、底层访问、往返校验及 Guard 所有权流程；
        // 差异为用边映射访问 edge，翻译边 ID，并用节点映射转换当前方向双端点，
        // 返回 TranslatedEdgeRef；任一已有元数据转换违约仍 panic，不复制 weight。
        self.inner_edge(id)
    }
}

impl<G: EdgeEndpoints, NM: IdMapping<G::NodeId>, EM: IdMapping<G::EdgeId>> EdgeEndpoints
    for MapIds<G, NM, EM>
{
    /// edge：外部边身份；用边映射反查后读取底层当前方向端点，再翻译为外部节点身份。
    /// 无反查或底层边不存在返回 None；已有元素映射缺失或往返违约 panic，不修改图。
    fn endpoints(&self, edge: Self::EdgeId) -> Option<(Self::NodeId, Self::NodeId)> {
        self.inner_endpoints(edge)
    }
}

impl<G: NodeIndexable, NM: IdMapping<G::NodeId>, EM: IdMapping<G::EdgeId>> NodeIndexable
    for MapIds<G, NM, EM>
{
    /// 返回底层节点槽位索引的排他上界，保留位置与空洞，不修改图。
    fn node_bound(&self) -> usize {
        self.inner_node_bound()
    }
    /// node：有效外部节点身份，不是索引位置；反查内部节点后返回其底层槽位索引。
    /// 调用方须保证节点有效；无反查或映射违约可 panic，不修改图。
    fn to_index(&self, node: Self::NodeId) -> usize {
        self.inner_to_index(node)
    }
    /// index：底层槽位索引位置，不是节点身份；命中后返回翻译的外部节点 ID。
    /// 空洞或越界返回 None；已有节点映射缺失或往返违约 panic，不修改图。
    fn node_at_index(&self, index: usize) -> Option<Self::NodeId> {
        self.inner_node_at_index(index)
    }
}

impl<G: DenseNodeIndex, NM: IdMapping<G::NodeId>, EM: IdMapping<G::EdgeId>> DenseNodeIndex
    for MapIds<G, NM, EM>
{
    /// 返回底层当前可见节点数量，也是稠密位置的排他上界，不修改图。
    fn node_count(&self) -> usize {
        self.inner_node_count()
    }
    /// id：外部节点身份，不是稠密位置；反查内部节点后返回其底层稠密位置。
    /// 无反查或底层节点无效返回 None；已有节点映射违约 panic，不修改图。
    fn to_dense(&self, id: Self::NodeId) -> Option<usize> {
        self.inner_to_dense(id)
    }
    /// index：底层稠密位置，不是节点身份；命中后返回翻译的外部节点 ID。
    /// 越界返回 None；已有节点映射缺失或往返违约 panic，不修改图。
    fn node_at_dense(&self, index: usize) -> Option<Self::NodeId> {
        self.inner_node_at_dense(index)
    }
}

impl<G: Visitable, NM: IdMapping<G::NodeId> + Clone, EM: IdMapping<G::EdgeId>> Visitable
    for MapIds<G, NM, EM>
{
    type Map = TranslatedVisitMap<G::NodeId, NM, G::Map>;
    /// 返回翻译集合；仅此能力要求 NM: Clone，普通读取不要求 Clone。
    /// 映射副本须语义等价，集合不借用图且初始为空；不得在遍历期间修改映射。
    fn visit_map(&self) -> Self::Map {
        self.inner_visit_map()
    }
}
impl<I: Copy, M: IdMapping<I>, V: VisitMap<I>> VisitMap<M::External>
    for TranslatedVisitMap<I, M, V>
{
    /// node：当前视图有效外部节点。翻译后标记，首次 true；无法反查或往返违约 panic。
    fn visit(&mut self, node: M::External) -> bool {
        self.inner_visit(node)
    }
    /// node：当前视图有效外部节点。翻译后查询；无法反查或往返违约 panic。
    fn is_visited(&self, node: M::External) -> bool {
        self.inner_is_visited(node)
    }
}
