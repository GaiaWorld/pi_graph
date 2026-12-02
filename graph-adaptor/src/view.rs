//! 可拥有底层图、图引用或前一适配器的只读视图，不复制节点或边。
#[path = "view_inner.rs"]
mod view_inner;
use crate::*;
impl<G, F> AsyncNodeIds for EdgeFiltered<G, F>
where
    G: AsyncNodeIds,
    F: Fn(G::EdgeId) -> bool + Sync,
{
    type Error = G::Error;
    type Cursor<'a>
        = G::Cursor<'a>
    where
        Self: 'a;
    /// # 用途
    /// self 为稳定边过滤视图；全部节点及孤立节点保持不变，不调用边谓词。
    /// 错误原样传播，不读属性、不物化结果；取消创建遵循底层，游标推进保留在途进度。
    fn node_ids(
        &self,
    ) -> impl std::future::Future<Output = Result<Self::Cursor<'_>, Self::Error>> + Send {
        self.filtered_async_node_ids_inner()
    }
}
impl<G, F> AsyncEdgeIds for EdgeFiltered<G, F>
where
    G: AsyncEdgeIds,
    F: Fn(G::EdgeId) -> bool + Sync,
    G::EdgeId: Send,
{
    type Error = G::Error;
    type Cursor<'a>
        = crate::AsyncFilteredEdges<'a, G::Cursor<'a>, F>
    where
        Self: 'a;
    /// # 用途
    /// self 为稳定边过滤视图；底层边游标按稳定谓词过滤，保持方向、顺序及不同身份平行边。
    /// 错误原样传播，不读属性、不物化结果；取消创建遵循底层，游标推进保留在途进度。
    fn edge_ids(
        &self,
    ) -> impl std::future::Future<Output = Result<Self::Cursor<'_>, Self::Error>> + Send {
        self.filtered_async_edge_ids_inner()
    }
}
impl<G, F> AsyncOutEdges for EdgeFiltered<G, F>
where
    G: AsyncOutEdges,
    F: Fn(G::EdgeId) -> bool + Sync,
    G::EdgeId: Send,
{
    type Error = G::Error;
    type Cursor<'a>
        = crate::AsyncFilteredEdges<'a, G::Cursor<'a>, F>
    where
        Self: 'a;
    /// # 用途
    /// self 为稳定边过滤视图；node 为原节点身份，缺失返回空游标；底层边游标按稳定谓词过滤，保持方向、顺序及不同身份平行边。
    /// 错误原样传播，不读属性、不物化结果；取消创建遵循底层，游标推进保留在途进度。
    fn out_edges(
        &self,
        node: Self::NodeId,
    ) -> impl std::future::Future<Output = Result<Self::Cursor<'_>, Self::Error>> + Send {
        self.filtered_async_out_edges_inner(node)
    }
}
impl<G, F> AsyncInEdges for EdgeFiltered<G, F>
where
    G: AsyncInEdges,
    F: Fn(G::EdgeId) -> bool + Sync,
    G::EdgeId: Send,
{
    type Error = G::Error;
    type Cursor<'a>
        = crate::AsyncFilteredEdges<'a, G::Cursor<'a>, F>
    where
        Self: 'a;
    /// # 用途
    /// self 为稳定边过滤视图；node 为原节点身份，缺失返回空游标；底层边游标按稳定谓词过滤，保持方向、顺序及不同身份平行边。
    /// 错误原样传播，不读属性、不物化结果；取消创建遵循底层，游标推进保留在途进度。
    fn in_edges(
        &self,
        node: Self::NodeId,
    ) -> impl std::future::Future<Output = Result<Self::Cursor<'_>, Self::Error>> + Send {
        self.filtered_async_in_edges_inner(node)
    }
}
impl<G, F> AsyncNodePresence for EdgeFiltered<G, F>
where
    G: AsyncNodePresence,
    F: Fn(G::EdgeId) -> bool + Sync,
{
    type Error = G::Error;
    /// # 用途
    /// self 为稳定边过滤视图，id 为原节点身份；原样保留节点存在性或访问对象，不调用边谓词。
    /// 错误原样传播，不修改图、不克隆对象；取消及访问资源共存限制沿用底层，选择须稳定。
    fn contains_node(
        &self,
        id: Self::NodeId,
    ) -> impl std::future::Future<Output = Result<bool, Self::Error>> + Send {
        self.filtered_async_contains_node_inner(id)
    }
}
impl<G, F> AsyncEdgeEndpoints for EdgeFiltered<G, F>
where
    G: AsyncEdgeEndpoints,
    F: Fn(G::EdgeId) -> bool + Sync,
{
    type Error = G::Error;
    /// # 用途
    /// self 为稳定边过滤视图，id 为原边身份；先判断边谓词，拒绝立即 None 且不读取底层；通过再读取，缺失仍 None。
    /// 错误原样传播，不修改图、不克隆对象；取消及访问资源共存限制沿用底层，选择须稳定。
    fn endpoints(
        &self,
        id: Self::EdgeId,
    ) -> impl std::future::Future<Output = Result<Option<(G::NodeId, G::NodeId)>, Self::Error>> + Send
    {
        self.filtered_async_endpoints_inner(id)
    }
}
impl<G, F> AsyncNodeAccess for EdgeFiltered<G, F>
where
    G: AsyncNodeAccess,
    F: Fn(G::EdgeId) -> bool + Sync,
{
    type Error = G::Error;
    type Node = G::Node;
    type NodeRef<'a>
        = G::NodeRef<'a>
    where
        Self: 'a;
    /// # 用途
    /// self 为稳定边过滤视图，id 为原节点身份；原样保留节点存在性或访问对象，不调用边谓词。
    /// 错误原样传播，不修改图、不克隆对象；取消及访问资源共存限制沿用底层，选择须稳定。
    fn node(
        &self,
        id: Self::NodeId,
    ) -> impl std::future::Future<Output = Result<Option<G::NodeRef<'_>>, Self::Error>> + Send {
        self.filtered_async_node_inner(id)
    }
}
impl<G, F> AsyncEdgeAccess for EdgeFiltered<G, F>
where
    G: AsyncEdgeAccess,
    F: Fn(G::EdgeId) -> bool + Sync,
{
    type Error = G::Error;
    type Edge = G::Edge;
    type EdgeRef<'a>
        = G::EdgeRef<'a>
    where
        Self: 'a;
    /// # 用途
    /// self 为稳定边过滤视图，id 为原边身份；先判断边谓词，拒绝立即 None 且不读取底层；通过再读取，缺失仍 None。
    /// 错误原样传播，不修改图、不克隆对象；取消及访问资源共存限制沿用底层，选择须稳定。
    fn edge(
        &self,
        id: Self::EdgeId,
    ) -> impl std::future::Future<Output = Result<Option<G::EdgeRef<'_>>, Self::Error>> + Send {
        self.filtered_async_edge_inner(id)
    }
}

impl<G: AsyncNodeAccess> AsyncNodeAccess for Reversed<G> {
    type Node = G::Node;
    type Error = G::Error;
    type NodeRef<'a>
        = G::NodeRef<'a>
    where
        Self: 'a;
    /// # 用途
    /// self 为固定反向视图，id 为原节点身份；返回原节点访问对象，不改变身份或属性。
    /// 缺失仍 None，错误原样传播；取消及 Guard 共存限制沿用底层，不修改图。
    fn node(
        &self,
        id: Self::NodeId,
    ) -> impl std::future::Future<Output = Result<Option<Self::NodeRef<'_>>, Self::Error>> + Send
    {
        self.async_node_inner(id)
    }
}
impl<G: AsyncEdgeAccess> AsyncEdgeAccess for Reversed<G> {
    type Edge = G::Edge;
    type Error = G::Error;
    type EdgeRef<'a>
        = ReversedEdgeRef<G::EdgeRef<'a>>
    where
        Self: 'a;
    /// # 用途
    /// self 为固定反向视图，id 为原边身份；成功访问对象保留身份和权重，源目标交换。
    /// 缺失仍 None，错误原样传播；只包装对象不复制 Guard，取消及共存限制沿用底层。
    fn edge(
        &self,
        id: Self::EdgeId,
    ) -> impl std::future::Future<Output = Result<Option<Self::EdgeRef<'_>>, Self::Error>> + Send
    {
        // 设计已确认：同步阶段启动底层 edge；等待后将 Some 包装 ReversedEdgeRef，None/Err 保持。
        self.async_edge_inner(id)
    }
}
impl<G: AsyncNodeIds> AsyncNodeIds for Reversed<G> {
    type Error = G::Error;
    type Cursor<'a>
        = G::Cursor<'a>
    where
        Self: 'a;
    /// # 用途
    /// self 为反向稳定视图；身份集合和枚举顺序保持不变，每身份一次。
    /// 创建与推进错误原样传播，取消资源规则沿用底层，不读取属性、不物化结果。
    fn node_ids(
        &self,
    ) -> impl std::future::Future<Output = Result<Self::Cursor<'_>, Self::Error>> + Send {
        self.async_node_ids_inner()
    }
}
impl<G: AsyncEdgeIds> AsyncEdgeIds for Reversed<G> {
    type Error = G::Error;
    type Cursor<'a>
        = G::Cursor<'a>
    where
        Self: 'a;
    /// # 用途
    /// self 为反向稳定视图；身份集合和枚举顺序保持不变，每身份一次。
    /// 创建与推进错误原样传播，取消资源规则沿用底层，不读取属性、不物化结果。
    fn edge_ids(
        &self,
    ) -> impl std::future::Future<Output = Result<Self::Cursor<'_>, Self::Error>> + Send {
        self.async_edge_ids_inner()
    }
}
impl<G: AsyncInEdges> AsyncOutEdges for Reversed<G> {
    type Error = G::Error;
    type Cursor<'a>
        = G::Cursor<'a>
    where
        Self: 'a;
    /// # 用途
    /// self 为反向稳定视图；node 为原身份，缺失返回空游标；入出边互换，游标顺序沿用对应底层方向。
    /// 创建与推进错误原样传播，取消资源规则沿用底层，不读取属性、不物化结果。
    fn out_edges(
        &self,
        node: Self::NodeId,
    ) -> impl std::future::Future<Output = Result<Self::Cursor<'_>, Self::Error>> + Send {
        self.async_out_edges_inner(node)
    }
}
impl<G: AsyncOutEdges> AsyncInEdges for Reversed<G> {
    type Error = G::Error;
    type Cursor<'a>
        = G::Cursor<'a>
    where
        Self: 'a;
    /// # 用途
    /// self 为反向稳定视图；node 为原身份，缺失返回空游标；入出边互换，游标顺序沿用对应底层方向。
    /// 创建与推进错误原样传播，取消资源规则沿用底层，不读取属性、不物化结果。
    fn in_edges(
        &self,
        node: Self::NodeId,
    ) -> impl std::future::Future<Output = Result<Self::Cursor<'_>, Self::Error>> + Send {
        self.async_in_edges_inner(node)
    }
}
impl<G: AsyncNodePresence> AsyncNodePresence for Reversed<G> {
    type Error = G::Error;
    /// # 用途
    /// self 为反向稳定视图，id 为原节点身份；存在性保持不变，缺失 false，读取错误原样传播。
    /// 不读取权重，取消读取及资源回收沿用底层，不修改图。
    fn contains_node(
        &self,
        id: Self::NodeId,
    ) -> impl std::future::Future<Output = Result<bool, Self::Error>> + Send {
        self.async_contains_node_inner(id)
    }
}
impl<G: AsyncEdgeEndpoints> AsyncEdgeEndpoints for Reversed<G>
where
    G::NodeId: Send,
{
    type Error = G::Error;
    /// # 用途
    /// self 为反向视图，edge 为原边身份；读取成功交换源目标，缺失仍 None，错误原样传播。
    /// 不读取权重，不因进入方向再次反转；取消不交付结果，资源回收遵循底层。
    fn endpoints(
        &self,
        edge: Self::EdgeId,
    ) -> impl std::future::Future<Output = Result<Option<(Self::NodeId, Self::NodeId)>, Self::Error>>
           + Send {
        // 设计已确认：等待底层 endpoints，Some((source,target)) 变为 Some((target,source))，None/Err 保持。
        self.async_endpoints_inner(edge)
    }
}

impl<G: NodePresence> NodePresence for Reversed<G> {
    /// # 用途
    /// self 为反向视图，id 为原节点身份；节点集合不变，缺失或代际失效返回 false。
    /// 不读取权重或端点，不因反向改变节点可见性，不修改图。
    fn contains_node(&self, id: Self::NodeId) -> bool {
        self.inner_contains_node(id)
    }
}
impl<G: NodePresence, F> NodePresence for EdgeFiltered<G, F> {
    /// # 用途
    /// self 为仅过滤边的视图，id 为原节点身份；保留全部源图节点，包括孤立节点。
    /// 不调用边谓词或读取权重，存在性和代际失效沿用源图，不修改图。
    fn contains_node(&self, id: Self::NodeId) -> bool {
        self.inner_contains_node(id)
    }
}

impl<G: NodeIndexable> NodeIndexable for Reversed<G> {
    /// 返回底层索引上界，保留原始位置与空洞，不修改图。
    fn node_bound(&self) -> usize {
        self.inner_node_bound()
    }
    /// node：当前视图有效节点。返回原始索引，不重编号；隐藏或无效节点不满足前提。
    fn to_index(&self, node: Self::NodeId) -> usize {
        self.inner_to_index(node)
    }
    /// index：底层位置；越界、空洞返回 None，否则返回原身份。
    fn node_at_index(&self, index: usize) -> Option<Self::NodeId> {
        self.inner_node_at_index(index)
    }
}
impl<G: Visitable> Visitable for Reversed<G> {
    type Map = G::Map;
    /// 创建底层全新空集合，不复制旧标记，不修改图；可容纳当前可见节点的超集。
    /// 集合仍须匹配底层稳定身份与索引映射，不自动提供拓扑变更安全性。
    fn visit_map(&self) -> Self::Map {
        self.inner_visit_map()
    }
}

impl<G: DenseNodeIndex> DenseNodeIndex for Reversed<G> {
    /// 节点集合未改变，返回底层可见节点数量，不修改图。
    fn node_count(&self) -> usize {
        self.inner_node_count()
    }
    /// id：待查节点；转发底层稠密位置，不存在返回 None。
    fn to_dense(&self, id: Self::NodeId) -> Option<usize> {
        self.inner_to_dense(id)
    }
    /// index：底层稠密位置；越界返回 None，否则返回节点身份。
    fn node_at_dense(&self, index: usize) -> Option<Self::NodeId> {
        self.inner_node_at_dense(index)
    }
}

impl<G: NodeIndexable, F> NodeIndexable for EdgeFiltered<G, F> {
    /// 返回底层索引上界，保留原始位置与空洞，不修改图。
    fn node_bound(&self) -> usize {
        self.inner_node_bound()
    }
    /// node：当前视图有效节点。返回原始索引，不重编号；隐藏或无效节点不满足前提。
    fn to_index(&self, node: Self::NodeId) -> usize {
        self.inner_to_index(node)
    }
    /// index：底层位置；越界、空洞返回 None，否则返回原身份。
    fn node_at_index(&self, index: usize) -> Option<Self::NodeId> {
        self.inner_node_at_index(index)
    }
}
impl<G: Visitable, F> Visitable for EdgeFiltered<G, F> {
    type Map = G::Map;
    /// 创建底层全新空集合，不复制旧标记，不修改图；可容纳当前可见节点的超集。
    /// 集合仍须匹配底层稳定身份与索引映射，不自动提供拓扑变更安全性。
    fn visit_map(&self) -> Self::Map {
        self.inner_visit_map()
    }
}

impl<G: DenseNodeIndex, F> DenseNodeIndex for EdgeFiltered<G, F> {
    /// 节点集合未改变，返回底层可见节点数量，不修改图。
    fn node_count(&self) -> usize {
        self.inner_node_count()
    }
    /// id：待查节点；转发底层稠密位置，不存在返回 None。
    fn to_dense(&self, id: Self::NodeId) -> Option<usize> {
        self.inner_to_dense(id)
    }
    /// index：底层稠密位置；越界返回 None，否则返回节点身份。
    fn node_at_dense(&self, index: usize) -> Option<Self::NodeId> {
        self.inner_node_at_dense(index)
    }
}

/// 反向边引用：拥有底层引用或 Guard，仅交换读出的源与目标。
pub struct ReversedEdgeRef<R> {
    /// 底层引用的唯一所有者，保持数据与 Guard 的生命周期。
    reference: R,
}
impl<R: Project<P>, P> Project<P> for ReversedEdgeRef<R> {
    type Output<'a>
        = R::Output<'a>
    where
        Self: 'a;
    /// # 用途
    /// self 拥有底层访问对象；P 为该对象支持的只读投影，输出和不匹配 None 原样转发。
    /// 投影借用不超过本次 self/Guard 借用；不复制数据、不提供可写能力、不重新读取图。
    /// 投影表示沿用底层，不改写其中的方向字段；反向端点由 EdgeRef 的 source/target 提供。
    fn project(&self) -> Option<Self::Output<'_>> {
        self.inner_project::<P>()
    }
}
impl<R: EdgeRef> EdgeRef for ReversedEdgeRef<R> {
    type NodeId = R::NodeId;
    type EdgeId = R::EdgeId;
    type Weight = R::Weight;
    /// 返回底层边身份，不改变状态。
    fn id(&self) -> Self::EdgeId {
        self.inner_id()
    }
    /// 返回底层目标节点，使引用方向与 Reversed::endpoints 一致。
    fn source(&self) -> Self::NodeId {
        self.inner_source()
    }
    /// 返回底层源节点，使引用方向与 Reversed::endpoints 一致。
    fn target(&self) -> Self::NodeId {
        self.inner_target()
    }
    /// 返回借自底层引用对象的数据，不延长 Guard 生命周期。
    fn weight(&self) -> &Self::Weight {
        self.inner_weight()
    }
}

/// 反转全部有向边；节点与边 ID、业务数据保持不变。
pub struct Reversed<G> {
    /// 拥有底层图、图引用或前一层适配器，反向解释其节点与边。
    pub graph: G,
}
impl<G> Reversed<G> {
    /// graph：底层图。返回只读反向视图，不访问或修改存储。
    pub fn new(graph: G) -> Self {
        Self::inner_new(graph)
    }
}

/// 按边 ID 过滤，保留全部节点（包括过滤后产生的孤立节点）。
/// 谓词必须在一次遍历期间返回稳定的结果，并接受任意查询边 ID（包括不存在的 ID）。
/// 谓词返回 true 不证明边存在；需要权重的谓词须自行将缺失访问处理为 false。
pub struct EdgeFiltered<G, F> {
    /// 拥有底层图、图引用或前一层适配器，不复制存储，节点集合完整保留。
    graph: G,
    /// 拥有的边 ID 谓词，同次遍历内判定必须稳定。
    predicate: F,
}
impl<G, F> EdgeFiltered<G, F> {
    /// graph：底层图；predicate：拥有的稳定边 ID 谓词，true 表示可见。
    /// predicate 必须接受任意边 ID，包括不存在的身份；true 不证明底层存在。
    /// 返回保留全部节点的惰性视图；构造时不调用谓词、不修改图。
    pub fn new(graph: G, predicate: F) -> Self {
        Self::inner_new(graph, predicate)
    }
}

impl<G: GraphBase> GraphBase for Reversed<G> {
    type NodeId = G::NodeId;
    type EdgeId = G::EdgeId;
}
impl<G: GraphBase, F> GraphBase for EdgeFiltered<G, F> {
    type NodeId = G::NodeId;
    type EdgeId = G::EdgeId;
}

impl<G: NodeIds> NodeIds for Reversed<G> {
    type NodeIds<'a>
        = G::NodeIds<'a>
    where
        Self: 'a;
    /// 返回全部节点 ID，保留孤立节点与底层顺序，不修改图。
    fn node_ids(&self) -> Self::NodeIds<'_> {
        self.inner_node_ids()
    }
}

impl<G: EdgeIds> EdgeIds for Reversed<G> {
    type EdgeIds<'a>
        = G::EdgeIds<'a>
    where
        Self: 'a;
    /// 返回可见边的惰性枚举，保持底层顺序，不修改图。
    fn edge_ids(&self) -> Self::EdgeIds<'_> {
        self.inner_edge_ids()
    }
}

impl<G: InNeighbors> OutNeighbors for Reversed<G> {
    type OutNeighbors<'a>
        = G::InNeighbors<'a>
    where
        Self: 'a;
    /// node：查询节点，不存在返回空枚举；返回出邻居，平行边允许重复。
    fn out_neighbors(&self, node: Self::NodeId) -> Self::OutNeighbors<'_> {
        self.inner_out_neighbors(node)
    }
}

impl<G: OutNeighbors> InNeighbors for Reversed<G> {
    type InNeighbors<'a>
        = G::OutNeighbors<'a>
    where
        Self: 'a;
    /// node：查询节点，不存在返回空枚举；返回入邻居，平行边允许重复。
    fn in_neighbors(&self, node: Self::NodeId) -> Self::InNeighbors<'_> {
        self.inner_in_neighbors(node)
    }
}

impl<G: InEdges> OutEdges for Reversed<G> {
    type OutEdges<'a>
        = G::InEdges<'a>
    where
        Self: 'a;
    /// node：查询节点，不存在返回空枚举；返回可见出边，不修改图。
    fn out_edges(&self, node: Self::NodeId) -> Self::OutEdges<'_> {
        self.inner_out_edges(node)
    }
}

impl<G: OutEdges> InEdges for Reversed<G> {
    type InEdges<'a>
        = G::OutEdges<'a>
    where
        Self: 'a;
    /// node：查询节点，不存在返回空枚举；返回可见入边，不修改图。
    fn in_edges(&self, node: Self::NodeId) -> Self::InEdges<'_> {
        self.inner_in_edges(node)
    }
}

impl<G: EdgeEndpoints> EdgeEndpoints for Reversed<G> {
    /// edge：待查边；不存在返回 None，否则交换底层端点并返回 (源, 目标)，不修改图。
    fn endpoints(&self, edge: Self::EdgeId) -> Option<(Self::NodeId, Self::NodeId)> {
        self.inner_endpoints(edge)
    }
}

impl<G: NodeAccess> NodeAccess for Reversed<G> {
    type Node = G::Node;
    type NodeRef<'a>
        = G::NodeRef<'a>
    where
        Self: 'a;
    /// id：待查节点；存在返回底层借用或 Guard，否则返回 None，不修改图。
    fn node(&self, id: Self::NodeId) -> Option<Self::NodeRef<'_>> {
        self.inner_node(id)
    }
}

impl<G: EdgeAccess> EdgeAccess for Reversed<G> {
    type Edge = G::Edge;
    type EdgeRef<'a>
        = ReversedEdgeRef<G::EdgeRef<'a>>
    where
        Self: 'a;
    /// id：待查边；可见且存在返回底层借用或 Guard，否则返回 None。
    fn edge(&self, id: Self::EdgeId) -> Option<Self::EdgeRef<'_>> {
        self.inner_edge(id)
    }
}

impl<G: NodeIds, F> NodeIds for EdgeFiltered<G, F> {
    type NodeIds<'a>
        = G::NodeIds<'a>
    where
        Self: 'a;
    /// 返回全部节点 ID，保留孤立节点与底层顺序，不修改图。
    fn node_ids(&self) -> Self::NodeIds<'_> {
        self.inner_node_ids()
    }
}
impl<G: NodeAccess, F> NodeAccess for EdgeFiltered<G, F> {
    type Node = G::Node;
    type NodeRef<'a>
        = G::NodeRef<'a>
    where
        Self: 'a;
    /// id：待查节点；存在返回底层借用或 Guard，否则返回 None，不修改图。
    fn node(&self, id: Self::NodeId) -> Option<Self::NodeRef<'_>> {
        self.inner_node(id)
    }
}
impl<G: EdgeAccess, F: Fn(G::EdgeId) -> bool> EdgeAccess for EdgeFiltered<G, F> {
    type Edge = G::Edge;
    type EdgeRef<'a>
        = G::EdgeRef<'a>
    where
        Self: 'a;
    /// id：待查边；可见且存在返回底层借用或 Guard，否则返回 None。
    fn edge(&self, id: Self::EdgeId) -> Option<Self::EdgeRef<'_>> {
        // 设计已确认：先按 ID 判定可见性；不可见返回 None，可见则委托底层访问。
        self.inner_edge(id)
    }
}
impl<G: EdgeEndpoints, F: Fn(G::EdgeId) -> bool> EdgeEndpoints for EdgeFiltered<G, F> {
    /// id：待查边；先调用谓词，不可见或不存在返回 None，否则返回底层 (源, 目标)。
    fn endpoints(&self, id: Self::EdgeId) -> Option<(Self::NodeId, Self::NodeId)> {
        self.inner_endpoints(id)
    }
}

/// 视图的惰性边迭代器。
pub struct FilterEdges<'a, I, F> {
    /// 底层边 ID 迭代状态，保持原枚举顺序。
    iter: I,
    /// 借用的稳定过滤谓词。
    predicate: &'a F,
}
impl<I: Iterator, F: Fn(I::Item) -> bool> Iterator for FilterEdges<'_, I, F>
where
    I::Item: Copy,
{
    type Item = I::Item;
    /// 推进自身迭代状态，返回下一可见元素或 None，不修改图，保持底层顺序。
    fn next(&mut self) -> Option<Self::Item> {
        // 设计已确认：顺序取边并判定谓词，返回首条可见边；耗尽返回 None。
        self.inner_next()
    }
}

/// 从已过滤的关联边惰性映射邻居 ID。
pub struct EdgeNeighbors<'a, G: ?Sized, I> {
    /// 借用的图，用于将可见边 ID 解析为端点。
    graph: &'a G,
    /// 已过滤关联边的迭代状态，平行边不去重。
    edges: I,
    /// true 返回源端点（入邻居），false 返回目标端点（出邻居）。
    incoming: bool,
}
impl<'a, G: EdgeEndpoints + ?Sized, I: Iterator<Item = G::EdgeId>> EdgeNeighbors<'a, G, I> {
    /// graph：端点查询图；edges：同一图同一方向的可见关联边；incoming：true 取源端点，false 取目标端点。
    /// 调用方保证 edges 均关联同一查询起点且可见；构造不消费候选、不修改图或申请 Guard。
    /// 后续 next 的唯一流程见 Iterator 实现；图在迭代期间须稳定。
    pub(crate) fn new(graph: &'a G, edges: I, incoming: bool) -> Self {
        Self::inner_new(graph, edges, incoming)
    }
}
impl<G: EdgeEndpoints + ?Sized, I: Iterator<Item = G::EdgeId>> Iterator
    for EdgeNeighbors<'_, G, I>
{
    type Item = G::NodeId;
    /// 推进自身迭代状态，返回下一可见元素或 None，不修改图，保持底层顺序。
    fn next(&mut self) -> Option<Self::Item> {
        // 设计已确认：取已过滤关联边 -> 读取端点，缺失则跳过；按方向返回另一端，耗尽返回 None。
        self.inner_next()
    }
}

impl<G: EdgeIds, F: Fn(G::EdgeId) -> bool> EdgeIds for EdgeFiltered<G, F> {
    type EdgeIds<'a>
        = FilterEdges<'a, G::EdgeIds<'a>, F>
    where
        Self: 'a;
    /// 返回可见边的惰性枚举，保持底层顺序，不修改图。
    fn edge_ids(&self) -> Self::EdgeIds<'_> {
        self.inner_edge_ids()
    }
}

impl<G: OutEdges, F: Fn(G::EdgeId) -> bool> OutEdges for EdgeFiltered<G, F> {
    type OutEdges<'a>
        = FilterEdges<'a, G::OutEdges<'a>, F>
    where
        Self: 'a;
    /// node：查询节点，不存在返回空枚举；返回可见出边，不修改图。
    fn out_edges(&self, node: Self::NodeId) -> Self::OutEdges<'_> {
        self.inner_out_edges(node)
    }
}

impl<G: InEdges, F: Fn(G::EdgeId) -> bool> InEdges for EdgeFiltered<G, F> {
    type InEdges<'a>
        = FilterEdges<'a, G::InEdges<'a>, F>
    where
        Self: 'a;
    /// node：查询节点，不存在返回空枚举；返回可见入边，不修改图。
    fn in_edges(&self, node: Self::NodeId) -> Self::InEdges<'_> {
        self.inner_in_edges(node)
    }
}

impl<G: OutEdges + EdgeEndpoints, F: Fn(G::EdgeId) -> bool> OutNeighbors for EdgeFiltered<G, F> {
    type OutNeighbors<'a>
        = EdgeNeighbors<'a, G, <Self as OutEdges>::OutEdges<'a>>
    where
        Self: 'a;
    /// node：查询节点，不存在返回空枚举；返回出邻居，平行边允许重复。
    fn out_neighbors(&self, node: Self::NodeId) -> Self::OutNeighbors<'_> {
        self.inner_out_neighbors(node)
    }
}

impl<G: InEdges + EdgeEndpoints, F: Fn(G::EdgeId) -> bool> InNeighbors for EdgeFiltered<G, F> {
    type InNeighbors<'a>
        = EdgeNeighbors<'a, G, <Self as InEdges>::InEdges<'a>>
    where
        Self: 'a;
    /// node：查询节点，不存在返回空枚举；返回入邻居，平行边允许重复。
    fn in_neighbors(&self, node: Self::NodeId) -> Self::InNeighbors<'_> {
        self.inner_in_neighbors(node)
    }
}
