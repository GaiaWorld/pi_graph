//! 统一惰性结构子图；拥有底层 G（可为引用或前一层适配器），不复制图。
#[path = "subgraph_inner.rs"]
mod subgraph_inner;
use crate::*;
/// # 用途
/// 子图边过滤的局部错误来源，保留原错误；不替代调用方的链级错误映射。
#[derive(Debug, PartialEq, Eq)]
pub enum SubgraphReadError<C, R> {
    /// 候选游标创建或推进失败。
    Candidate(
        /// 原候选错误。
        C,
    ),
    /// 为可见性检查读取端点失败。
    Endpoints(
        /// 原端点错误。
        R,
    ),
}
/// 单条候选边的可见性检查状态，不借执行对象自身。
enum SubgraphEdgeStep<'a, G: AsyncEdgeEndpoints + ?Sized> {
    /// 可以推进候选游标。
    Ready,
    /// 已读候选身份，端点操作必须先完成。
    Checking {
        /// 尚未交付的边身份。
        edge: G::EdgeId,
        /// 借外部源图的唯一端点 Future，取消后继续。
        pending: std::pin::Pin<
            Box<
                dyn std::future::Future<Output = Result<Option<(G::NodeId, G::NodeId)>, G::Error>>
                    + Send
                    + 'a,
            >,
        >,
    },
    /// 首错或耗尽后永久结束。
    Finished,
}
/// # 用途
/// 持有候选游标及在途端点读取的子图边游标，按边选择和双端点选择过滤。
pub struct AsyncSubgraphEdges<'a, G, N, E, R>
where
    G: AsyncEdgeEndpoints + 'a,
{
    /// 外部稳定子图；选择和源图覆盖游标使用期。
    view: &'a Subgraph<G, N, E>,
    /// 唯一候选游标；隐藏起点或终止后为 None。
    active: Option<R>,
    /// 未完成候选可见性操作，不把身份留在外层 next Future。
    step: SubgraphEdgeStep<'a, G>,
}
impl<'a, G, N, E, R> AsyncCursor for AsyncSubgraphEdges<'a, G, N, E, R>
where
    G: AsyncEdgeEndpoints + 'a,
    N: Selection<G::NodeId> + Sync,
    E: Selection<G::EdgeId> + Sync,
    R: AsyncCursor<Item = G::EdgeId>,
    G::EdgeId: Send,
{
    type Item = G::EdgeId;
    type Error = SubgraphReadError<R::Error, G::Error>;
    /// # 用途
    /// self 串行推进候选和端点检查，保持底层相对顺序；过滤不预取下一匹配。
    /// 候选失败为 Candidate，端点失败为 Endpoints；首错清理后永久耗尽。
    /// 端点 None 跳过，双端点选择通过才交付；取消保留同一边及读取，不重复启动端点操作。
    fn next(
        &mut self,
    ) -> impl std::future::Future<Output = Result<Option<Self::Item>, Self::Error>> + Send {
        // 设计已确认：Ready 等待候选；边选择拒绝则继续，通过后先保存 Checking 的身份和端点 Future 再等待。
        // Checking 的 None 或任一端点隐藏则回 Ready；双端点可见则回 Ready 并同次 poll 交付原边。
        // 候选/端点错误分别包装；错误或耗尽先清理 active、step，之后持续 None。
        self.async_visible_next_inner()
    }
}
impl<G, N, E> AsyncEdgeIds for Subgraph<G, N, E>
where
    G: AsyncEdgeIds + AsyncEdgeEndpoints,
    N: Selection<G::NodeId> + Sync,
    E: Selection<G::EdgeId> + Sync,
    G::EdgeId: Send,
{
    type Error = SubgraphReadError<<G as AsyncEdgeIds>::Error, <G as AsyncEdgeEndpoints>::Error>;
    type Cursor<'a>
        = AsyncSubgraphEdges<'a, G, N, E, <G as AsyncEdgeIds>::Cursor<'a>>
    where
        Self: 'a;
    /// # 用途
    /// self 为稳定子图；候选来自底层全图枚举或条件搜索。
    /// 候选及端点错误按 SubgraphReadError 分类，端点缺失跳过。
    /// 结果仅包含边选择及双端点可见的身份，保留顺序；取消推进保留游标内部状态，不修改图。
    fn edge_ids<'a>(
        &'a self,
    ) -> impl std::future::Future<Output = Result<Self::Cursor<'a>, Self::Error>> + Send + 'a {
        self.async_subgraph_edge_ids_inner()
    }
}
impl<G, N, E> AsyncOutEdges for Subgraph<G, N, E>
where
    G: AsyncOutEdges + AsyncEdgeEndpoints,
    N: Selection<G::NodeId> + Sync,
    E: Selection<G::EdgeId> + Sync,
    G::EdgeId: Send,
{
    type Error = SubgraphReadError<<G as AsyncOutEdges>::Error, <G as AsyncEdgeEndpoints>::Error>;
    type Cursor<'a>
        = AsyncSubgraphEdges<'a, G, N, E, <G as AsyncOutEdges>::Cursor<'a>>
    where
        Self: 'a;
    /// # 用途
    /// self 为稳定子图；anchor 隐藏时返回空游标且不启动底层；通过选择再由底层检查存在性。
    /// 候选及端点错误按 SubgraphReadError 分类，端点缺失跳过。
    /// 结果仅包含边选择及双端点可见的身份，保留顺序；取消推进保留游标内部状态，不修改图。
    fn out_edges<'a>(
        &'a self,
        anchor: Self::NodeId,
    ) -> impl std::future::Future<Output = Result<Self::Cursor<'a>, Self::Error>> + Send + 'a {
        self.async_subgraph_out_edges_inner(anchor)
    }
}
impl<G, N, E> AsyncInEdges for Subgraph<G, N, E>
where
    G: AsyncInEdges + AsyncEdgeEndpoints,
    N: Selection<G::NodeId> + Sync,
    E: Selection<G::EdgeId> + Sync,
    G::EdgeId: Send,
{
    type Error = SubgraphReadError<<G as AsyncInEdges>::Error, <G as AsyncEdgeEndpoints>::Error>;
    type Cursor<'a>
        = AsyncSubgraphEdges<'a, G, N, E, <G as AsyncInEdges>::Cursor<'a>>
    where
        Self: 'a;
    /// # 用途
    /// self 为稳定子图；anchor 隐藏时返回空游标且不启动底层；通过选择再由底层检查存在性。
    /// 候选及端点错误按 SubgraphReadError 分类，端点缺失跳过。
    /// 结果仅包含边选择及双端点可见的身份，保留顺序；取消推进保留游标内部状态，不修改图。
    fn in_edges<'a>(
        &'a self,
        anchor: Self::NodeId,
    ) -> impl std::future::Future<Output = Result<Self::Cursor<'a>, Self::Error>> + Send + 'a {
        self.async_subgraph_in_edges_inner(anchor)
    }
}
impl<'q, G, N, E, Q: ?Sized> AsyncEdgeSearch<crate::SelectionIndependent<'q, Q>>
    for Subgraph<G, N, E>
where
    G: AsyncEdgeSearch<Q> + AsyncEdgeEndpoints,
    N: Selection<G::NodeId> + Sync,
    E: Selection<G::EdgeId> + Sync,
    G::EdgeId: Send,
{
    type Error =
        SubgraphReadError<<G as AsyncEdgeSearch<Q>>::Error, <G as AsyncEdgeEndpoints>::Error>;
    type Cursor<'a>
        = AsyncSubgraphEdges<'a, G, N, E, <G as AsyncEdgeSearch<Q>>::Cursor<'a>>
    where
        Self: 'a,
        crate::SelectionIndependent<'q, Q>: 'a;
    /// # 用途
    /// self 为稳定子图；候选来自底层全图枚举或条件搜索。
    /// condition 保证选择无关，不改写条件；候选及端点错误按 SubgraphReadError 分类，端点缺失跳过。
    /// 结果仅包含边选择及双端点可见的身份，保留顺序；取消推进保留游标内部状态，不修改图。
    fn search_edges<'a>(
        &'a self,
        condition: &'a crate::SelectionIndependent<'q, Q>,
    ) -> impl std::future::Future<Output = Result<Self::Cursor<'a>, Self::Error>> + Send + 'a {
        self.async_subgraph_search_edges_inner(condition)
    }
}
impl<'q, G, N, E, Q: ?Sized> AsyncAdjacentEdgeSearch<crate::SelectionIndependent<'q, Q>>
    for Subgraph<G, N, E>
where
    G: AsyncAdjacentEdgeSearch<Q> + AsyncEdgeEndpoints,
    N: Selection<G::NodeId> + Sync,
    E: Selection<G::EdgeId> + Sync,
    G::EdgeId: Send,
{
    type Error = SubgraphReadError<
        <G as AsyncAdjacentEdgeSearch<Q>>::Error,
        <G as AsyncEdgeEndpoints>::Error,
    >;
    type Cursor<'a>
        = AsyncSubgraphEdges<'a, G, N, E, <G as AsyncAdjacentEdgeSearch<Q>>::Cursor<'a>>
    where
        Self: 'a,
        crate::SelectionIndependent<'q, Q>: 'a;
    /// # 用途
    /// self 为稳定子图；anchor 隐藏时返回空游标且不启动底层；通过选择再由底层检查存在性。
    /// condition 保证选择无关，不改写条件；候选及端点错误按 SubgraphReadError 分类，端点缺失跳过。
    /// 结果仅包含边选择及双端点可见的身份，保留顺序；取消推进保留游标内部状态，不修改图。
    fn search_adjacent_edges<'a>(
        &'a self,
        anchor: Self::NodeId,
        direction: EdgeDirection,
        condition: &'a crate::SelectionIndependent<'q, Q>,
    ) -> impl std::future::Future<Output = Result<Self::Cursor<'a>, Self::Error>> + Send + 'a {
        self.async_subgraph_search_adjacent_edges_inner(anchor, direction, condition)
    }
}

impl<G: NodePresence, N: Selection<G::NodeId>, E: Selection<G::EdgeId>> NodePresence
    for Subgraph<G, N, E>
{
    /// # 用途
    /// self 为稳定选择子图，id 可以是缺失或被隐藏的原身份，选择器必须能接受任意身份。
    /// 节点选择通过且源图存在才返回 true，选择不代表存在；不读属性，不求值边选择。
    /// 隐藏或代际失效返回 false，不修改图；拓扑与选择在查询期间须稳定。
    fn contains_node(&self, id: Self::NodeId) -> bool {
        // 设计已确认：先判断节点选择，拒绝立即 false；通过再调用源图 contains_node。
        self.inner_contains_node(id)
    }
}

impl<G: NodeIndexable, N: Selection<G::NodeId>, E: Selection<G::EdgeId>> NodeIndexable
    for Subgraph<G, N, E>
{
    /// 返回底层索引空间的排他上界，保留空洞，不重编号或修改图。
    fn node_bound(&self) -> usize {
        self.inner_node_bound()
    }
    /// node：有效可见的原节点身份；返回底层槽位索引，不重编号、不修改图。
    /// 调用方须保证节点有效且可见，沿用底层有效性前提。
    fn to_index(&self, node: Self::NodeId) -> usize {
        self.inner_to_index(node)
    }
    /// index：底层槽位索引位置；返回该位置的可见原节点身份。
    /// 空洞、越界或节点隐藏返回 None，不修改图。
    fn node_at_index(&self, index: usize) -> Option<Self::NodeId> {
        self.inner_node_at_index(index)
    }
}

impl<G: Visitable, N: Selection<G::NodeId>, E: Selection<G::EdgeId>> Visitable
    for Subgraph<G, N, E>
{
    type Map = G::Map;
    /// 返回底层创建的全新空集合，各次返回互不影响，不修改图。
    /// 集合可容纳可见节点的超集，不要求重编号。
    fn visit_map(&self) -> Self::Map {
        self.inner_visit_map()
    }
}

use crate::selection::{AllEdges, Predicate, SelectedEdges, Selection};
impl<G, F> Subgraph<G, Predicate<F>, AllEdges> {
    /// graph：底层图或引用；predicate：节点 ID 谓词。保持 NodeFiltered::new 的构造习惯。
    pub fn new(graph: G, predicate: F) -> Self {
        Self::inner_new(graph, Predicate { predicate }, AllEdges)
    }
}
/// 统一节点和边选择；只有存在且被选中的节点，以及边选择通过且双端点可见的边可见。
/// ID、方向及底层枚举顺序不变；选择与拓扑在遍历期间须稳定，不提供快照或重编号。
pub struct Subgraph<G, N, E> {
    /// 拥有底层图或引用，若 G 是适配器则拥有整个中间层。
    _graph: G,
    /// 节点身份选择条件，不代表存在性。
    _nodes: N,
    /// 边身份选择条件，不读取权重；SelectedEdges 表示显式选边。
    _edges: E,
}
impl<G, N> Subgraph<G, N, AllEdges> {
    /// graph：底层图；nodes：节点策略；仅移动所有权，不求值或复制数据。
    pub fn induced(graph: G, nodes: N) -> Self {
        Self::inner_new(graph, nodes, AllEdges)
    }
}
impl<G, N, S> Subgraph<G, N, SelectedEdges<S>> {
    /// graph、nodes、edges：底层图及节点/边选择策略；仅移动所有权，不求值。
    pub fn with_edges(graph: G, nodes: N, edges: S) -> Self {
        Self::inner_new(graph, nodes, SelectedEdges { selection: edges })
    }
}
impl<G: GraphBase, N, E> GraphBase for Subgraph<G, N, E> {
    type NodeId = G::NodeId;
    type EdgeId = G::EdgeId;
}
/// 节点惰性候选，按节点策略筛选并保留重复邻居。
/// 候选身份须 Copy：Selection 按值判定后，迭代器仍返回同一身份；与 GraphBase::NodeId 约束一致。
pub struct SubgraphNodes<'a, N, I> {
    /// 当前节点选择策略借用。
    _nodes: &'a N,
    /// 候选状态；None 表示起点隐藏，不读取底层邻接。
    _iter: Option<I>,
}
/// 边惰性候选，统一检查边策略和双端点。
pub struct SubgraphEdges<'a, G, N, E, I> {
    /// 当前子图借用，保持底层和策略有效。
    _view: &'a Subgraph<G, N, E>,
    /// 候选状态；隐藏起点为 None，平行边独立保留。
    _iter: Option<I>,
}

impl<N: Selection<I::Item>, I: Iterator> Iterator for SubgraphNodes<'_, N, I>
where
    I::Item: Copy,
{
    type Item = I::Item;
    /// 推进候选，返回下一可见身份或 None，不改变图、顺序及平行边计数。
    fn next(&mut self) -> Option<Self::Item> {
        // 设计已确认：_iter 为 None 则返回 None，不读取底层候选。
        // 循环取下一节点；节点策略选中则返回该节点，否则继续；候选耗尽返回 None。
        self.inner_next()
    }
}

impl<
        G: EdgeEndpoints,
        N: Selection<G::NodeId>,
        E: Selection<G::EdgeId>,
        I: Iterator<Item = G::EdgeId>,
    > Iterator for SubgraphEdges<'_, G, N, E, I>
{
    type Item = G::EdgeId;
    /// 推进候选，返回下一可见身份或 None，不改变图、顺序及平行边计数。
    fn next(&mut self) -> Option<Self::Item> {
        // 设计已确认：_iter 为 None 则返回 None，不读取底层候选。
        // 循环取下一边；边策略未选中则继续；读取底层端点，缺失则继续。
        // 两端点均被节点策略选中则返回该边，否则继续；候选耗尽返回 None。
        self.inner_next()
    }
}

impl<G: NodeIds, N: Selection<G::NodeId>, E: Selection<G::EdgeId>> NodeIds for Subgraph<G, N, E> {
    type NodeIds<'a>
        = SubgraphNodes<'a, N, G::NodeIds<'a>>
    where
        Self: 'a;
    /// 返回当前可见身份，保持底层顺序，不修改图。
    fn node_ids(&self) -> Self::NodeIds<'_> {
        // 设计已确认：全局枚举无起点；底层 node_ids 候选交给 SubgraphNodes::next 筛选。
        self.inner_node_ids()
    }
}

impl<G: EdgeIds + EdgeEndpoints, N: Selection<G::NodeId>, E: Selection<G::EdgeId>> EdgeIds
    for Subgraph<G, N, E>
{
    type EdgeIds<'a>
        = SubgraphEdges<'a, G, N, E, G::EdgeIds<'a>>
    where
        Self: 'a;
    /// 返回当前可见身份，保持底层顺序，不修改图。
    fn edge_ids(&self) -> Self::EdgeIds<'_> {
        // 设计已确认：全局枚举无起点；底层 edge_ids 候选交给 SubgraphEdges::next 筛选。
        self.inner_edge_ids()
    }
}

impl<G: OutEdges + EdgeEndpoints, N: Selection<G::NodeId>, E: Selection<G::EdgeId>> OutEdges
    for Subgraph<G, N, E>
{
    type OutEdges<'a>
        = SubgraphEdges<'a, G, N, E, G::OutEdges<'a>>
    where
        Self: 'a;
    /// node：查询起点，隐藏或不存在为空。返回当前可见身份，保持底层顺序，不修改图。
    fn out_edges(&self, node: Self::NodeId) -> Self::OutEdges<'_> {
        // 设计已确认：节点策略隐藏起点 -> 候选为 None，不调用底层邻接。
        // 否则以底层 out_edges(node) 为候选，交给 SubgraphEdges::next 筛选；
        // 不存在起点的空结果由底层关联边契约保证。
        self.inner_out_edges(node)
    }
}

impl<G: InEdges + EdgeEndpoints, N: Selection<G::NodeId>, E: Selection<G::EdgeId>> InEdges
    for Subgraph<G, N, E>
{
    type InEdges<'a>
        = SubgraphEdges<'a, G, N, E, G::InEdges<'a>>
    where
        Self: 'a;
    /// node：查询起点，隐藏或不存在为空。返回当前可见身份，保持底层顺序，不修改图。
    fn in_edges(&self, node: Self::NodeId) -> Self::InEdges<'_> {
        // 设计已确认：复用 Subgraph::out_edges 的隐藏起点短路与候选筛选流程；
        // 差异仅为候选取底层 in_edges(node)，沿当前视图入边方向。
        self.inner_in_edges(node)
    }
}

impl<G: NodeAccess, N: Selection<G::NodeId>, E: Selection<G::EdgeId>> NodeAccess
    for Subgraph<G, N, E>
{
    type Node = G::Node;
    type NodeRef<'a>
        = G::NodeRef<'a>
    where
        Self: 'a;
    /// id：底层身份；不存在或隐藏返回 None，否则底层引用，Guard 生命周期不变。
    fn node(&self, id: Self::NodeId) -> Option<Self::NodeRef<'_>> {
        // 设计已确认：先节点选择，再底层访问。
        self.inner_node(id)
    }
}

impl<G: EdgeAccess, N: Selection<G::NodeId>, E: Selection<G::EdgeId>> EdgeAccess
    for Subgraph<G, N, E>
{
    type Edge = G::Edge;
    type EdgeRef<'a>
        = G::EdgeRef<'a>
    where
        Self: 'a;
    /// id：底层身份；不存在或隐藏返回 None，否则底层引用，Guard 生命周期不变。
    fn edge(&self, id: Self::EdgeId) -> Option<Self::EdgeRef<'_>> {
        // 设计已确认：先边选择，再底层引用的双端点选择；隐藏则释放引用。
        self.inner_edge(id)
    }
}

impl<G: EdgeEndpoints, N: Selection<G::NodeId>, E: Selection<G::EdgeId>> EdgeEndpoints
    for Subgraph<G, N, E>
{
    /// edge：底层身份；未选中、不存在或任一端点隐藏 None，否则原方向端点。
    fn endpoints(&self, edge: Self::EdgeId) -> Option<(Self::NodeId, Self::NodeId)> {
        // 设计已确认：边选择 -> 底层端点 -> 双端点选择；无需权重。
        self.inner_endpoints(edge)
    }
}

impl<G: OutNeighbors, N: Selection<G::NodeId>> OutNeighbors for Subgraph<G, N, AllEdges> {
    type OutNeighbors<'a>
        = SubgraphNodes<'a, N, G::OutNeighbors<'a>>
    where
        Self: 'a;
    /// node：查询起点；隐藏或不存在为空，可见邻居保持重复及底层顺序。
    fn out_neighbors(&self, node: Self::NodeId) -> Self::OutNeighbors<'_> {
        // 设计已确认：节点策略隐藏起点 -> 候选为 None，不调用底层邻接。
        // 否则以底层 out_neighbors(node) 为候选，交给 SubgraphNodes::next 筛选；
        // 不存在起点由底层保证为空，不要求额外边能力。
        self.inner_out_neighbors(node)
    }
}

impl<G: OutEdges + EdgeEndpoints, N: Selection<G::NodeId>, S: Selection<G::EdgeId>> OutNeighbors
    for Subgraph<G, N, SelectedEdges<S>>
{
    type OutNeighbors<'a>
        = crate::view::EdgeNeighbors<'a, Self, <Self as OutEdges>::OutEdges<'a>>
    where
        Self: 'a;
    /// node：查询起点；隐藏或不存在为空，可见邻居保持重复及底层顺序。
    fn out_neighbors(&self, node: Self::NodeId) -> Self::OutNeighbors<'_> {
        // 设计已确认：起点短路与边筛选复用 Subgraph::out_edges；
        // 其结果交给 view::EdgeNeighbors::next，取当前方向目标端点作为出邻居。
        self.inner_out_neighbors(node)
    }
}

impl<G: InNeighbors, N: Selection<G::NodeId>> InNeighbors for Subgraph<G, N, AllEdges> {
    type InNeighbors<'a>
        = SubgraphNodes<'a, N, G::InNeighbors<'a>>
    where
        Self: 'a;
    /// node：查询起点；隐藏或不存在为空，可见邻居保持重复及底层顺序。
    fn in_neighbors(&self, node: Self::NodeId) -> Self::InNeighbors<'_> {
        // 设计已确认：复用 Subgraph<G, N, AllEdges>::out_neighbors 的起点短路流程；
        // 差异仅为候选取底层 in_neighbors(node)，仍由 SubgraphNodes::next 筛选。
        self.inner_in_neighbors(node)
    }
}

impl<G: InEdges + EdgeEndpoints, N: Selection<G::NodeId>, S: Selection<G::EdgeId>> InNeighbors
    for Subgraph<G, N, SelectedEdges<S>>
{
    type InNeighbors<'a>
        = crate::view::EdgeNeighbors<'a, Self, <Self as InEdges>::InEdges<'a>>
    where
        Self: 'a;
    /// node：查询起点；隐藏或不存在为空，可见邻居保持重复及底层顺序。
    fn in_neighbors(&self, node: Self::NodeId) -> Self::InNeighbors<'_> {
        // 设计已确认：复用 Subgraph<G, N, SelectedEdges<S>>::out_neighbors 的组合流程；
        // 差异为调用 Subgraph::in_edges，EdgeNeighbors::next 取源端点作为入邻居。
        self.inner_in_neighbors(node)
    }
}
