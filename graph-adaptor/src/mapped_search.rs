//! 数据映射视图的谓词扫描；同步准备阶段完成读取，错误不推迟到身份迭代。

impl<G, F, Q> graph_core::AdjacentEdgeSearch<Q> for MapNodes<G, F>
where
    G: graph_core::GraphBase,
    MapNodes<G, F>: graph_core::OutEdges
        + graph_core::InEdges
        + EdgeAccess
        + graph_core::GraphBase<NodeId = G::NodeId, EdgeId = G::EdgeId>,
    Q: Fn(&<MapNodes<G, F> as EdgeAccess>::Edge) -> bool + ?Sized,
{
    type Error = MappedSearchError<G::NodeId, G::EdgeId>;
    type Iter<'a>
        = std::vec::IntoIter<G::EdgeId>
    where
        Self: 'a,
        Q: 'a;
    /// # 用途
    /// self 为稳定映射视图；anchor 为本视图节点；direction 限定相邻范围；query 只读判断当前视图边值。
    /// 仅枚举 direction 对应的局部邻接，不以全图边搜索代替；不存在或不可见锚点返回空结果，不读取节点模型。
    /// 每个不同候选边只访问、映射（若该侧映射）和判断一次，Both 合并入出边身份，自环一次，平行边分别保留。
    /// 顺序由底层邻接枚举及合并策略决定，不保证方向间排序；不复用原模型索引、不缓存映射值。
    /// 同步准备阶段收集全部匹配 ID，已枚举边无法访问返回 MissingEdge 并释放部分结果，不当作不匹配。
    /// 成功迭代不再读取；后续访问重新映射。使用期拓扑、属性、mapper 和 query 须稳定，不修改图，panic 原样传播。
    fn search_adjacent_edges<'a>(
        &'a self,
        anchor: G::NodeId,
        direction: graph_core::EdgeDirection,
        query: &'a Q,
    ) -> Result<Self::Iter<'a>, Self::Error> {
        // 设计已确认：按 direction 从本视图打开局部出边/入边；Both 在读取前按边身份合并，重复边不重读、不重判。
        // 对每个唯一候选读取本视图边对象；缺失时丢弃部分集合并报 MissingEdge，匹配只保存 ID，立即释放对象。
        // 候选全部处理完成才返回身份迭代器；不读取锚点模型或扫描全图，不对不同锚点输入作跨搜索去重。
        self.mapped_predicate_search_adjacent_inner(anchor, direction, query)
    }
}

impl<G, F, Q> graph_core::AdjacentEdgeSearch<Q> for MapEdges<G, F>
where
    G: graph_core::GraphBase,
    MapEdges<G, F>: graph_core::OutEdges
        + graph_core::InEdges
        + EdgeAccess
        + graph_core::GraphBase<NodeId = G::NodeId, EdgeId = G::EdgeId>,
    Q: Fn(&<MapEdges<G, F> as EdgeAccess>::Edge) -> bool + ?Sized,
{
    type Error = MappedSearchError<G::NodeId, G::EdgeId>;
    type Iter<'a>
        = std::vec::IntoIter<G::EdgeId>
    where
        Self: 'a,
        Q: 'a;
    /// # 用途
    /// self 为稳定映射视图；anchor 为本视图节点；direction 限定相邻范围；query 只读判断当前视图边值。
    /// 仅枚举 direction 对应的局部邻接，不以全图边搜索代替；不存在或不可见锚点返回空结果，不读取节点模型。
    /// 每个不同候选边只访问、映射（若该侧映射）和判断一次，Both 合并入出边身份，自环一次，平行边分别保留。
    /// 顺序由底层邻接枚举及合并策略决定，不保证方向间排序；不复用原模型索引、不缓存映射值。
    /// 同步准备阶段收集全部匹配 ID，已枚举边无法访问返回 MissingEdge 并释放部分结果，不当作不匹配。
    /// 成功迭代不再读取；后续访问重新映射。使用期拓扑、属性、mapper 和 query 须稳定，不修改图，panic 原样传播。
    fn search_adjacent_edges<'a>(
        &'a self,
        anchor: G::NodeId,
        direction: graph_core::EdgeDirection,
        query: &'a Q,
    ) -> Result<Self::Iter<'a>, Self::Error> {
        // 设计已确认：按 direction 从本视图打开局部出边/入边；Both 在读取前按边身份合并，重复边不重读、不重判。
        // 对每个唯一候选读取本视图边对象；缺失时丢弃部分集合并报 MissingEdge，匹配只保存 ID，立即释放对象。
        // 候选全部处理完成才返回身份迭代器；不读取锚点模型或扫描全图，不对不同锚点输入作跨搜索去重。
        self.mapped_predicate_search_adjacent_inner(anchor, direction, query)
    }
}
#[path = "mapped_search_inner.rs"]
mod mapped_search_inner;
use crate::{MapEdges, MapNodes};
use graph_core::{EdgeAccess, EdgeIds, EdgeSearch, NodeAccess, NodeIds, NodeSearch};
/// # 用途
/// 映射视图已枚举身份却无法访问时的一致性错误，不作为谓词不匹配处理。
#[derive(Debug, PartialEq, Eq)]
pub enum MappedSearchError<N, E> {
    /// 已枚举的节点无法取得访问对象。
    MissingNode(
        /// 原节点身份。
        N,
    ),
    /// 已枚举的边无法取得访问对象。
    MissingEdge(
        /// 原边身份。
        E,
    ),
}
impl<G, F, Q> NodeSearch<Q> for MapNodes<G, F>
where
    G: graph_core::GraphBase,
    MapNodes<G, F>:
        NodeIds + NodeAccess + graph_core::GraphBase<NodeId = G::NodeId, EdgeId = G::EdgeId>,
    Q: Fn(&<MapNodes<G, F> as NodeAccess>::Node) -> bool + ?Sized,
{
    type Error = MappedSearchError<G::NodeId, G::EdgeId>;
    type Iter<'a>
        = std::vec::IntoIter<G::NodeId>
    where
        Self: 'a,
        Q: 'a;
    /// # 用途
    /// self 为稳定数据映射视图，query 只读判断当前视图节点值，而非映射前模型。
    /// 准备阶段按身份枚举顺序扫描并收集匹配 ID，每候选访问一次、谓词一次；映射侧每次访问映射一次。
    /// 不使用原模型索引，不排序、不隐式去重；后续属性读取重新映射，不缓存值。
    /// 已枚举对象缺失返回 MissingNode 并释放部分结果，不当作不匹配；成功迭代阶段不再读取。
    /// 使用期拓扑、属性及 mapper 须稳定；不修改图，谓词或映射 panic 原样传播。
    fn search_nodes<'a>(&'a self, query: &'a Q) -> Result<Self::Iter<'a>, Self::Error> {
        // 设计已确认：从本视图枚举候选，逐项取得本视图访问对象；None 报类型化缺失并放弃全部匹配。
        // 借就绪值调用 query，匹配记录 ID；每次判定后释放对象，全部完成才交付身份迭代器。
        self.mapped_predicate_search_nodes_inner(query)
    }
}
impl<G, F, Q> EdgeSearch<Q> for MapNodes<G, F>
where
    G: graph_core::GraphBase,
    MapNodes<G, F>:
        EdgeIds + EdgeAccess + graph_core::GraphBase<NodeId = G::NodeId, EdgeId = G::EdgeId>,
    Q: Fn(&<MapNodes<G, F> as EdgeAccess>::Edge) -> bool + ?Sized,
{
    type Error = MappedSearchError<G::NodeId, G::EdgeId>;
    type Iter<'a>
        = std::vec::IntoIter<G::EdgeId>
    where
        Self: 'a,
        Q: 'a;
    /// # 用途
    /// self 为稳定数据映射视图，query 只读判断当前视图边值，而非映射前模型。
    /// 准备阶段按身份枚举顺序扫描并收集匹配 ID，每候选访问一次、谓词一次；映射侧每次访问映射一次。
    /// 不使用原模型索引，不排序、不隐式去重；后续属性读取重新映射，不缓存值。
    /// 已枚举对象缺失返回 MissingEdge 并释放部分结果，不当作不匹配；成功迭代阶段不再读取。
    /// 使用期拓扑、属性及 mapper 须稳定；不修改图，谓词或映射 panic 原样传播。
    fn search_edges<'a>(&'a self, query: &'a Q) -> Result<Self::Iter<'a>, Self::Error> {
        // 设计已确认：从本视图枚举候选，逐项取得本视图访问对象；None 报类型化缺失并放弃全部匹配。
        // 借就绪值调用 query，匹配记录 ID；每次判定后释放对象，全部完成才交付身份迭代器。
        self.mapped_predicate_search_edges_inner(query)
    }
}
impl<G, F, Q> NodeSearch<Q> for MapEdges<G, F>
where
    G: graph_core::GraphBase,
    MapEdges<G, F>:
        NodeIds + NodeAccess + graph_core::GraphBase<NodeId = G::NodeId, EdgeId = G::EdgeId>,
    Q: Fn(&<MapEdges<G, F> as NodeAccess>::Node) -> bool + ?Sized,
{
    type Error = MappedSearchError<G::NodeId, G::EdgeId>;
    type Iter<'a>
        = std::vec::IntoIter<G::NodeId>
    where
        Self: 'a,
        Q: 'a;
    /// # 用途
    /// self 为稳定数据映射视图，query 只读判断当前视图节点值，而非映射前模型。
    /// 准备阶段按身份枚举顺序扫描并收集匹配 ID，每候选访问一次、谓词一次；映射侧每次访问映射一次。
    /// 不使用原模型索引，不排序、不隐式去重；后续属性读取重新映射，不缓存值。
    /// 已枚举对象缺失返回 MissingNode 并释放部分结果，不当作不匹配；成功迭代阶段不再读取。
    /// 使用期拓扑、属性及 mapper 须稳定；不修改图，谓词或映射 panic 原样传播。
    fn search_nodes<'a>(&'a self, query: &'a Q) -> Result<Self::Iter<'a>, Self::Error> {
        // 设计已确认：从本视图枚举候选，逐项取得本视图访问对象；None 报类型化缺失并放弃全部匹配。
        // 借就绪值调用 query，匹配记录 ID；每次判定后释放对象，全部完成才交付身份迭代器。
        self.mapped_predicate_search_nodes_inner(query)
    }
}
impl<G, F, Q> EdgeSearch<Q> for MapEdges<G, F>
where
    G: graph_core::GraphBase,
    MapEdges<G, F>:
        EdgeIds + EdgeAccess + graph_core::GraphBase<NodeId = G::NodeId, EdgeId = G::EdgeId>,
    Q: Fn(&<MapEdges<G, F> as EdgeAccess>::Edge) -> bool + ?Sized,
{
    type Error = MappedSearchError<G::NodeId, G::EdgeId>;
    type Iter<'a>
        = std::vec::IntoIter<G::EdgeId>
    where
        Self: 'a,
        Q: 'a;
    /// # 用途
    /// self 为稳定数据映射视图，query 只读判断当前视图边值，而非映射前模型。
    /// 准备阶段按身份枚举顺序扫描并收集匹配 ID，每候选访问一次、谓词一次；映射侧每次访问映射一次。
    /// 不使用原模型索引，不排序、不隐式去重；后续属性读取重新映射，不缓存值。
    /// 已枚举对象缺失返回 MissingEdge 并释放部分结果，不当作不匹配；成功迭代阶段不再读取。
    /// 使用期拓扑、属性及 mapper 须稳定；不修改图，谓词或映射 panic 原样传播。
    fn search_edges<'a>(&'a self, query: &'a Q) -> Result<Self::Iter<'a>, Self::Error> {
        // 设计已确认：从本视图枚举候选，逐项取得本视图访问对象；None 报类型化缺失并放弃全部匹配。
        // 借就绪值调用 query，匹配记录 ID；每次判定后释放对象，全部完成才交付身份迭代器。
        self.mapped_predicate_search_edges_inner(query)
    }
}
