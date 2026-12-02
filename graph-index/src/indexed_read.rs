//! 索引包装的只读能力，不暴露源图可写借用；拓扑读取不依赖索引 Ready。
#[path = "indexed_read_inner.rs"]
mod indexed_read_inner;
use crate::{collection::IndexCollection, IndexedGraph};
use graph_core::*;
impl<G, N, E> NodeIds for IndexedGraph<G, N, E>
where
    G: NodeIds,
    N: IndexCollection<G>,
    E: IndexCollection<G>,
{
    type NodeIds<'a>
        = G::NodeIds<'a>
    where
        Self: 'a;
    /// # 用途
    /// self 为稳定索引包装；枚举全部可见身份，每身份一次，顺序沿用源图。
    /// 不读取索引或权重，Invalid 不阻止枚举，不提供写旁路；借用受源图限制。
    fn node_ids(&self) -> Self::NodeIds<'_> {
        self.read_node_ids_inner()
    }
}
impl<G, N, E> EdgeIds for IndexedGraph<G, N, E>
where
    G: EdgeIds,
    N: IndexCollection<G>,
    E: IndexCollection<G>,
{
    type EdgeIds<'a>
        = G::EdgeIds<'a>
    where
        Self: 'a;
    /// # 用途
    /// self 为稳定索引包装；枚举全部可见身份，每身份一次，顺序沿用源图。
    /// 不读取索引或权重，Invalid 不阻止枚举，不提供写旁路；借用受源图限制。
    fn edge_ids(&self) -> Self::EdgeIds<'_> {
        self.read_edge_ids_inner()
    }
}

impl<G, N, E> NodePresence for IndexedGraph<G, N, E>
where
    G: GraphBase,
    N: IndexCollection<G>,
    E: IndexCollection<G>,
    G: NodePresence,
{
    /// # 用途
    /// self 为拥有源图的索引包装，id 为本图身份；只读语义及顺序同底层 NodePresence。
    /// 不使用索引，因此 Invalid 不阻止拓扑或原数据读取；缺失与代际失效沿用底层。
    /// 不修改图或索引，不暴露可写访问；与源图一致性和可共存限制相同。
    fn contains_node(&self, id: G::NodeId) -> bool {
        self.read_contains_node_inner(id)
    }
}
impl<G, N, E> NodeAccess for IndexedGraph<G, N, E>
where
    G: GraphBase,
    N: IndexCollection<G>,
    E: IndexCollection<G>,
    G: NodeAccess,
{
    type Node = G::Node;
    type NodeRef<'a>
        = G::NodeRef<'a>
    where
        Self: 'a;
    /// # 用途
    /// self 为拥有源图的索引包装，id 为本图身份；只读语义及顺序同底层 NodeAccess。
    /// 不使用索引，因此 Invalid 不阻止拓扑或原数据读取；缺失与代际失效沿用底层。
    /// 不修改图或索引，不暴露可写访问；与源图一致性和可共存限制相同。
    fn node(&self, id: G::NodeId) -> Option<Self::NodeRef<'_>> {
        self.read_node_inner(id)
    }
}
impl<G, N, E> EdgeAccess for IndexedGraph<G, N, E>
where
    G: GraphBase,
    N: IndexCollection<G>,
    E: IndexCollection<G>,
    G: EdgeAccess,
{
    type Edge = G::Edge;
    type EdgeRef<'a>
        = G::EdgeRef<'a>
    where
        Self: 'a;
    /// # 用途
    /// self 为拥有源图的索引包装，id 为本图身份；只读语义及顺序同底层 EdgeAccess。
    /// 不使用索引，因此 Invalid 不阻止拓扑或原数据读取；缺失与代际失效沿用底层。
    /// 不修改图或索引，不暴露可写访问；与源图一致性和可共存限制相同。
    fn edge(&self, id: G::EdgeId) -> Option<Self::EdgeRef<'_>> {
        self.read_edge_inner(id)
    }
}
impl<G, N, E> EdgeEndpoints for IndexedGraph<G, N, E>
where
    G: GraphBase,
    N: IndexCollection<G>,
    E: IndexCollection<G>,
    G: EdgeEndpoints,
{
    /// # 用途
    /// self 为拥有源图的索引包装，edge 为本图身份；只读语义及顺序同底层 EdgeEndpoints。
    /// 不使用索引，因此 Invalid 不阻止拓扑或原数据读取；缺失与代际失效沿用底层。
    /// 不修改图或索引，不暴露可写访问；与源图一致性和可共存限制相同。
    fn endpoints(&self, edge: G::EdgeId) -> Option<(G::NodeId, G::NodeId)> {
        self.read_endpoints_inner(edge)
    }
}
impl<G, N, E> OutEdges for IndexedGraph<G, N, E>
where
    G: GraphBase,
    N: IndexCollection<G>,
    E: IndexCollection<G>,
    G: OutEdges,
{
    type OutEdges<'a>
        = G::OutEdges<'a>
    where
        Self: 'a;
    /// # 用途
    /// self 为拥有源图的索引包装，node 为本图身份；只读语义及顺序同底层 OutEdges。
    /// 不使用索引，因此 Invalid 不阻止拓扑或原数据读取；缺失与代际失效沿用底层。
    /// 不修改图或索引，不暴露可写访问；与源图一致性和可共存限制相同。
    fn out_edges(&self, node: G::NodeId) -> Self::OutEdges<'_> {
        self.read_out_edges_inner(node)
    }
}
impl<G, N, E> InEdges for IndexedGraph<G, N, E>
where
    G: GraphBase,
    N: IndexCollection<G>,
    E: IndexCollection<G>,
    G: InEdges,
{
    type InEdges<'a>
        = G::InEdges<'a>
    where
        Self: 'a;
    /// # 用途
    /// self 为拥有源图的索引包装，node 为本图身份；只读语义及顺序同底层 InEdges。
    /// 不使用索引，因此 Invalid 不阻止拓扑或原数据读取；缺失与代际失效沿用底层。
    /// 不修改图或索引，不暴露可写访问；与源图一致性和可共存限制相同。
    fn in_edges(&self, node: G::NodeId) -> Self::InEdges<'_> {
        self.read_in_edges_inner(node)
    }
}
impl<G, N, E> OutNeighbors for IndexedGraph<G, N, E>
where
    G: GraphBase,
    N: IndexCollection<G>,
    E: IndexCollection<G>,
    G: OutNeighbors,
{
    type OutNeighbors<'a>
        = G::OutNeighbors<'a>
    where
        Self: 'a;
    /// # 用途
    /// self 为拥有源图的索引包装，node 为本图身份；只读语义及顺序同底层 OutNeighbors。
    /// 不使用索引，因此 Invalid 不阻止拓扑或原数据读取；缺失与代际失效沿用底层。
    /// 不修改图或索引，不暴露可写访问；与源图一致性和可共存限制相同。
    fn out_neighbors(&self, node: G::NodeId) -> Self::OutNeighbors<'_> {
        self.read_out_neighbors_inner(node)
    }
}
