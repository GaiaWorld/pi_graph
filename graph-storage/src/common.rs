//! 共用协议入口、访问集合、错误和借用迭代定义；批次主流程位于 crate::batch。
use fixedbitset::FixedBitSet;
use graph_core::*;
use pi_slotmap::Key;
use std::{fmt, marker::PhantomData};

/// 普通图的拓扑编辑错误；失败不修改图。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GraphError {
    /// 插入边时至少一个端点不存在。
    MissingEndpoint,
    /// 同一图的拓扑版本已经耗尽，拒绝继续编辑。
    VersionExhausted,
}
impl fmt::Display for GraphError {
    /// f 为格式化器；写出既有英文错误文本，返回写入结果/错误，不修改图。
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::MissingEndpoint => "edge endpoint does not exist",
            Self::VersionExhausted => "graph topology version exhausted",
        })
    }
}
impl std::error::Error for GraphError {}

/// 不借用图的槽位位图，适用于同一稳定拓扑内的有效代际键。
pub struct SlotVisitMap<K> {
    /// 稳定拓扑内按槽位索引的访问位图；不保存代际。
    bits: FixedBitSet,
    /// 绑定节点键类型的零大小标记，不拥有图。
    marker: PhantomData<K>,
}
impl<K: Key> SlotVisitMap<K> {
    /// bound 为稳定拓扑的节点索引上界；返回独立清零位图，无图副作用。
    pub(crate) fn new(bound: usize) -> Self {
        Self {
            bits: FixedBitSet::with_capacity(bound),
            marker: PhantomData,
        }
    }
}
impl<K: Key> VisitMap<K> for SlotVisitMap<K> {
    /// node 为同一稳定拓扑内有效节点/索引；置位并返回是否首次访问，不校验代际；越界遵循 FixedBitSet::put 的 panic。
    fn visit(&mut self, node: K) -> bool {
        !self.bits.put(node.data().index() as usize)
    }
    /// node 为同一稳定拓扑内节点/索引；返回访问位，越界为 false，不修改状态。
    fn is_visited(&self, node: K) -> bool {
        self.bits.contains(node.data().index() as usize)
    }
}

/// 不借用图的紧凑位置位图；拓扑改变后须重新创建。
pub struct VecVisitMap(
    /// 当前紧凑节点索引的访问位；拓扑改变后必须重建。
    pub(crate) FixedBitSet,
);
impl VecVisitMap {
    /// bound 为稳定拓扑的节点索引上界；返回独立清零位图，无图副作用。
    pub(crate) fn new(bound: usize) -> Self {
        Self(FixedBitSet::with_capacity(bound))
    }
}
impl VisitMap<usize> for VecVisitMap {
    /// node 为同一稳定拓扑内有效节点/索引；置位并返回是否首次访问，不校验代际；越界遵循 FixedBitSet::put 的 panic。
    fn visit(&mut self, node: usize) -> bool {
        !self.0.put(node)
    }
    /// node 为同一稳定拓扑内节点/索引；返回访问位，越界为 false，不修改状态。
    fn is_visited(&self, node: usize) -> bool {
        self.0.contains(node)
    }
}

/// 沿有向关联边迭代邻居；平行边产生重复身份。
pub struct Neighbors<'a, G: OutEdges + InEdges + EdgeEndpoints> {
    /// 共享借用的图；拓扑固定但权重可有内部可变性。
    graph: &'a G,
    /// 剩余关联边迭代，保持方向、顺序和重复项。
    edges: DirectionEdges<'a, G>,
}
/// 邻居投影方向；载荷保存对应的剩余边迭代。
enum DirectionEdges<'a, G: OutEdges + InEdges + 'a> {
    /// 出边分支，投影目标节点。
    Out(
        /// 借用图的剩余出边。
        G::OutEdges<'a>,
    ),
    /// 入边分支，投影源节点。
    In(
        /// 借用图的剩余入边。
        G::InEdges<'a>,
    ),
}
impl<'a, G: OutEdges + InEdges + EdgeEndpoints> Neighbors<'a, G> {
    /// graph 为借用图，node 为起点；返回按出边顺序投影目标的迭代器，失效节点为空，无图副作用。
    pub(crate) fn outgoing(graph: &'a G, node: G::NodeId) -> Self {
        Self {
            graph,
            edges: DirectionEdges::Out(graph.out_edges(node)),
        }
    }
    /// graph 为借用图，node 为终点；返回按入边顺序投影源的迭代器，失效节点为空，无图副作用。
    pub(crate) fn incoming(graph: &'a G, node: G::NodeId) -> Self {
        Self {
            graph,
            edges: DirectionEdges::In(graph.in_edges(node)),
        }
    }
}
impl<G: OutEdges + InEdges + EdgeEndpoints> Iterator for Neighbors<'_, G> {
    type Item = G::NodeId;
    /// self 为剩余迭代状态；返回下一匹配身份或 None，保持底层顺序和重复项，仅推进迭代器；谓词/不变量 panic 原样传播。
    fn next(&mut self) -> Option<Self::Item> {
        match &mut self.edges {
            DirectionEdges::Out(edges) => edges
                .next()
                .map(|id| self.graph.endpoints(id).expect("live adjacency").1),
            DirectionEdges::In(edges) => edges
                .next()
                .map(|id| self.graph.endpoints(id).expect("live adjacency").0),
        }
    }
}

/// 批前身份映射的真实生产状态；四张表仅保存本批引用的活身份。
/// 删除同步移除两向记录，搬移保持互逆，不扫描全图。
pub(crate) struct BatchIds<N, E> {
    /// 批前节点身份到当前位置的映射，仅含本批引用的活节点，与 node_origins 互逆。
    pub(crate) nodes: std::collections::HashMap<N, N>,
    /// 批前边身份到当前位置的映射，仅含本批引用的活边，与 edge_origins 互逆。
    pub(crate) edges: std::collections::HashMap<E, E>,
    /// 当前节点身份到批前身份的反查；与 nodes 互逆。
    node_origins: std::collections::HashMap<N, N>,
    /// 当前边身份到批前身份的反查；与 edges 互逆。
    edge_origins: std::collections::HashMap<E, E>,
}
impl<N: Copy + Eq + std::hash::Hash, E: Copy + Eq + std::hash::Hash> BatchIds<N, E> {
    /// from 为旧当前位置，to 为搬移后节点身份；同步两向映射，未跟踪 from 无操作，前提 to 不对应其他活节点，无返回值。
    pub(crate) fn relocate_node(&mut self, from: N, to: N) {
        if let Some(origin) = self.node_origins.remove(&from) {
            self.nodes.insert(origin, to);
            self.node_origins.insert(to, origin);
        }
    }
    /// from 为旧当前位置，to 为搬移后边身份；同步两向映射，未跟踪 from 无操作，前提 to 不对应其他活边，无返回值。
    pub(crate) fn relocate_edge(&mut self, from: E, to: E) {
        if let Some(origin) = self.edge_origins.remove(&from) {
            self.edges.insert(origin, to);
            self.edge_origins.insert(to, origin);
        }
    }
    /// graph 为批前图，edits 为输入借用；返回仅含被引用且当前有效身份的互逆映射，重复引用合并，不扫描全图、不修改图。
    pub(crate) fn new<G>(graph: &G, edits: &[BatchOperation<G>]) -> Self
    where
        G: GraphBatchEdit<NodeId = N, EdgeId = E> + NodeAccess + EdgeAccess,
    {
        Self::new_inner(graph, edits)
    }
    /// id 为已删除当前身份；只移除两向记录，未跟踪身份移除幂等；搬移须另传完整新身份给 relocate_node。
    pub(crate) fn remove_node(&mut self, id: N) {
        if let Some(origin) = self.node_origins.remove(&id) {
            self.nodes.remove(&origin);
        }
    }
    /// id 为已删除当前身份；只移除两向记录，未跟踪身份移除幂等；搬移须另传完整新身份给 relocate_edge。
    pub(crate) fn remove_edge(&mut self, id: E) {
        if let Some(origin) = self.edge_origins.remove(&id) {
            self.edges.remove(&origin);
        }
    }
}

/// 以权重谓词扫描存储的节点查询迭代器；按节点枚举顺序，惰性读取当前权重。
pub struct NodeMatches<'a, G: NodeIds + NodeAccess, Q: ?Sized> {
    /// 共享借用的图；拓扑固定但权重可有内部可变性。
    pub(crate) graph: &'a G,
    /// 共享借用的权重谓词；惰性求值，panic 原样传播。
    pub(crate) query: &'a Q,
    /// 按底层顺序推进的剩余身份迭代器。
    pub(crate) ids: G::NodeIds<'a>,
}
impl<G: NodeIds + NodeAccess, Q: Fn(&G::Node) -> bool + ?Sized> Iterator for NodeMatches<'_, G, Q> {
    type Item = G::NodeId;
    /// self 为剩余迭代状态；返回下一匹配身份或 None，保持底层顺序和重复项，仅推进迭代器；谓词/不变量 panic 原样传播。
    fn next(&mut self) -> Option<Self::Item> {
        self.ids.find(|id| {
            self.graph
                .node(*id)
                .is_some_and(|node| (self.query)(node.weight()))
        })
    }
}
/// 以权重谓词扫描存储的边查询迭代器；不维护需要额外失效处理的属性缓存。
pub struct EdgeMatches<'a, G: EdgeIds + EdgeAccess, Q: ?Sized> {
    /// 共享借用的图；拓扑固定但权重可有内部可变性。
    pub(crate) graph: &'a G,
    /// 共享借用的权重谓词；惰性求值，panic 原样传播。
    pub(crate) query: &'a Q,
    /// 按底层顺序推进的剩余身份迭代器。
    pub(crate) ids: G::EdgeIds<'a>,
}
impl<G: EdgeIds + EdgeAccess, Q: Fn(&G::Edge) -> bool + ?Sized> Iterator for EdgeMatches<'_, G, Q> {
    type Item = G::EdgeId;
    /// self 为剩余迭代状态；返回下一匹配身份或 None，保持底层顺序和重复项，仅推进迭代器；谓词/不变量 panic 原样传播。
    fn next(&mut self) -> Option<Self::Item> {
        self.ids.find(|id| {
            self.graph
                .edge(*id)
                .is_some_and(|edge| (self.query)(edge.weight()))
        })
    }
}

#[macro_use]
#[path = "common_inner.rs"]
mod common_inner;
