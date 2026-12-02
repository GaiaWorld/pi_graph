//! 消费 self 的组合入口；不强制统一 GraphView 基类。
#[path = "adapt_ext_inner.rs"]
mod adapt_ext_inner;
use crate::mapped::{MapEdges, MapNodes, ValueMapper};
use crate::selection::{AllEdges, Predicate, SelectedEdges, Selection};
use crate::subgraph::Subgraph;
use crate::view::{EdgeFiltered, Reversed};
use crate::{EdgeAccess, GraphBase, NodeAccess};

/// 所有图的只读组合入口；self 可为 &G 或已有适配器，返回值拥有中间层。
/// 构造不复制底层图；仅 map_ids 改变对外身份表示，不创建存储身份。
/// 能力按具体适配器逐项传播，不自动暴露修改接口。
pub trait GraphAdaptExt: GraphBase + Sized {
    /// # 用途
    /// self 为支持异步节点访问的图，mapper 同步借就绪数据产生独立值，不得借临时输入逃逸。
    /// 构造只转移 self 和 mapper，不 await、不读取、不执行映射；返回现有 MapNodes。
    /// 属性读取时才映射，所需 Send/Sync 约束由返回视图的异步能力要求，不额外授予写能力。
    fn async_map_nodes<F>(self, mapper: F) -> MapNodes<Self, F>
    where
        Self: crate::AsyncNodeAccess,
        F: ValueMapper<<Self as crate::AsyncNodeAccess>::Node>,
    {
        adapt_ext_inner::async_map_nodes(self, mapper)
    }
    /// # 用途
    /// self 为支持异步边访问的图，mapper 同步借就绪数据产生独立值，不得借临时输入逃逸。
    /// 构造只转移 self 和 mapper，不 await、不读取、不执行映射；返回现有 MapEdges。
    /// 属性读取时才映射，所需 Send/Sync 约束由返回视图的异步能力要求，不额外授予写能力。
    fn async_map_edges<F>(self, mapper: F) -> MapEdges<Self, F>
    where
        Self: crate::AsyncEdgeAccess,
        F: ValueMapper<<Self as crate::AsyncEdgeAccess>::Edge>,
    {
        adapt_ext_inner::async_map_edges(self, mapper)
    }

    /// nodes、edges：覆盖当前可见元素的稳定双向映射；构造不验证全图，不复制数据。
    /// 对外 ID 类型会改变，拓扑不变；已有元素无法转换是契约违例，不静默过滤。
    fn map_ids<
        NM: crate::map_ids::IdMapping<Self::NodeId>,
        EM: crate::map_ids::IdMapping<Self::EdgeId>,
    >(
        self,
        nodes: NM,
        edges: EM,
    ) -> crate::map_ids::MapIds<Self, NM, EM> {
        adapt_ext_inner::map_ids(self, nodes, edges)
    }
    /// nodes：节点集合或选择策略，须在遍历期间稳定；构造惰性节点诱导子图。
    fn subgraph<N: Selection<Self::NodeId>>(self, nodes: N) -> Subgraph<Self, N, AllEdges> {
        adapt_ext_inner::subgraph(self, nodes)
    }
    /// nodes、edges：节点/边身份策略；可见边还要求双端点可见，不求值或复制图。
    fn subgraph_with_edges<N: Selection<Self::NodeId>, E: Selection<Self::EdgeId>>(
        self,
        nodes: N,
        edges: E,
    ) -> Subgraph<Self, N, SelectedEdges<E>> {
        adapt_ext_inner::subgraph_with_edges(self, nodes, edges)
    }
    /// predicate：稳定节点 ID 谓词，等同 subgraph(Predicate { predicate })。
    fn filter_nodes<F: Fn(Self::NodeId) -> bool>(
        self,
        predicate: F,
    ) -> Subgraph<Self, Predicate<F>, AllEdges> {
        adapt_ext_inner::filter_nodes(self, predicate)
    }
    /// predicate：稳定边 ID 谓词，须接受任意 ID（包括不存在的边）；true 不证明存在。
    /// 保留全部节点，不隐含 EdgeAccess 要求；权重谓词须将缺失访问处理为 false。
    fn filter_edges<F: Fn(Self::EdgeId) -> bool>(self, predicate: F) -> EdgeFiltered<Self, F> {
        adapt_ext_inner::filter_edges(self, predicate)
    }
    /// 反转当前视图方向，拥有中间层；数据与身份不变。
    fn reversed(self) -> Reversed<Self> {
        adapt_ext_inner::reversed(self)
    }
    /// mapper：借用节点数据计算独立值，不得借用本次输入逃逸；不提供可写能力。
    fn map_nodes<F: ValueMapper<Self::Node>>(self, mapper: F) -> MapNodes<Self, F>
    where
        Self: NodeAccess,
    {
        adapt_ext_inner::map_nodes(self, mapper)
    }
    /// mapper：借用边数据计算独立值；保留当前方向端点，Guard 只在计算期间持有。
    fn map_edges<F: ValueMapper<Self::Edge>>(self, mapper: F) -> MapEdges<Self, F>
    where
        Self: EdgeAccess,
    {
        adapt_ext_inner::map_edges(self, mapper)
    }
}
impl<G: GraphBase> GraphAdaptExt for G {}
