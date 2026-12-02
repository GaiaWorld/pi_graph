//! 条件搜索与可见身份取交集，须由调用方显式保证选择无关。
//!
//! 原条件不能绕过选择无关包装用于边过滤视图：
//! ```compile_fail
//! use graph_adaptor::EdgeFiltered;
//! use graph_core::{GraphBase,NodeSearch};
//! fn unwrapped<G,F,Q:?Sized>(view:&EdgeFiltered<G,F>,condition:&Q)
//! where G:NodeSearch<Q>,F:Fn(G::EdgeId)->bool {
//!     let _=NodeSearch::search_nodes(view,condition);
//! }
//! ```
//! 节点诱导子图也不能直接透传原条件：
//! ```compile_fail
//! use graph_adaptor::{Subgraph,Selection};
//! use graph_core::{GraphBase,NodeSearch};
//! fn unwrapped<G,N,E,Q:?Sized>(view:&Subgraph<G,N,E>,condition:&Q)
//! where G:NodeSearch<Q>,N:Selection<G::NodeId>,E:Selection<G::EdgeId> {
//!     let _=NodeSearch::search_nodes(view,condition);
//! }
//! ```
#[path = "filtered_search_inner.rs"]
mod filtered_search_inner;
use crate::selection::Selection;
use crate::{EdgeFiltered, Subgraph};
use graph_core::{AdjacentEdgeSearch, EdgeDirection, EdgeEndpoints, EdgeSearch, NodeSearch};
/// # 用途
/// 声明本视图搜索等价于底层搜索结果与可见身份取交集，保持底层相对顺序。
/// 纯属性比较、不截断排序适用；度数、可达性、聚合及全局 top-k 通常不满足。
/// 不自动验证或转换条件；声明错误可能漏匹配，与方向无关是独立的语义保证。
pub struct SelectionIndependent<'q, Q: ?Sized> {
    /// 条件借用，覆盖整个搜索使用期；相关属性与选择须保持稳定。
    condition: &'q Q,
}
impl<'q, Q: ?Sized> SelectionIndependent<'q, Q> {
    /// # 用途
    /// condition 必须满足在当前过滤视图中的取交集等价关系，构造不搜索或验证。
    /// 不复制条件、不分配、不把局部限额变成视图内限额；应在过滤后另用 take。
    pub fn new(condition: &'q Q) -> Self {
        Self::new_inner(condition)
    }
}
impl<'q, G, F, Q: ?Sized> NodeSearch<SelectionIndependent<'q, Q>> for EdgeFiltered<G, F>
where
    G: NodeSearch<Q>,
    F: Fn(G::EdgeId) -> bool,
{
    type Error = G::Error;
    type Iter<'a>
        = G::Iter<'a>
    where
        Self: 'a,
        SelectionIndependent<'q, Q>: 'a;
    /// # 用途
    /// self 为稳定过滤视图，condition 保证底层匹配再取可见交集等价；创建时调用底层准备搜索，错误原样返回。
    /// 边过滤保留所有节点，复用底层搜索结果。
    /// 不额外排序或去重，不把底层限额改为视图内限额；使用期间拓扑、属性及选择须稳定。
    fn search_nodes<'a>(
        &'a self,
        condition: &'a SelectionIndependent<'q, Q>,
    ) -> Result<Self::Iter<'a>, Self::Error> {
        // 设计已确认：将原条件交给底层 search_nodes。
        // 准备失败原样返回；成功原样返回节点迭代器，不求值边谓词。
        self.edge_filtered_search_nodes_inner(condition)
    }
}
impl<'q, G, F, Q: ?Sized> EdgeSearch<SelectionIndependent<'q, Q>> for EdgeFiltered<G, F>
where
    G: EdgeSearch<Q>,
    F: Fn(G::EdgeId) -> bool,
{
    type Error = G::Error;
    type Iter<'a>
        = crate::view::FilterEdges<'a, G::Iter<'a>, F>
    where
        Self: 'a,
        SelectionIndependent<'q, Q>: 'a;
    /// # 用途
    /// self 为稳定过滤视图，condition 保证底层匹配再取可见交集等价；创建时调用底层准备搜索，错误原样返回。
    /// 边候选按本视图边谓词筛选，不重新执行条件。
    /// 不额外排序或去重，不把底层限额改为视图内限额；使用期间拓扑、属性及选择须稳定。
    fn search_edges<'a>(
        &'a self,
        condition: &'a SelectionIndependent<'q, Q>,
    ) -> Result<Self::Iter<'a>, Self::Error> {
        // 设计已确认：将原条件交给底层 search_edges。
        // 准备失败原样返回；成功包装现有可见性迭代器，保留相对顺序与身份唯一性。
        self.edge_filtered_search_edges_inner(condition)
    }
}
impl<'q, G, F, Q: ?Sized> AdjacentEdgeSearch<SelectionIndependent<'q, Q>> for EdgeFiltered<G, F>
where
    G: AdjacentEdgeSearch<Q>,
    F: Fn(G::EdgeId) -> bool,
{
    type Error = G::Error;
    type Iter<'a>
        = crate::view::FilterEdges<'a, G::Iter<'a>, F>
    where
        Self: 'a,
        SelectionIndependent<'q, Q>: 'a;
    /// # 用途
    /// self 为稳定过滤视图，condition 保证底层匹配再取可见交集等价；anchor 为本视图节点，direction 为当前视图方向。
    /// 边候选按本视图边谓词筛选，不重新执行条件。
    /// 不额外排序或去重，不把底层限额改为视图内限额；使用期间拓扑、属性及选择须稳定。
    fn search_adjacent_edges<'a>(
        &'a self,
        anchor: Self::NodeId,
        direction: EdgeDirection,
        condition: &'a SelectionIndependent<'q, Q>,
    ) -> Result<Self::Iter<'a>, Self::Error> {
        // 设计已确认：将原条件交给底层 search_adjacent_edges。
        // 准备失败原样返回；成功包装现有可见性迭代器，保留相对顺序与身份唯一性。
        self.edge_filtered_search_adjacent_edges_inner(anchor, direction, condition)
    }
}
impl<'q, G, N, E, Q: ?Sized> NodeSearch<SelectionIndependent<'q, Q>> for Subgraph<G, N, E>
where
    G: NodeSearch<Q>,
    N: Selection<G::NodeId>,
    E: Selection<G::EdgeId>,
{
    type Error = G::Error;
    type Iter<'a>
        = crate::subgraph::SubgraphNodes<'a, N, G::Iter<'a>>
    where
        Self: 'a,
        SelectionIndependent<'q, Q>: 'a;
    /// # 用途
    /// self 为稳定过滤视图，condition 保证底层匹配再取可见交集等价；创建时调用底层准备搜索，错误原样返回。
    /// 节点候选按节点选择筛选，不再读取权重。
    /// 不额外排序或去重，不把底层限额改为视图内限额；使用期间拓扑、属性及选择须稳定。
    fn search_nodes<'a>(
        &'a self,
        condition: &'a SelectionIndependent<'q, Q>,
    ) -> Result<Self::Iter<'a>, Self::Error> {
        // 设计已确认：将原条件交给底层 search_nodes。
        // 准备失败原样返回；成功包装现有可见性迭代器，保留相对顺序与身份唯一性。
        self.subgraph_search_nodes_inner(condition)
    }
}
impl<'q, G, N, E, Q: ?Sized> EdgeSearch<SelectionIndependent<'q, Q>> for Subgraph<G, N, E>
where
    G: EdgeSearch<Q> + EdgeEndpoints,
    N: Selection<G::NodeId>,
    E: Selection<G::EdgeId>,
{
    type Error = G::Error;
    type Iter<'a>
        = crate::subgraph::SubgraphEdges<'a, G, N, E, G::Iter<'a>>
    where
        Self: 'a,
        SelectionIndependent<'q, Q>: 'a;
    /// # 用途
    /// self 为稳定过滤视图，condition 保证底层匹配再取可见交集等价；创建时调用底层准备搜索，错误原样返回。
    /// 边候选须边选择通过且双端点可见；端点缺失跳过，沿用既有 SubgraphEdges 规则。
    /// 不额外排序或去重，不把底层限额改为视图内限额；使用期间拓扑、属性及选择须稳定。
    fn search_edges<'a>(
        &'a self,
        condition: &'a SelectionIndependent<'q, Q>,
    ) -> Result<Self::Iter<'a>, Self::Error> {
        // 设计已确认：将原条件交给底层 search_edges。
        // 准备失败原样返回；成功包装现有可见性迭代器，保留相对顺序与身份唯一性。
        self.subgraph_search_edges_inner(condition)
    }
}
impl<'q, G, N, E, Q: ?Sized> AdjacentEdgeSearch<SelectionIndependent<'q, Q>> for Subgraph<G, N, E>
where
    G: AdjacentEdgeSearch<Q> + EdgeEndpoints,
    N: Selection<G::NodeId>,
    E: Selection<G::EdgeId>,
{
    type Error = G::Error;
    type Iter<'a>
        = crate::subgraph::SubgraphEdges<'a, G, N, E, G::Iter<'a>>
    where
        Self: 'a,
        SelectionIndependent<'q, Q>: 'a;
    /// # 用途
    /// self 为稳定过滤视图，condition 保证底层匹配再取可见交集等价；anchor 为本视图节点，direction 为当前视图方向。
    /// 边候选须边选择通过且双端点可见；端点缺失跳过，沿用既有 SubgraphEdges 规则。
    /// 隐藏锚点直接返回空迭代器，不调用底层搜索；可见锚点由底层检查存在性。不额外排序或去重，不把底层限额改为视图内限额；使用期间拓扑、属性及选择须稳定。
    fn search_adjacent_edges<'a>(
        &'a self,
        anchor: Self::NodeId,
        direction: EdgeDirection,
        condition: &'a SelectionIndependent<'q, Q>,
    ) -> Result<Self::Iter<'a>, Self::Error> {
        // 设计已确认：先判断锚点节点选择；隐藏返回无候选的空过滤迭代器；否则将原条件交给底层 search_adjacent_edges。
        // 准备失败原样返回；成功包装现有可见性迭代器，保留相对顺序与身份唯一性。
        self.subgraph_search_adjacent_edges_inner(anchor, direction, condition)
    }
}
