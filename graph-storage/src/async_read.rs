//! SparseGraph 的借用式稳定读取视图；异步接口不使内存读取产生真实 I/O。
#[path = "async_read_inner.rs"]
mod async_read_inner;
use crate::{SparseEdgeId, SparseGraph, SparseNodeId};
impl<N: Sync, E: Sync> graph_core::AsyncNodeIds for SparseAsyncRead<'_, N, E> {
    type Error = Infallible;
    type Cursor<'a>
        = SparseAsyncMatches<<SparseGraph<N, E> as graph_core::NodeIds>::NodeIds<'a>>
    where
        Self: 'a;
    /// # 用途
    /// self 为稳定 Sparse 视图，返回全部可见nodes的借用游标，每身份一次，不读取权重。
    /// 创建立即就绪，不扫描或物化结果；顺序同源图，推进与交付同次 poll 完成。
    fn node_ids(&self) -> impl Future<Output = Result<Self::Cursor<'_>, Infallible>> + Send {
        self.all_node_ids_inner()
    }
}
impl<N: Sync, E: Sync> graph_core::AsyncEdgeIds for SparseAsyncRead<'_, N, E> {
    type Error = Infallible;
    type Cursor<'a>
        = SparseAsyncMatches<<SparseGraph<N, E> as graph_core::EdgeIds>::EdgeIds<'a>>
    where
        Self: 'a;
    /// # 用途
    /// self 为稳定 Sparse 视图，返回全部可见edges的借用游标，每身份一次，不读取权重。
    /// 创建立即就绪，不扫描或物化结果；顺序同源图，推进与交付同次 poll 完成。
    fn edge_ids(&self) -> impl Future<Output = Result<Self::Cursor<'_>, Infallible>> + Send {
        self.all_edge_ids_inner()
    }
}

impl<N: Sync, E: Sync, Q: Fn(&E) -> bool + Sync + ?Sized> graph_query::AsyncAdjacentEdgeSearch<Q>
    for SparseAsyncRead<'_, N, E>
{
    type Error = Infallible;
    type Cursor<'a>
        = SparseAsyncMatches<crate::SparseAdjacentMatches<'a, N, E, Q>>
    where
        Self: 'a,
        Q: 'a;
    /// # 用途
    /// self 为稳定视图，anchor 为本图节点，direction 选范围，query 为借用同步谓词。
    /// 匹配和顺序同 SparseGraph 的 AdjacentEdgeSearch；创建不扫描，轮询立即就绪。
    /// 多游标与属性访问对象可共存；取消创建不执行谓词，推进取消遵循 SparseAsyncMatches。
    fn search_adjacent_edges<'a>(
        &'a self,
        anchor: SparseNodeId,
        direction: graph_query::EdgeDirection,
        query: &'a Q,
    ) -> impl Future<Output = Result<Self::Cursor<'a>, Infallible>> + Send + 'a {
        self.search_adjacent_edges_inner(anchor, direction, query)
    }
}

/// # 用途
/// 将 Sparse 同步惰性搜索迭代器适配为立即就绪游标，不缓存全图结果。
pub struct SparseAsyncMatches<I> {
    /// 借用稳定源图及谓词的匹配迭代器。
    matches: I,
    /// 首次耗尽后不再调用谓词。
    finished: bool,
}
impl<I: Iterator + Send> AsyncCursor for SparseAsyncMatches<I> {
    type Item = I::Item;
    type Error = Infallible;
    /// # 用途
    /// self 为惰性搜索进度；单次轮询扫描至下一匹配或耗尽，可能调用谓词多次。
    /// 无匹配为 None，之后持续耗尽；不预取，消费和交付同一次 poll 完成。
    /// 不修改图；谓词 panic 原样传播，非阻塞性和副作用由调用方负责。
    fn next(&mut self) -> impl Future<Output = Result<Option<Self::Item>, Infallible>> + Send {
        // 设计已确认：若 finished 则 None，否则推进 matches 一次；耗尽时设 finished。
        self.next_inner()
    }
}
impl<N: Sync, E: Sync, Q: Fn(&N) -> bool + Sync + ?Sized> graph_query::AsyncNodeSearch<Q>
    for SparseAsyncRead<'_, N, E>
{
    type Error = Infallible;
    type Cursor<'a>
        = SparseAsyncMatches<<SparseGraph<N, E> as graph_query::NodeSearch<Q>>::Iter<'a>>
    where
        Self: 'a,
        Q: 'a;
    /// # 用途
    /// self 为稳定源图视图，query 为同步权重谓词，借用覆盖游标使用期。
    /// 创建只准备源图惰性迭代器，不扫描；推进按源图身份枚举顺序匹配，每个身份至多一次。
    /// 不建索引、不物化结果、不克隆模型；可与邻接及属性读取对象共存。
    /// 创建轮询立即就绪，取消不执行谓词；谓词 panic 不转换为错误。
    fn search_nodes<'a>(
        &'a self,
        query: &'a Q,
    ) -> impl Future<Output = Result<Self::Cursor<'a>, Infallible>> + Send + 'a {
        self.search_nodes_inner(query)
    }
}
impl<N: Sync, E: Sync, Q: Fn(&E) -> bool + Sync + ?Sized> graph_query::AsyncEdgeSearch<Q>
    for SparseAsyncRead<'_, N, E>
{
    type Error = Infallible;
    type Cursor<'a>
        = SparseAsyncMatches<<SparseGraph<N, E> as graph_query::EdgeSearch<Q>>::Iter<'a>>
    where
        Self: 'a,
        Q: 'a;
    /// # 用途
    /// self 为稳定源图视图，query 为同步权重谓词，借用覆盖游标使用期。
    /// 创建只准备源图惰性迭代器，不扫描；推进按源图身份枚举顺序匹配，每个身份至多一次。
    /// 不建索引、不物化结果、不克隆模型；可与邻接及属性读取对象共存。
    /// 创建轮询立即就绪，取消不执行谓词；谓词 panic 不转换为错误。
    fn search_edges<'a>(
        &'a self,
        query: &'a Q,
    ) -> impl Future<Output = Result<Self::Cursor<'a>, Infallible>> + Send + 'a {
        self.search_edges_inner(query)
    }
}

/// # 用途
/// 借用源图的方向化边身份游标；入边和出边复用同一迭代表示，不物化邻接。
/// 平行边保留独立身份，自环在一次方向枚举中交付一次；多个游标可共存。
pub struct SparseAsyncEdges<'a> {
    /// 创建时选定方向的实际邻接迭代器，保持源图顺序。
    edges: crate::sparse::SparseEdges<'a>,
    /// 首次耗尽后不再推进底层迭代器。
    finished: bool,
}
impl AsyncCursor for SparseAsyncEdges<'_> {
    type Item = SparseEdgeId;
    type Error = Infallible;
    /// # 用途
    /// self 为当前边游标；实际轮询立即就绪，返回下一边或永久耗尽。
    /// 不读取权重、不预取；首次轮询前取消不消费，交付和消费在同一次 poll 完成。
    fn next(&mut self) -> impl Future<Output = Result<Option<SparseEdgeId>, Infallible>> + Send {
        // 设计已确认：已结束则 None；否则推进一次 edges，None 时标记结束。
        self.next_inner()
    }
}
impl<N: Sync, E: Sync> graph_core::AsyncNodePresence for SparseAsyncRead<'_, N, E> {
    type Error = Infallible;
    /// # 用途
    /// self 为稳定视图，id 为本图身份；按完整代际检查，不读取节点权重。
    /// 存在为 Ok(true)，失效为 Ok(false)，轮询立即就绪，不修改图。
    /// ID 不编码图归属，调用方须避免传入另一图的偶然同值身份；取消无副作用。
    fn contains_node(
        &self,
        id: SparseNodeId,
    ) -> impl Future<Output = Result<bool, Infallible>> + Send {
        self.contains_node_inner(id)
    }
}
impl<N: Sync, E: Sync> graph_core::AsyncOutEdges for SparseAsyncRead<'_, N, E> {
    type Error = Infallible;
    type Cursor<'a>
        = SparseAsyncEdges<'a>
    where
        Self: 'a;
    /// # 用途
    /// self 为稳定视图，node 为本图身份；返回源图出边顺序游标，失效节点为空。
    /// 不交换端点、不读取权重、不收集全部邻接；与其他游标及访问对象可共存。
    /// 轮询创建立即就绪，取消不消费邻接，不修改图或其他游标。
    fn out_edges(
        &self,
        node: SparseNodeId,
    ) -> impl Future<Output = Result<Self::Cursor<'_>, Infallible>> + Send {
        self.out_edges_inner(node)
    }
}
impl<N: Sync, E: Sync> graph_core::AsyncInEdges for SparseAsyncRead<'_, N, E> {
    type Error = Infallible;
    type Cursor<'a>
        = SparseAsyncEdges<'a>
    where
        Self: 'a;
    /// # 用途
    /// self 为稳定视图，node 为本图身份；返回源图入边顺序游标，失效节点为空。
    /// 不交换端点、不读取权重、不收集全部邻接；与其他游标及访问对象可共存。
    /// 轮询创建立即就绪，取消不消费邻接，不修改图或其他游标。
    fn in_edges(
        &self,
        node: SparseNodeId,
    ) -> impl Future<Output = Result<Self::Cursor<'_>, Infallible>> + Send {
        self.in_edges_inner(node)
    }
}
impl<N: Sync, E: Sync> graph_core::AsyncEdgeEndpoints for SparseAsyncRead<'_, N, E> {
    type Error = Infallible;
    /// # 用途
    /// self 为稳定视图，edge 为本图身份；返回原源目标对，缺失或代际失效为 Ok(None)。
    /// 与边访问和邻接一致，不随进入方向交换；不读取权重，轮询立即就绪，取消无副作用。
    fn endpoints(
        &self,
        edge: SparseEdgeId,
    ) -> impl Future<Output = Result<Option<(SparseNodeId, SparseNodeId)>, Infallible>> + Send {
        self.endpoints_inner(edge)
    }
}
impl<N: Sync, E: Sync> graph_core::AsyncEdgeAccess for SparseAsyncRead<'_, N, E> {
    type Edge = E;
    type Error = Infallible;
    type EdgeRef<'a>
        = <SparseGraph<N, E> as graph_core::EdgeAccess>::EdgeRef<'a>
    where
        Self: 'a;
    /// # 用途
    /// self 为稳定视图，id 为本图边身份；返回原权重只读引用及当前端点，不克隆模型。
    /// 缺失或代际失效为 Ok(None)，轮询立即就绪；允许与节点访问及多个边游标共存。
    /// 不修改图、不推进游标；取消不交付对象，引用生命周期约束源图不可独占修改。
    fn edge(
        &self,
        id: SparseEdgeId,
    ) -> impl Future<Output = Result<Option<Self::EdgeRef<'_>>, Infallible>> + Send {
        self.edge_inner(id)
    }
}

use graph_core::{
    AsyncCursor, AsyncNodeAccess, AsyncOutNeighbors, GraphBase, NodeAccess, OutNeighbors,
};
use std::{convert::Infallible, future::Future};

/// 借用同一 SparseGraph 的只读视图，固定拓扑及业务数据，不复制模型。
/// Rust 共享借用排除普通独占写入；调用方还须保证视图和派生对象存活期间，
/// 不通过模型内部可变性或外部别名修改节点/边数据，此约束不能由 Sync 证明。
/// 没有远端租约；视图及派生对象的生命周期限制资源有效期。
pub struct SparseAsyncRead<'g, N: Sync, E: Sync> {
    /// 外部拥有的源图；不提供解除冻结或获取可写图的入口。
    graph: &'g SparseGraph<N, E>,
}
impl<'g, N: Sync, E: Sync> SparseAsyncRead<'g, N, E> {
    /// # 用途
    /// graph 为整个视图有效期内固定拓扑及数据的源图。
    /// 调用方保证上述内部可变性边界；仅保存借用，不扫描、不复制、不执行 I/O。
    /// 返回的视图不可用于修改源图；重复构造不分配独立图版本。
    pub fn new(graph: &'g SparseGraph<N, E>) -> Self {
        Self::new_inner(graph)
    }
}
impl<N: Sync, E: Sync> GraphBase for SparseAsyncRead<'_, N, E> {
    type NodeId = SparseNodeId;
    type EdgeId = SparseEdgeId;
}

/// 借用稳定源图的正向邻接游标，不收集全部邻居，不持有异步在途操作。
/// 平行边保留重复目标，自环保留一项；首次耗尽后持续返回 None。
pub struct SparseAsyncNeighbors<'a, N: Sync + 'a, E: Sync + 'a> {
    /// 源图的实际出邻居迭代器，保持其出边逻辑顺序。
    neighbors: <SparseGraph<N, E> as OutNeighbors>::OutNeighbors<'a>,
    /// 已经报告耗尽；保证不继续调用已耗尽的底层迭代器。
    finished: bool,
}
impl<'a, N: Sync + 'a, E: Sync + 'a> AsyncCursor for SparseAsyncNeighbors<'a, N, E> {
    type Item = SparseNodeId;
    type Error = Infallible;
    /// # 用途
    /// self 为当前顺序游标；返回下一目标或耗尽，不读取节点业务数据。
    /// 每次实际轮询立即就绪，不预取；首次轮询前取消不消费身份。
    /// 不修改源图，创建后的空游标持续耗尽，无可报告读取错误。
    fn next(&mut self) -> impl Future<Output = Result<Option<Self::Item>, Self::Error>> + Send {
        // 设计已确认：finished 时直接 None；否则推进 neighbors 一次，首次 None 设 finished。
        // 立即就绪，同次 poll 消费并交付，不在外层 Future 暂存未交付身份。
        self.next_inner()
    }
}
impl<N: Sync, E: Sync> AsyncOutNeighbors for SparseAsyncRead<'_, N, E> {
    type Error = Infallible;
    type Cursor<'a>
        = SparseAsyncNeighbors<'a, N, E>
    where
        Self: 'a;
    /// # 用途
    /// node 为本图身份；返回按实际出边顺序读取的游标，失效身份为空。
    /// 不验证外图身份归属，不扫描全图；在轮询时初始化，立即就绪。
    /// 不修改图、不分配邻接缓冲；取消不消费其他游标。
    fn out_neighbors(
        &self,
        node: SparseNodeId,
    ) -> impl Future<Output = Result<Self::Cursor<'_>, Self::Error>> + Send {
        self.out_neighbors_inner(node)
    }
}
impl<N: Sync, E: Sync> AsyncNodeAccess for SparseAsyncRead<'_, N, E> {
    type Node = N;
    type Error = Infallible;
    type NodeRef<'a>
        = <SparseGraph<N, E> as NodeAccess>::NodeRef<'a>
    where
        Self: 'a;
    /// # 用途
    /// id 为本图身份；返回原存储的只读访问对象，缺失/代际失效为 None。
    /// 不克隆权重，不执行 I/O，轮询立即就绪；对象可与邻接游标同时存活。
    /// 不修改图或游标；取消不交付访问对象，读取不产生业务错误。
    fn node(
        &self,
        id: SparseNodeId,
    ) -> impl Future<Output = Result<Option<Self::NodeRef<'_>>, Self::Error>> + Send {
        self.node_inner(id)
    }
}
