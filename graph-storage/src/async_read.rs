//! SparseGraph 的借用式稳定读取视图；异步接口不使内存读取产生真实 I/O。
#[path = "async_read_inner.rs"]
mod async_read_inner;
use crate::{SparseEdgeId, SparseGraph, SparseNodeId};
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
    /// self 为当前顺序游标；返回下一目标或耗尽，不读取节点业务数据。
    /// 每次实际轮询立即就绪，不预取；首次轮询前取消不消费身份。
    /// 不修改源图，创建后的空游标持续耗尽，无可报告读取错误。
    fn next(&mut self) -> impl Future<Output = Result<Option<Self::Item>, Self::Error>> + Send {
        self.next_inner()
    }
}
impl<N: Sync, E: Sync> AsyncOutNeighbors for SparseAsyncRead<'_, N, E> {
    type Error = Infallible;
    type Cursor<'a>
        = SparseAsyncNeighbors<'a, N, E>
    where
        Self: 'a;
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
