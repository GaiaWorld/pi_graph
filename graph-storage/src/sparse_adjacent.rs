//! Sparse 锚点邻接权重谓词搜索；扫描邻接而非全图。
#[path = "sparse_adjacent_inner.rs"]
mod sparse_adjacent_inner;
use crate::{SparseEdgeId, SparseGraph, SparseNodeId};
use graph_query::{AdjacentEdgeSearch, EdgeDirection};
use std::convert::Infallible;

/// # 用途
/// 惰性匹配指定锚点的邻接边，不收集全图或邻接结果；每条边至多检查一次。
/// 本后端 Both 先出后入，入边阶段跳过自环；不要求其他后端使用相同顺序。
pub struct SparseAdjacentMatches<'a, N, E, Q: ?Sized> {
    /// 固定源图，与输入身份、条件及迭代器属于同一读取期。
    graph: &'a SparseGraph<N, E>,
    /// 用于入边阶段识别重复自环的本图节点身份。
    anchor: SparseNodeId,
    /// 仅选择方向允许的出边；None 表示未选或已读完。
    outgoing: Option<crate::sparse::SparseEdges<'a>>,
    /// 仅选择方向允许的入边；None 表示未选或已读完。
    incoming: Option<crate::sparse::SparseEdges<'a>>,
    /// Both 时跳过入边中的自环，单向入边不跳过。
    skip_incoming_loops: bool,
    /// 借用权重谓词，不要求权重 Clone。
    query: &'a Q,
}
impl<N, E, Q: Fn(&E) -> bool + ?Sized> Iterator for SparseAdjacentMatches<'_, N, E, Q> {
    type Item = SparseEdgeId;
    /// # 用途
    /// self 为当前扫描进度；返回下一匹配边或永久耗尽，不读不相关边。
    /// 谓词 panic 原样传播；单次调用可能扫描全部剩余邻接，不修改图。
    fn next(&mut self) -> Option<SparseEdgeId> {
        // 设计已确认：先读 outgoing，再读 incoming；各方向 None 后释放该迭代器。
        // Both 的入边自环先跳过，不二次调用谓词；其他边读取权重后按 query 判断。
        // 当前完整代际在稳定视图内有效；全部方向耗尽后持续 None。
        self.next_inner()
    }
}
impl<N, E, Q: Fn(&E) -> bool + ?Sized> AdjacentEdgeSearch<Q> for SparseGraph<N, E> {
    type Error = Infallible;
    type Iter<'a>
        = SparseAdjacentMatches<'a, N, E, Q>
    where
        Self: 'a,
        Q: 'a;
    /// # 用途
    /// self 为源图；anchor 必须来自本图，direction 选范围，query 为借用权重谓词。
    /// 创建不执行谓词，仅取得所选邻接迭代器；失效锚点为空，不扫描全图。
    /// 单向保留实际邻接顺序，Both 先出后入且自环一次；平行边保留各自身份。
    /// 不克隆模型、不建索引；输入及相关权重须稳定，谓词 panic 不转换为错误。
    fn search_adjacent_edges<'a>(
        &'a self,
        anchor: SparseNodeId,
        direction: EdgeDirection,
        query: &'a Q,
    ) -> Result<Self::Iter<'a>, Infallible> {
        self.search_adjacent_edges_inner(anchor, direction, query)
    }
}
