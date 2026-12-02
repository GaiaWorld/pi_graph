//! 同步通用查询接线；保持单字段 Hash 的既有固有入口。
#[path = "sync_query_inner.rs"]
mod sync_query_inner;
use crate::{
    collection::IndexCollection,
    indexed::IndexedGraph,
    model_sets::{EdgeIndexes, NodeIndexes},
    schema::{ExecuteQuery, ModelIndexes},
};
use graph_core::GraphBase;
use graph_core::{EdgeSearch, NodeSearch};
use graph_storage::{SparseEdgeId, SparseGraph, SparseNodeId};

impl<M, E, NS, ES, Q> graph_core::AdjacentEdgeSearch<Q>
    for IndexedGraph<SparseGraph<M, E>, NodeIndexes<M, NS>, EdgeIndexes<E, ES>>
where
    NS: ModelIndexes<M, SparseNodeId>,
    ES: ModelIndexes<E, SparseEdgeId>,
    Q: ExecuteQuery<E, SparseEdgeId, ES>,
{
    type Error = SyncIndexError;
    type Iter<'a>
        = std::vec::IntoIter<SparseEdgeId>
    where
        Self: 'a,
        Q: 'a;
    /// # 用途
    /// self 必须 Ready；anchor 为本图身份，direction 限定范围，query 为类型化边条件。
    /// Invalid 返回 InvalidIndexes，不扫描回退；有效视图中失效锚点为空。
    /// 先限定锚点邻接身份，再执行条件候选复核；Both 自环一次，平行边分别保留。
    /// Ordered 条件遵循其排序，其余不承诺邻接顺序；不修改图、索引，不克隆模型。
    fn search_adjacent_edges<'a>(
        &'a self,
        anchor: SparseNodeId,
        direction: graph_core::EdgeDirection,
        query: &'a Q,
    ) -> Result<Self::Iter<'a>, SyncIndexError> {
        // 设计已确认：先检查 Ready，再检查锚点存在性，失效锚点返回空。
        // 按 direction 枚举局部边身份，Both 去除自环重复，保留访问对象形成局部模型行。
        // query.execute 以局部行和边 schema 执行索引候选、精确匹配及排序；不得交付局部域之外身份。
        // 释放局部访问对象，返回拥有型身份迭代器；准备阶段解决全部正常错误。
        self.search_schema_adjacent_inner(anchor, direction, query)
    }
}

/// 多字段同步操作错误；所有可报告错误在提交前解决，不以空结果冒充失效。
#[derive(Debug)]
pub enum SyncIndexError {
    /// 包装失效，先完整重建。
    InvalidIndexes,
    /// 身份不存在或已失效。
    MissingElement,
    /// 字段不属于该模型或不适用于当前变体。
    WrongProperty,
    /// 底层编辑失败，不留下部分拓扑更新。
    Storage(
        /// 原始 SparseGraph 编辑错误。
        graph_storage::GraphError,
    ),
}

impl<G, N, E> GraphBase for IndexedGraph<G, N, E>
where
    G: GraphBase,
    N: IndexCollection<G>,
    E: IndexCollection<G>,
{
    type NodeId = G::NodeId;
    type EdgeId = G::EdgeId;
}

impl<M, E, NS, ES, Q> NodeSearch<Q>
    for IndexedGraph<SparseGraph<M, E>, NodeIndexes<M, NS>, EdgeIndexes<E, ES>>
where
    NS: ModelIndexes<M, SparseNodeId>,
    ES: ModelIndexes<E, SparseEdgeId>,
    Q: ExecuteQuery<M, SparseNodeId, NS>,
{
    type Error = SyncIndexError;
    type Iter<'a>
        = std::vec::IntoIter<SparseNodeId>
    where
        Self: 'a,
        Q: 'a;
    /// # 用途
    /// self 必须 Ready，query 为类型化过滤/排序条件；精确复核候选后交付全部结果。
    /// 普通过滤不承诺排序，Ordered 按指定字段方向，关闭索引则扫描后排序。
    /// 无匹配为空，Invalid 返回错误；不改图/索引，首版引用缓冲 O(V/E)，另有候选及结果物化。
    /// # Examples
    /// ```text
    /// // 公共调用及类型约束见 graph-index/tests/schema_contract.rs 和 schema_shape.rs。
    /// // 这是设计入口，配对执行算法尚未实现。
    /// ```
    fn search_nodes<'a>(&'a self, query: &'a Q) -> Result<Self::Iter<'a>, Self::Error> {
        // 设计已确认：本包装 state 为 Invalid 立即 Err，不扫描回退。
        // 经 graph 的 NodeIds/NodeAccess 收集拥有型 NodeReference 到局部 Vec；
        // 再借用该 Vec，经 NodeRef::weight 形成 (完整ID,&M) 行流；
        // query.execute(rows,&node_indexes.schema) 负责候选限制、复核、去重及排序。
        // 返回拥有型 ID 迭代，不把 NodeReference 临时对象的借用带入结果。
        self.search_schema_nodes_inner(query)
    }
}
impl<M, E, NS, ES, Q> EdgeSearch<Q>
    for IndexedGraph<SparseGraph<M, E>, NodeIndexes<M, NS>, EdgeIndexes<E, ES>>
where
    NS: ModelIndexes<M, SparseNodeId>,
    ES: ModelIndexes<E, SparseEdgeId>,
    Q: ExecuteQuery<E, SparseEdgeId, ES>,
{
    type Error = SyncIndexError;
    type Iter<'a>
        = std::vec::IntoIter<SparseEdgeId>
    where
        Self: 'a,
        Q: 'a;
    /// # 用途
    /// self/query 的执行与错误规则同 NodeSearch::search_nodes；读取边模型。
    /// 自环及平行边按独立边身份返回，不能按端点对去重；不隐含端点方向过滤。
    /// # Examples
    /// ```text
    /// // 公共调用及类型约束见 graph-index/tests/schema_contract.rs 和 schema_shape.rs。
    /// // 这是设计入口，配对执行算法尚未实现。
    /// ```
    fn search_edges<'a>(&'a self, query: &'a Q) -> Result<Self::Iter<'a>, Self::Error> {
        // 设计已确认：同节点入口，先保留 EdgeReference Vec，再借用生成行流。
        // 使用 EdgeIds/EdgeAccess/EdgeRef::weight 及边 schema，execute 后释放全部引用。
        self.search_schema_edges_inner(query)
    }
}
