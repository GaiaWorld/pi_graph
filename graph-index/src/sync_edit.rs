//! 多字段节点/边的受控写入壳；新路径尚未实现，不开放底层可写引用。
#[path = "sync_edit_inner.rs"]
mod sync_edit_inner;
use crate::{
    indexed::IndexedGraph,
    model_sets::{EdgeIndexes, NodeIndexes},
    schema::{ModelIndexes, PrepareField},
    sync_query::SyncIndexError,
};
use graph_core::PropertyReplace;

/// 删节点的拥有型联合准备材料，不借用即将被删除的权重；仅协调层内部使用。
/// NC/EC 为节点/边 schema 的 Change，边列表按完整身份去重，不按端点对合并。
pub(crate) struct PreparedNodeRemoval<NC, EC> {
    /// 目标完整节点身份，准备与提交之间不得进行其他拓扑编辑。
    pub(crate) node: SparseNodeId,
    /// 节点全部启用槽的旧键。
    pub(crate) node_change: NC,
    /// 每条关联边恰好一份旧键材料；材料自身包含其完整边身份。
    pub(crate) edge_changes: Vec<EC>,
}
use graph_storage::{SparseEdgeId, SparseGraph, SparseNodeId};

impl<M, E, NS, ES> IndexedGraph<SparseGraph<M, E>, NodeIndexes<M, NS>, EdgeIndexes<E, ES>>
where
    NS: ModelIndexes<M, SparseNodeId>,
    ES: ModelIndexes<E, SparseEdgeId>,
{
    /// # 用途
    /// self 必须 Ready；node 为新节点；插入后为所有启用字段登记桶，不匹配变体跳过。
    /// 正常 Err 原状，提交 panic 保持 Invalid；不发观察事件，不承诺返还 node。
    /// # Examples
    /// ```text
    /// // 公共调用及类型约束见 graph-index/tests/schema_contract.rs 和 schema_shape.rs。
    /// // 这是设计入口，配对执行算法尚未实现。
    /// ```
    pub fn insert_node(&mut self, node: M) -> Result<SparseNodeId, SyncIndexError> {
        // 设计已确认：校验并准备全部新键 -> Invalid -> 写图 -> 各槽登记 -> Ready。
        self.insert_schema_node_inner(node)
    }
    /// # 用途
    /// self 必须 Ready；source/target 为本图有效节点；edge 为新边模型。
    /// 自环/平行边分别生成完整 ID；普通 Err 图与全部索引不变，提交 panic Invalid。
    /// # Examples
    /// ```text
    /// // 公共调用及类型约束见 graph-index/tests/schema_contract.rs 和 schema_shape.rs。
    /// // 这是设计入口，配对执行算法尚未实现。
    /// ```
    pub fn insert_edge(
        &mut self,
        source: SparseNodeId,
        target: SparseNodeId,
        edge: E,
    ) -> Result<SparseEdgeId, SyncIndexError> {
        self.insert_schema_edge_inner(source, target, edge)
    }
    /// # 用途
    /// self 必须 Ready；id 为本图节点，失效返回 false；成功删除节点及所有关联边索引项。
    /// 自环只准备/删除一次；正常 Err 原状，提交 panic Invalid，不保证回滚。
    /// # Examples
    /// ```text
    /// // 公共调用及类型约束见 graph-index/tests/schema_contract.rs 和 schema_shape.rs。
    /// // 这是设计入口，配对执行算法尚未实现。
    /// ```
    pub fn remove_node(&mut self, id: SparseNodeId) -> Result<bool, SyncIndexError> {
        // 设计已确认：校验 Ready/节点存在 -> OutEdges + InEdges 按完整边 ID 去重。
        // 经 NodeAccess/EdgeAccess 读取权重，用两组 prepare_remove 形成 PreparedNodeRemoval。
        // 全部准备成功后 Invalid -> 只调用一次底层 GraphRemove::remove_node；
        // 不逐条删边，避免多次版本预检导致普通 Err 后部分拓扑已变。
        // 底层 Err 图未变，释放材料后恢复 Ready；底层 Drop panic 则保持 Invalid。
        // 底层成功 -> 提交节点及全部边 remove_prepared -> 清理材料 -> Ready。
        self.remove_schema_node_inner(id)
    }
    /// # 用途
    /// self 必须 Ready；id 为本图边，失效返回 false；成功清理全部边字段桶。
    /// 正常 Err 原状，提交 panic Invalid；不影响无关边或节点索引。
    /// # Examples
    /// ```text
    /// // 公共调用及类型约束见 graph-index/tests/schema_contract.rs 和 schema_shape.rs。
    /// // 这是设计入口，配对执行算法尚未实现。
    /// ```
    pub fn remove_edge(&mut self, id: SparseEdgeId) -> Result<bool, SyncIndexError> {
        self.remove_schema_edge_inner(id)
    }
    /// # 用途
    /// self 必须 Ready；id/key/value 为节点身份、字段及完整新值；不改变变体/拓扑。
    /// 缺失、字段不适用返回 Err 原状；同时维护该字段 Hash/Sorted，不发观察事件。
    /// 对同一物理字段的多种索引必须一次提交；提交 panic Invalid，旧值 Drop 在 Ready 前。
    /// # Examples
    /// ```text
    /// // 公共调用及类型约束见 graph-index/tests/schema_contract.rs 和 schema_shape.rs。
    /// // 这是设计入口，配对执行算法尚未实现。
    /// ```
    pub fn set_node_property<K: PropertyReplace<Model = M>>(
        &mut self,
        id: SparseNodeId,
        key: K,
        value: K::Value,
    ) -> Result<(), SyncIndexError>
    where
        NS: PrepareField<K, SparseNodeId>,
    {
        // 设计已确认：校验 -> 准备所有旧键及目标字段新键 -> Invalid -> replace。
        // 移除旧项并登记新项 -> 释放旧值 -> Ready；普通拒绝原状；panic Invalid。
        self.set_schema_node_inner(id, key, value)
    }
    /// # 用途
    /// self/id/key/value 的提交规则同 set_node_property，作用于边，不改变端点。
    /// 未索引字段仍可受控修改；不要求完整边模型 Clone，不注册观察者。
    /// # Examples
    /// ```text
    /// // 公共调用及类型约束见 graph-index/tests/schema_contract.rs 和 schema_shape.rs。
    /// // 这是设计入口，配对执行算法尚未实现。
    /// ```
    pub fn set_edge_property<K: PropertyReplace<Model = E>>(
        &mut self,
        id: SparseEdgeId,
        key: K,
        value: K::Value,
    ) -> Result<(), SyncIndexError>
    where
        ES: PrepareField<K, SparseEdgeId>,
    {
        self.set_schema_edge_inner(id, key, value)
    }
}
