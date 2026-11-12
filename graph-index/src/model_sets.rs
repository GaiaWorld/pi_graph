//! 节点/边角色的索引集合及 SparseGraph 离线构建壳。
#[path = "model_sets_inner.rs"]
mod model_sets_inner;
use crate::{
    collection::IndexCollection,
    schema::{ModelIndexes, SchemaError},
};
use graph_storage::SparseGraph;
use std::marker::PhantomData;

/// 明确绑定业务模型与节点角色，避免相同 ID/模型类型导致角色推断歧义。
pub struct NodeIndexes<M, S> {
    /// 节点模型专属 schema 的实际索引内容，不向 IndexedGraph 外部借出。
    pub schema: S,
    /// 仅关联模型类型，不强制 Clone/static。
    pub model: PhantomData<fn(&M)>,
}
/// 明确绑定业务模型与边角色，平行边及自环以完整边身份分别登记。
pub struct EdgeIndexes<M, S> {
    /// 边模型专属 schema 的实际索引内容。
    pub schema: S,
    /// 模型类型标记，不拥有业务模型。
    pub model: PhantomData<fn(&M)>,
}

impl<M, E, S> IndexCollection<SparseGraph<M, E>> for NodeIndexes<M, S>
where
    S: ModelIndexes<M, graph_storage::SparseNodeId>,
{
    type Error = SchemaError;
    type Config = S::Config;
    /// # 用途
    /// graph 为稳定源图；config 属于节点 schema；校验并建立全部节点字段索引。
    /// Err 不改图、不交付部分集合；键值克隆/哈希/比较 panic 原样传播。
    /// # Examples
    /// ```text
    /// // 公共调用及类型约束见 graph-index/tests/schema_contract.rs 和 schema_shape.rs。
    /// // 这是设计入口，配对执行算法尚未实现。
    /// ```
    fn build(graph: &SparseGraph<M, E>, config: &Self::Config) -> Result<Self, Self::Error> {
        // 设计已确认：validate -> empty -> 枚举节点 add -> 返回完整节点集合。
        Self::build_nodes_inner(graph, config)
    }
}
impl<M, E, S> IndexCollection<SparseGraph<M, E>> for EdgeIndexes<E, S>
where
    S: ModelIndexes<E, graph_storage::SparseEdgeId>,
{
    type Error = SchemaError;
    type Config = S::Config;
    /// # 用途
    /// graph 为稳定源图；config 属于边 schema；完整边身份去重，自环不重复登记。
    /// 错误及副作用同 NodeIndexes::build，不按端点对合并平行边。
    /// # Examples
    /// ```text
    /// // 公共调用及类型约束见 graph-index/tests/schema_contract.rs 和 schema_shape.rs。
    /// // 这是设计入口，配对执行算法尚未实现。
    /// ```
    fn build(graph: &SparseGraph<M, E>, config: &Self::Config) -> Result<Self, Self::Error> {
        Self::build_edges_inner(graph, config)
    }
}
