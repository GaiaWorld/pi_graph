//! 拥有图、索引和重建配置的同步协调壳；实际算法位于配对芯。
#[path = "indexed_inner.rs"]
mod indexed_inner;

use crate::collection::{HashIndex, IndexCollection, IndexEnd};
use graph_core::{GraphBase, PropertyKey, PropertyReplace};
use graph_query::Equal;
use graph_storage::{SparseGraph, SparseNodeId};
use std::{convert::Infallible, hash::Hash};

/// 单字段同步节点索引写入错误；正常 Err 不留下部分提交。
#[derive(Debug)]
pub enum NodeHashError {
    /// 当前索引无效，先完成重建才能查询或写入。
    InvalidIndexes,
    /// 节点不存在或代际已失效；ID 必须来自本图。
    MissingNode,
    /// 字段键不符或当前变体没有该字段。
    WrongProperty,
    /// 底层拓扑编辑失败。
    Storage(
        /// SparseGraph 返回的原始编辑错误。
        graph_storage::GraphError,
    ),
}

/// 协调层的索引状态；不支持通过扫描回退掩盖失效。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IndexState {
    /// 最近一次构建或提交完成，允许检索。
    Ready,
    /// 更新中断或重建未完成；全量重建成功后恢复。
    Invalid,
}

/// 构造、重建及查询错误，保留两组索引各自的构建错误类型。
#[derive(Debug)]
pub enum IndexedGraphError<N, E> {
    /// 节点索引构建失败。
    NodeIndexes(
        /// 原始节点集合构建原因。
        N,
    ),
    /// 边索引构建失败。
    EdgeIndexes(
        /// 原始边集合构建原因。
        E,
    ),
    /// 当前索引无效，检索拒绝执行。
    InvalidIndexes,
    /// 查询字段键不等于建立索引时的键。
    WrongProperty,
}

/// 拥有图、两组索引及重建配置，不提供底层图的共享或可变逃逸入口。
/// 当前支持 SparseGraph 单字段节点 Hash 的固有查询/写入；其他后端仅能使用
/// 自行实现的 IndexCollection 构造与重建，不能由此推断联合写入能力。
/// 自定义模型/属性键不得通过内部可变性或外部别名绕过本包装修改索引相关数据。
/// GraphBase 已转发；多字段角色集合有 NodeSearch/EdgeSearch 设计接线，芯尚未实现。
/// 不实现 IndexedNodeMut/IndexedEdgeMut，也不注册观察者。
pub struct IndexedGraph<G, N, E>
where
    G: GraphBase,
    N: IndexCollection<G>,
    E: IndexCollection<G>,
{
    /// 独占拥有的底层图，所有已开放写入由协调层管理。
    pub(crate) graph: G,
    /// 最近建立的节点属性索引集合，Invalid 时不得用于查询。
    pub(crate) node_indexes: N,
    /// 最近建立的边属性索引集合；当前具体写入适配仅支持空边集合。
    pub(crate) edge_indexes: E,
    /// 独立于索引内容的节点配置，重建失败后仍保留。
    node_config: N::Config,
    /// 独立于索引内容的边配置。
    edge_config: E::Config,
    /// 构建/提交开始进入 Invalid，安全完成后才能恢复 Ready。
    pub(crate) state: IndexState,
}

impl<G, N, E> IndexedGraph<G, N, E>
where
    G: GraphBase,
    N: IndexCollection<G>,
    E: IndexCollection<G>,
{
    /// # 用途
    /// graph 转移给包装层；node_config/edge_config 为两组完整构建配置。
    /// 构建期间图及相关业务数据须稳定，不支持内部可变性旁路。
    /// 成功返回完整 Ready 包装；Err 不改变图数据，不交付半成品，也不返还已消费参数。
    /// Clone/Hash/Ord/Drop 或分配 panic 原样传播，不转换为 Err。
    pub fn new(
        graph: G,
        node_config: N::Config,
        edge_config: E::Config,
    ) -> Result<Self, IndexedGraphError<N::Error, E::Error>> {
        // 设计已确认：离线建立节点集合 -> 边集合；全部成功才组装 Ready。
        // 任一步 Err 释放临时内容，返回对应错误，不交付部分包装。
        Self::new_inner(graph, node_config, edge_config)
    }

    /// # 用途
    /// self 可以为 Ready 或 Invalid；沿用保存的配置重建全部索引，不修改图数据。
    /// Err 或 panic 保持 Invalid；全部替换且旧集合成功析构后才恢复 Ready。
    /// 重复成功调用保持匹配集合，不保证桶布局或结果顺序。
    /// # Examples
    /// ```ignore
    /// graph.rebuild_indexes()?;
    /// assert_eq!(graph.index_state(), graph_index::IndexState::Ready);
    /// ```
    pub fn rebuild_indexes(&mut self) -> Result<(), IndexedGraphError<N::Error, E::Error>> {
        // 设计已确认：先 Invalid -> 离线构建两组 -> 替换两组 -> 析构旧集合 -> Ready。
        // 任何提前返回或展开都保留 Invalid；不依赖观察事件补建。
        self.rebuild_indexes_inner()
    }

    /// # 用途
    /// 返回 self 当前检索状态；不修改、校验或重建数据，不证明外部旁路安全。
    pub fn index_state(&self) -> IndexState {
        self.index_state_inner()
    }
}

impl<M, E, K> IndexedGraph<SparseGraph<M, E>, HashIndex<K, SparseNodeId>, IndexEnd>
where
    K: PropertyKey<Model = M> + Clone + Eq,
    K::Value: Clone + Eq + Hash,
{
    /// # 用途
    /// self 必须 Ready；query 的键须等于构建字段键，值按 Eq 语义匹配。
    /// 返回借用索引桶的无序、去重 ID 迭代；无匹配为空，不扫描图、不修改状态。
    /// Invalid 或字段不符返回错误。返回迭代器借用 self，不借用 query。
    /// # Examples
    /// ```ignore
    /// let query = graph_query::Equal { key: Username, value: "alice".to_owned() };
    /// let ids: Vec<_> = graph.search_nodes(&query)?.collect();
    /// ```
    pub fn search_nodes(
        &self,
        query: &Equal<K>,
    ) -> Result<impl Iterator<Item = SparseNodeId> + '_, IndexedGraphError<Infallible, Infallible>>
    {
        self.search_nodes_inner(query)
    }

    /// # 用途
    /// self 必须 Ready；node 转移给图，不匹配字段变体的节点也可插入。
    /// 成功返回本图新身份并登记索引；普通 Err 保持原状，不承诺返还 node。
    /// 提交阶段 panic 保持 Invalid；准备阶段 panic 不更改图及索引。
    /// # Examples
    /// ```ignore
    /// let id = graph.insert_node(Person::User("alice".into()))?;
    /// ```
    pub fn insert_node(&mut self, node: M) -> Result<SparseNodeId, NodeHashError> {
        // 设计已确认：校验 Ready、提取新键 -> Invalid -> 插入图 -> 登记桶 -> Ready。
        // 图返回 Err 时恢复 Ready；提交中 panic 不恢复，须完整重建。
        self.insert_node_inner(node)
    }

    /// # 用途
    /// self 必须 Ready；id 为本图完整身份；无效/已删身份返回 false，重复删除幂等。
    /// 成功删除节点、全部关联边及节点索引项；当前边集合为空，无边索引需维护。
    /// 普通 Err 保持原状；提交 panic 后保持 Invalid，不保证图数据回滚。
    /// # Examples
    /// ```ignore
    /// assert!(graph.remove_node(id)?);
    /// assert!(!graph.remove_node(id)?);
    /// ```
    pub fn remove_node(&mut self, id: SparseNodeId) -> Result<bool, NodeHashError> {
        // 设计已确认：校验 Ready/身份、保留旧键 -> Invalid -> 删除图 -> 清理桶 -> Ready。
        // 不存在直接 false；图返回 Err 恢复 Ready；提交 panic 留 Invalid。
        self.remove_node_inner(id)
    }

    /// # 用途
    /// self 必须 Ready；id 为本图身份；key 须等于构建字段；value 为完整新值。
    /// 校验缺失节点/字段后替换数据并迁移旧新桶，不改变身份及拓扑，不返还 value。
    /// 正常 Err 保持原状；提交 panic 后 Invalid，准备阶段 panic 不更改索引数据。
    /// PropertyReplace 须遵守失败不修改契约；本入口不注册/发送观察事件，
    /// 相同值的重复设置仍执行替换，不能视为 IndexedNodeMut 的实现。
    /// # Examples
    /// ```ignore
    /// graph.set_node_property(id, Username, "bob".to_owned())?;
    /// ```
    pub fn set_node_property(
        &mut self,
        id: SparseNodeId,
        key: K,
        value: K::Value,
    ) -> Result<(), NodeHashError>
    where
        K: PropertyReplace,
    {
        // 设计已确认：校验 Ready/键/身份/变体，准备前后键 -> Invalid。
        // 替换字段 -> 移除旧桶项/加入新桶 -> 释放旧值 -> Ready。
        // 替换正常拒绝时恢复 Ready；提交 panic 留 Invalid，调用方可重建。
        self.set_node_property_inner(id, key, value)
    }
}
