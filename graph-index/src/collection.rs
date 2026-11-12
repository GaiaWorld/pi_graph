//! 静态异构索引集合及离线构建协议，不使用 Any/TypeId 或 static 模型约束。
#[path = "collection_inner.rs"]
mod collection_inner;

use graph_core::{GraphBase, PropertyKey};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::hash::Hash;

/// 单字段 Hash 索引，拥有比较键与完整元素身份；普通索引允许重复属性值。
/// 每个桶只能保存实际匹配该字段值的可见身份，不保存借用图字段的引用。
/// 可独立组装本结构；交给包装层时仍须由构建协议重新校验并建立一致集合。
pub struct HashIndex<K, I>
where
    K: PropertyKey,
    K::Value: Clone + Eq + Hash,
    I: Copy + Eq + Hash,
{
    /// 字段身份；不得用相同键类型的任意值冒充不同字段。
    pub key: K,
    /// 属性值到身份集合，平行边依其独立身份分别保存；空桶可被清理。
    pub entries: HashMap<K::Value, HashSet<I>>,
}

/// 单字段排序索引，按 Value 的 Ord 顺序组织属性键；范围检索只是其一种用途。
/// 容器有序不自动规定通用 Search 的输出顺序，同值身份桶也不保证稳定次序。
pub struct SortedIndex<K, I>
where
    K: PropertyKey,
    K::Value: Clone + Ord,
    I: Copy + Eq + Hash,
{
    /// 字段身份，须与建立索引时读取的模型字段一致。
    pub key: K,
    /// 完整属性值到身份集合，不包含不匹配变体的元素。
    pub entries: BTreeMap<K::Value, HashSet<I>>,
}

/// 异构集合的结束标记，可表示未注册任何索引。
pub struct IndexEnd;

/// 异构索引链；可保存不同字段及不同索引种类，无固定元组长度上限。
/// 这是类型化容器，不自动证明成员所属模型、重复键或一致性正确。
pub struct IndexChain<H, T> {
    /// 本层索引或类型化构建配置，具体成员决定静态类型要求。
    pub head: H,
    /// 后续索引链，末尾为 IndexEnd。
    pub tail: T,
}

/// 构建过程的可报告失败，不把 panic 或内存分配终止伪装成业务 Err。
#[derive(Debug)]
pub enum IndexBuildError<E> {
    /// 相同字段和索引种类重复注册；同字段 Hash 与 Sorted 并存不属于重复。
    DuplicateIndex,
    /// 配置要求的索引不受该类型化注册支持。
    UnsupportedIndex,
    /// 输入图、模型或配置读取错误，保留底层原因。
    Source(E),
}

impl<G: GraphBase> IndexCollection<G> for IndexEnd {
    type Error = std::convert::Infallible;
    type Config = ();
    /// # 用途
    /// graph 为类型归属，config 为空配置；返回空集合，不读取/修改图，永不返回 Err。
    fn build(graph: &G, config: &()) -> Result<Self, Self::Error> {
        Self::build_empty_inner(graph, config)
    }
}

impl<M, E, K> IndexCollection<graph_storage::SparseGraph<M, E>>
    for HashIndex<K, graph_storage::SparseNodeId>
where
    K: PropertyKey<Model = M> + Clone,
    K::Value: Clone + Eq + Hash,
{
    type Error = std::convert::Infallible;
    type Config = K;
    /// # 用途
    /// graph 在构建期间须稳定；key 是字段标识，返回拥有键值和完整 ID 的新集合。
    /// 不匹配变体跳过，无匹配返回空桶；不修改图，不产生业务 Err。
    /// Clone/Hash 分配 panic 原样传播；成本 O(V + 克隆及哈希成本)，空间 O(匹配节点数)。
    /// # Examples
    /// ```ignore
    /// let index = <HashIndex<Username, SparseNodeId> as IndexCollection<_>>::build(&graph, &Username)?;
    /// ```
    fn build(graph: &graph_storage::SparseGraph<M, E>, key: &K) -> Result<Self, Self::Error> {
        // 设计已确认：枚举有效节点 -> 读取字段 -> 克隆键值入桶 -> 返回完整集合。
        Self::build_node_hash_inner(graph, key)
    }
}

/// 某一图类型的类型化索引构建入口；节点与边分别提供独立集合。
/// 本协议不证明底层可写图支持联合提交，也不赋予其可变访问能力。
/// 多字段配置/身份由 schema::ModelIndexes 和 model_sets 角色集合承担。
/// SortedIndex/IndexChain 为独立容器，不是本轮默认 schema 的执行入口。
/// 当前已实现 SparseGraph 单字段节点 HashIndex 和 IndexEnd 构建。
pub trait IndexCollection<G: GraphBase> {
    /// 每次离线构建可能报告的错误，建议使用 IndexBuildError 保留错误分类。
    type Error;
    /// 不可变的类型化构建描述；与运行中的索引内容分开保存，可供重建复用。
    type Config;
    /// # 用途
    /// graph 为构建期间稳定的图；config 为完整配置，借用不得逃入返回集合。
    /// 成功结果须覆盖当前所有匹配身份，持有克隆键而非图字段借用。
    /// 错误不修改图或 config，不产生对外可见的部分集合；重复配置必须报错。
    /// 节点/边及模型归属须由具体实现约束，不要求业务类型为 static。
    fn build(graph: &G, config: &Self::Config) -> Result<Self, Self::Error>
    where
        Self: Sized;
}
