//! 固定一份完整清单的图/索引联合读取，不分别读取各自最新状态。
use crate::QueryManifest;
use graph_core::GraphBase;
use std::future::Future;

/// 拥有后端版本保留资源或租约的联合读取会话。
/// 新发布不改变本会话；所有派生游标不得越过会话所保留的版本/租约。
/// 租约失效时读取报错，不切换新版本；不承诺无限期保留资源。
pub trait IndexReadSession: Send + Sync {
    /// 固定的完整清单，包含源图和全部索引代际描述。
    type Manifest: QueryManifest;
    /// 固定业务数据与拓扑的图读视图，按需实现异步访问/邻接能力。
    type Graph: GraphBase + Sync + ?Sized;
    /// 对应清单的节点索引读视图，按支持条件实现 AsyncIndexLookup。
    type NodeIndexes: Sync + ?Sized;
    /// 对应清单的边索引读视图，按支持条件实现 AsyncIndexLookup。
    type EdgeIndexes: Sync + ?Sized;
    /// # 用途
    /// 返回固定清单的本地借用，不改变租约或切换版本。
    fn manifest(&self) -> &Self::Manifest;
    /// # 用途
    /// 返回对应固定数据版本的图视图，不赋予底层旁路写权限。
    fn graph(&self) -> &Self::Graph;
    /// # 用途
    /// 返回同一清单的节点索引视图；不得访问比图版本更旧而漏报的索引。
    fn node_indexes(&self) -> &Self::NodeIndexes;
    /// # 用途
    /// 返回同一清单的边索引视图，角色与完整边身份须由具体类型保证。
    fn edge_indexes(&self) -> &Self::EdgeIndexes;
}

/// 原子选择当前清单并建立资源保留的异步入口。
/// @to_design：实际图属性异步访问、查询执行及各索引角色绑定仍需补齐。
pub trait AsyncIndexRead: Sync {
    /// 与发布端相同的完整查询清单类型。
    type Manifest: QueryManifest;
    /// 无活动清单、资源不可读、租约建立失败等错误，不能返回拼接的混合视图。
    type Error;
    /// 同时保留图数据与全部索引版本的会话，不要求复制实际数据。
    type Session<'a>: IndexReadSession<Manifest = Self::Manifest>
    where
        Self: 'a;
    /// # 用途
    /// self 为查询版本协调器；原子选择一份清单并保留其完整可读资源。
    /// 不能在选择后分别读取最新图/最新索引；成功后版本不随发布变化。
    /// 无可用完整清单返回 Err；取消不交付会话，临时资源须有界回收。
    /// 不修改源图业务数据或当前清单；保留资源/租约可能产生后端内部状态。
    fn open_read(&self) -> impl Future<Output = Result<Self::Session<'_>, Self::Error>> + Send;
}
