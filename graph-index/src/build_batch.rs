//! 构建批次、源进度与完成目标；位置令牌不假设数字连续或可排序。
#[path = "build_batch_inner.rs"]
mod build_batch_inner;

use crate::async_build::IndexChange;
use graph_core::GraphBase;
use std::marker::PhantomData;

/// 一段输入的闭合检查信息；后端负责检查位置属于同一来源与输入阶段。
/// 位置可以是快照扫描游标或日志偏移，二者切换必须由后端显式验证。
pub struct BatchProgress<B, P> {
    /// 本构建中的稳定批次身份，重试使用相同身份与相同内容。
    pub batch: B,
    /// 应用前源位置，须等于当前已确认位置。
    pub from: P,
    /// 全批完成后的源位置；不能仅凭此令牌跳过未输入的数据。
    pub through: P,
}

/// 封存时必须验证的目标，不以拓扑版本代替完整数据版本。
pub struct IndexBuildTarget<V, P> {
    /// 目标图数据版本，包含查询相关属性而非仅拓扑；属于具体源及其历史。
    pub data_version: V,
    /// 已完整消费的输入结束位置；快照 EOF 或日志事务边界须由后端验证。
    pub through: P,
}

/// 批次公开其进度类型，让会话完成目标使用与输入批次相同的位置类型。
/// 返回位置不构成真实性证明；来源、顺序及内容一致性仍须由后端校验。
pub trait IndexBuildBatch: Sync {
    /// 稳定的批次身份，不要求全局唯一或可排序。
    type BatchId: Eq;
    /// 不透明源位置，携带必要来源/阶段信息，不假设数值加一。
    type Position: Eq + Sync;
    /// # 用途
    /// self 为完整批次；返回同一批次的身份与前后源位置，不修改状态。
    fn progress(&self) -> &BatchProgress<Self::BatchId, Self::Position>;
}

/// 节点变更批次，与边批次是不同类型，即使图复用了同一种 ID 类型。
/// 同一批内变更按 Vec 顺序应用；模型类型 M 须由具体会话绑定图的节点模型。
pub struct NodeIndexBatch<G: GraphBase + ?Sized, M, B, P> {
    /// 稳定批次身份及有序源进度。
    pub progress: BatchProgress<B, P>,
    /// 按源顺序拥有节点变更，不要求 M: Clone。
    pub changes: Vec<IndexChange<G::NodeId, M>>,
    /// 保留图类型归属，不拥有或借用图，不强制 G 的生命周期为 static。
    pub graph_type: PhantomData<fn(&G)>,
}

/// 边变更批次；删节点引发的关联边删除也须进入边变更输入。
/// 同一批内变更按 Vec 顺序应用；模型类型 M 须由具体会话绑定图的边模型。
pub struct EdgeIndexBatch<G: GraphBase + ?Sized, M, B, P> {
    /// 稳定批次身份及有序源进度。
    pub progress: BatchProgress<B, P>,
    /// 按源顺序拥有边变更，保留完整代际身份。
    pub changes: Vec<IndexChange<G::EdgeId, M>>,
    /// 类型级图归属，与节点批次区分而不持有图资源。
    pub graph_type: PhantomData<fn(&G)>,
}

impl<G, M, B, P> IndexBuildBatch for NodeIndexBatch<G, M, B, P>
where
    G: GraphBase + ?Sized,
    G::NodeId: Sync,
    M: Sync,
    B: Eq + Sync,
    P: Eq + Sync,
{
    type BatchId = B;
    type Position = P;

    /// # 用途
    /// 返回 self 的节点批次进度借用；不校验源位置、不执行 I/O、不改变状态。
    fn progress(&self) -> &BatchProgress<B, P> {
        self.progress_inner()
    }
}

impl<G, M, B, P> IndexBuildBatch for EdgeIndexBatch<G, M, B, P>
where
    G: GraphBase + ?Sized,
    G::EdgeId: Sync,
    M: Sync,
    B: Eq + Sync,
    P: Eq + Sync,
{
    type BatchId = B;
    type Position = P;

    /// # 用途
    /// 返回 self 的边批次进度借用；不校验源位置、不执行 I/O、不改变状态。
    fn progress(&self) -> &BatchProgress<B, P> {
        self.progress_inner()
    }
}
