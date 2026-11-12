//! 可选的显式出邻接顺序；不改变普通邻接能力的后端自定顺序契约。
use crate::{EdgeEndpoints, GraphVersion, OutEdges, OutNeighbors};

/// 为既有出邻接迭代提供稳定、可观察的逻辑顺序，不额外创建排序查询。
/// 同一节点的 out_edges 每条可见出边恰好一次；out_neighbors 必须按该序列
/// 逐项映射目标节点，保留平行边重复；自环在出序列中恰好一次。
/// 不存在节点返回空迭代；无编辑时重复读取顺序一致，不受权重修改影响。
/// 若同时支持插入，新增出边追加到源节点末尾；若支持删除，保留幸存边相对顺序。
/// 入邻接和全图枚举顺序不由本能力规定。视图只有真正保持这些契约才可实现，
/// 不因底层实现此 trait 自动获得能力；不要求底层按某种物理布局存储。
/// 遍历期间顺序与拓扑均须稳定；本能力不使行为图自动成为树或保证无环。
/// 此为语义标记：编译器仅检查父 trait，序列同序由实现者保证并测试；
/// 不以 NodeId/EdgeId 的比较次序表达顺序。删除后的身份搬移规则仍由后端规定，
/// 保序指幸存实体边的相对次序，不要求其旧身份继续有效。
pub trait OrderedOutEdges: OutEdges + OutNeighbors + EdgeEndpoints {}

/// 原子修改一个节点的逻辑出边顺序，以 EdgeId 区分平行边。
/// 不改变节点/边身份、端点、权重、其他节点出序列、入序列及全图身份枚举。
/// 实际顺序变化作为一次可观察拓扑版本变更；无操作和 Err 不改变版本。
/// 不承诺无分配或 O(1)，具体复杂度与 panic 恢复由后端说明。
pub trait ReorderOutEdges: OrderedOutEdges + GraphVersion {
    /// 后端的缺失节点、无效排列/边、版本耗尽或准备失败错误。
    type Error;

    /// # 用途
    /// 原子替换 node 的完整出边顺序；edges 为当前全部出边的完整排列。
    /// self 须允许独占编辑；node 必须存在，空节点只接受空切片。
    /// 遗漏、重复、无效边或非 node 出边均返回 Err，不做部分重排。
    /// 返回 Ok(true) 表示顺序改变且版本恰好发布一次；与原顺序相同返回
    /// Ok(false)，包括有效空节点的空排列；无操作不要求仍可生成新版本。
    /// 先验证输入，再识别无操作，实际变更才准备新版本和资源。
    /// Err 时全部顺序、拓扑、身份、属性及版本保持原状；重复成功调用幂等。
    fn reorder_out_edges(
        &mut self,
        node: Self::NodeId,
        edges: &[Self::EdgeId],
    ) -> Result<bool, Self::Error>;

    /// # 用途
    /// 将 node 的出边 edge 移到 before 指定的出边之前；None 表示移到末尾。
    /// node 必须存在，edge 和 Some(before) 必须是其有效出边，按边身份判断。
    /// 从当前序列移除 edge 后在目标前插入，其余边保持相对顺序。
    /// 移到自身之前、已紧邻目标之前或已在末尾均返回 Ok(false)。
    /// 缺失节点或无效边返回 Err；其他返回值、原子性、版本、校验顺序与
    /// 幂等规则同 Self::reorder_out_edges；只提交一次最终排列，不发布中间状态。
    fn move_out_edge_before(
        &mut self,
        node: Self::NodeId,
        edge: Self::EdgeId,
        before: Option<Self::EdgeId>,
    ) -> Result<bool, Self::Error>;
}
