//! Vec 紧凑存储；ID 包含位置与代际，删除使用 swap_remove 填洞。
//! 未移动元素的 ID 保持有效；末尾搬移元素的旧 ID 失效，须通过索引重新获取。
use crate::{GraphError, VecVisitMap};
use graph_core::{DenseNodeIndex, NodeIndexable, VisitMap};

#[path = "dense_inner.rs"]
mod dense_inner;

/// 稠密图出邻接重排错误；正常返回错误时图及版本保持原状。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DenseOrderError {
    /// 待重排节点不存在或代际失效；优先于其他输入错误。
    MissingNode,
    /// 完整排列遗漏、重复、含失效边或非本节点出边。
    InvalidPermutation,
    /// 单边移动的 edge 或 before 不是本节点的有效出边。
    InvalidOutEdge,
    /// 实际变化需要新版本，但 u64 版本已耗尽；无操作不报此错。
    VersionExhausted,
}

impl<N, E> graph_core::OrderedOutEdges for DenseGraph<N, E> {}

impl<N, E> graph_core::ReorderOutEdges for DenseGraph<N, E> {
    type Error = DenseOrderError;

    /// # 用途
    /// node 为本图有效节点，edges 为其当前全部出边的完整排列。
    /// 返回 Ok(true) 表示顺序改变且版本加一，原序列返回 Ok(false)，版本不变。
    /// 先验证节点完整身份及排列，再识别无操作，最后检查版本并准备提交。
    /// DenseOrderError 各错误均保持图和版本原状；版本耗尽仍允许合法无操作。
    /// 仅改变 node 的出序列；节点/边 ID、端点、属性、入序列及全图枚举不变。
    /// 目标复杂度 O(d) 时间及 O(d) 临时空间，d 为该节点出度。
    /// # Panics
    /// 分配失败沿用 Rust 容器行为，不保证转换为 DenseOrderError；不捕获 panic，
    /// 不承诺任意 panic 后恢复。Err 的原子性保证不扩展为通用 panic 回滚保证。
    fn reorder_out_edges(
        &mut self,
        node: DenseNodeId,
        edges: &[DenseEdgeId],
    ) -> Result<bool, Self::Error> {
        // 设计已确认：校验节点代际及完整排列，识别无操作后预检版本与资源。
        // 准备最终 outgoing 后替换一次并发布一次版本，不移动 edges 主存储。
        self.reorder_out_edges_inner(node, edges)
    }

    /// # 用途
    /// node 为本图有效节点，edge 为待移动出边，before 为目标出边，None 表示末尾。
    /// 先验证节点及两条边的完整身份与源节点；非法输入保持图及版本不变。
    /// 自身之前、已相邻之前及末边移末尾返回 Ok(false)，否则 Ok(true)。
    /// 原子性、版本与其余不变项遵循 Self::reorder_out_edges；重复调用幂等。
    /// 目标复杂度 O(d) 时间及 O(d) 临时空间，不承诺 O(1)。
    /// 分配与 panic 边界沿用 Self::reorder_out_edges，不承诺通用 panic 回滚。
    fn move_out_edge_before(
        &mut self,
        node: DenseNodeId,
        edge: DenseEdgeId,
        before: Option<DenseEdgeId>,
    ) -> Result<bool, Self::Error> {
        // 设计已确认：验证归属，构造保持其余边相对次序的最终排列。
        // 复用 ReorderOutEdges::reorder_out_edges 完整提交流程，不发布中间状态。
        self.move_out_edge_before_inner(node, edge, before)
    }
}

/// 稠密节点位置与分配代际；字段私有，防止旧位置误命中新元素。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct DenseNodeId {
    /// 当前位置索引；必须结合 generation 校验，搬移后旧位置身份失效。
    index: usize,
    /// 分配时的拓扑代际；搬移保留代际，防止位置复用误命中。
    generation: u64,
}
/// 稠密边位置与分配代际；搬移后旧 ID 失效。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct DenseEdgeId {
    /// 当前位置索引；必须结合 generation 校验，搬移后旧位置身份失效。
    index: usize,
    /// 分配时的拓扑代际；搬移保留代际，防止位置复用误命中。
    generation: u64,
}
/// 节点的真实生产状态；权重与双向邻接共同维护拓扑不变量。
#[derive(Clone)]
struct Node<N> {
    /// 本存储拥有的业务权重；可变访问不递增拓扑版本。
    weight: N,
    /// 分配时的拓扑代际；搬移保留代际，防止位置复用误命中。
    generation: u64,
    /// 显式逻辑顺序的出边关联；初始按插入顺序，允许原子重排；自环出现一次。
    outgoing: Vec<DenseEdgeId>,
    /// 按插入顺序保存的入边关联；删除保留其余关联相对顺序。
    incoming: Vec<DenseEdgeId>,
}
/// 边的真实生产状态；端点必须匹配双向关联。
#[derive(Clone)]
struct Edge<E> {
    /// 本存储拥有的业务权重；可变访问不递增拓扑版本。
    weight: E,
    /// 分配时的拓扑代际；搬移保留代际，防止位置复用误命中。
    generation: u64,
    /// 源节点的当前完整身份；必须与源节点出边关联一致。
    source: DenseNodeId,
    /// 目标节点的当前完整身份；必须与目标节点入边关联一致。
    target: DenseNodeId,
}

/// 紧凑 Vec 有向多重图；出邻接按显式顺序，入邻接按插入顺序。
/// 新边追加到出/入序列末尾，删除保留幸存实体边的相对顺序。
/// 删除搬移后关联中的 ID 原位更新，旧 ID 仍按既有身份契约失效；重排本身不搬移实体。
/// 单边删除扫描被删边和搬移边的端点邻接表以保序。
/// 删除度数 d 的节点最坏为 O(d * 最大度数)，另需修复搬移节点的关联边端点。
#[derive(Clone)]
/// Clone 的结构成本为 O(V+E)，包含当前全部邻接项；业务权重 Clone 成本另计。
pub struct DenseGraph<N, E> {
    /// 节点主存储；每个有效身份仅对应一项，内部反查与关联保持一致。
    nodes: Vec<Node<N>>,
    /// 边主存储；端点与双向邻接保持一致。
    edges: Vec<Edge<E>>,
    /// 成功拓扑或出邻接顺序修改的单调版本；权重修改与无操作不改变它。
    version: u64,
}
/// 无分配的节点 ID 枚举。
pub struct DenseNodes<'a, N> {
    /// 借用节点切片的带索引迭代状态；不拥有或修改节点。
    nodes: std::iter::Enumerate<std::slice::Iter<'a, Node<N>>>,
}
impl<N> Iterator for DenseNodes<'_, N> {
    type Item = DenseNodeId;
    /// self 为剩余借用迭代状态；返回下一个身份，耗尽为 None，只推进迭代器、不修改图。
    fn next(&mut self) -> Option<Self::Item> {
        self.nodes.next().map(|(index, n)| DenseNodeId {
            index,
            generation: n.generation,
        })
    }
}
/// 无分配的边 ID 枚举。
pub struct DenseEdges<'a, E> {
    /// 边主存储；端点与双向邻接保持一致，枚举状态随迭代推进。
    edges: std::iter::Enumerate<std::slice::Iter<'a, Edge<E>>>,
}
impl<E> Iterator for DenseEdges<'_, E> {
    type Item = DenseEdgeId;
    /// self 为剩余借用迭代状态；返回下一个身份，耗尽为 None，只推进迭代器、不修改图。
    fn next(&mut self) -> Option<Self::Item> {
        self.edges.next().map(|(index, e)| DenseEdgeId {
            index,
            generation: e.generation,
        })
    }
}
impl VisitMap<DenseNodeId> for VecVisitMap {
    /// node 为创建位图时拓扑内的有效节点/索引；置位并返回是否首次访问。
    /// 不校验代际，拓扑变化后须重建；越界遵循 FixedBitSet::put 的 panic 行为。
    fn visit(&mut self, node: DenseNodeId) -> bool {
        !self.0.put(node.index)
    }
    /// node 为同一稳定拓扑内的节点/索引；返回是否已访问，不修改位图，不校验代际。
    fn is_visited(&self, node: DenseNodeId) -> bool {
        self.0.contains(node.index)
    }
}
impl<N, E> DenseGraph<N, E> {
    /// 创建空存储；无参数，返回独立空状态，不修改既有对象。
    pub fn new() -> Self {
        Self::new_inner()
    }
    /// nodes、edges 分别为节点和边的预留容量，不创建元素；返回版本为零的空图。
    /// 容量分配沿用 Rust 容器行为，无业务错误。
    pub fn with_capacity(nodes: usize, edges: usize) -> Self {
        Self::with_capacity_inner(nodes, edges)
    }
    /// self 为当前图；返回有效节点数，无副作用。
    pub fn node_count(&self) -> usize {
        self.node_count_inner()
    }
    /// self 为当前图；返回有效边数，无副作用。
    pub fn edge_count(&self) -> usize {
        self.edge_count_inner()
    }
    /// self 为当前图；返回下一拓扑版本，耗尽返回 VersionExhausted；不修改状态。
    fn next_version(&self) -> Result<u64, GraphError> {
        self.next_version_inner()
    }
    /// id 为待校验节点身份；返回位置及代际是否同时有效，无副作用。
    fn valid_node(&self, id: DenseNodeId) -> bool {
        self.valid_node_inner(id)
    }
    /// id 为待校验边身份；返回位置及代际是否同时有效，无副作用。
    fn valid_edge(&self, id: DenseEdgeId) -> bool {
        self.valid_edge_inner(id)
    }
    /// self 为当前图；返回借用的节点身份枚举，按当前紧凑存储顺序，无副作用。
    fn node_keys(&self) -> DenseNodes<'_, N> {
        self.node_keys_inner()
    }
    /// self 为当前图；返回借用的边身份枚举，按当前紧凑存储顺序，无副作用。
    fn edge_keys(&self) -> DenseEdges<'_, E> {
        self.edge_keys_inner()
    }
    /// id 为本图节点身份；返回共享权重借用，失效为 None，不修改状态。
    fn node_weight(&self, id: DenseNodeId) -> Option<&N> {
        self.node_weight_inner(id)
    }
    /// id 为本图节点身份；返回独占权重借用，失效为 None；修改权重不改变拓扑版本。
    fn node_weight_mut(&mut self, id: DenseNodeId) -> Option<&mut N> {
        self.node_weight_mut_inner(id)
    }
    /// id 为本图边身份；返回当前源、目标及共享权重，失效为 None，无副作用。
    fn edge_data(&self, id: DenseEdgeId) -> Option<(DenseNodeId, DenseNodeId, &E)> {
        self.edge_data_inner(id)
    }
    /// id 为本图边身份；返回当前源、目标及独占权重，失效为 None；仅权重可变，版本不变。
    fn edge_data_mut(&mut self, id: DenseEdgeId) -> Option<(DenseNodeId, DenseNodeId, &mut E)> {
        self.edge_data_mut_inner(id)
    }
    /// id 为本图节点身份，outgoing 为 true 选出边、false 选入边。
    /// 返回当前关联顺序的借用迭代器；出边按逻辑顺序，入边按插入顺序；失效为空，无副作用。
    fn adjacent(
        &self,
        id: DenseNodeId,
        outgoing: bool,
    ) -> std::iter::Copied<std::slice::Iter<'_, DenseEdgeId>> {
        self.adjacent_inner(id, outgoing)
    }
    /// weight 为移入存储的节点权重；返回新身份并递增版本。
    /// 版本耗尽返回 VersionExhausted，图不变；分配/Drop panic 不捕获。
    fn add_node(&mut self, weight: N) -> Result<DenseNodeId, GraphError> {
        // 设计已确认：检查下一版本，用当前 Vec 长度和新代际构造身份。
        // 追加带权重、代际及空邻接的节点；发布版本并返回身份。
        self.add_node_inner(weight)
    }
    /// source、target 为本图端点，weight 为移入的边权重；允许自环和平行边。
    /// 返回新边身份并在双向邻接末尾登记，版本递增；先校验端点再检查版本。
    /// 端点缺失返回 MissingEndpoint，版本耗尽返回 VersionExhausted，业务错误不改变图。
    fn add_edge(
        &mut self,
        source: DenseNodeId,
        target: DenseNodeId,
        weight: E,
    ) -> Result<DenseEdgeId, GraphError> {
        // 设计已确认：先校验两个端点，再检查下一版本并准备存储。
        // 写入边，按源出边/目标入边顺序登记两条关联，再发布版本。
        self.add_edge_inner(source, target, weight)
    }
    /// id 为本图边身份；有效时删除并返回 true，失效时幂等返回 false 且版本不变。
    /// 版本耗尽返回 VersionExhausted 且图不变；先完成拓扑和版本修复，再销毁权重。
    fn delete_edge(&mut self, id: DenseEdgeId) -> Result<bool, GraphError> {
        // 设计已确认：失效返回 false；预检版本，调用 unlink_edge 的唯一摘边流程。
        // 发布版本，再销毁移出边，返回 true。
        self.delete_edge_inner(id)
    }
    /// id 必须为有效边；返回移出的边对象，断开双向关联并修复紧凑索引。
    /// 不递增版本、不主动销毁返回权重；失效 id 违反内部前提可能 panic。
    fn unlink_edge(&mut self, id: DenseEdgeId) -> Edge<E> {
        // 设计已确认：摘除边和双向关联；末边/身份填洞，修复对应反查或关联身份。
        // 返回移出对象，由调用方在拓扑和版本发布后销毁权重。
        self.unlink_edge_inner(id)
    }
    /// id 为本图节点身份；有效时连同所有关联边删除并返回 true；自环只删除一次。
    /// 失效幂等返回 false；版本耗尽返回 VersionExhausted 且图不变；先修复拓扑再销毁权重。
    fn delete_node(&mut self, id: DenseNodeId) -> Result<bool, GraphError> {
        // 设计已确认：委托 delete_node_tracked 的唯一删节点流程，ids 传 None，不建立批次映射。
        self.delete_node_inner(id)
    }
    /// id 为本图节点身份，ids 为可选批前身份映射；删除语义同 delete_node。
    /// 删除关联边及搬移节点/边时同步 ids；版本耗尽无修改，失效返回 false。
    fn delete_node_tracked(
        &mut self,
        id: DenseNodeId,
        ids: Option<&mut crate::common::BatchIds<DenseNodeId, DenseEdgeId>>,
    ) -> Result<bool, GraphError> {
        // 设计已确认：失效返回 false；预检版本；从出边尾部优先、再入边尾部逐条摘边。
        // 每次同步 ids 中边的删除和末项搬移；节点填洞后修复所有关联边端点及节点映射。
        // 移除节点原身份映射；发布版本，再按原顺序销毁边集合和节点。
        self.delete_node_tracked_inner(id, ids)
    }
    /// id 为当前边身份，ids 为本批双向映射；删除并同步身份失效及搬移位置。
    /// 返回是否删除；失效幂等返回 false，版本耗尽无修改；Drop panic 不捕获。
    fn batch_delete_edge(
        &mut self,
        id: DenseEdgeId,
        ids: &mut crate::common::BatchIds<DenseNodeId, DenseEdgeId>,
    ) -> Result<bool, GraphError> {
        // 设计已确认：失效先返回 false；记录删除前末边身份，再执行 delete_edge。
        // 从 ids 移除被删身份；如末边填洞，登记其当前新位置。
        self.batch_delete_edge_inner(id, ids)
    }
    /// id 为当前节点身份，ids 为本批双向映射；删除并同步关联失效及搬移位置。
    /// 返回是否删除；失效幂等返回 false，版本耗尽无修改；Drop panic 不捕获。
    fn batch_delete_node(
        &mut self,
        id: DenseNodeId,
        ids: &mut crate::common::BatchIds<DenseNodeId, DenseEdgeId>,
    ) -> Result<bool, GraphError> {
        self.batch_delete_node_inner(id, ids)
    }
}
impl<N, E> NodeIndexable for DenseGraph<N, E> {
    /// self 为当前图；返回节点索引上界，无副作用，不一定等于有效节点数。
    fn node_bound(&self) -> usize {
        self.index_node_bound_inner()
    }
    /// id 必须为当前图有效节点身份；返回稳定槽位或当前紧凑位置；无效时断言 panic，无修改。
    fn to_index(&self, id: DenseNodeId) -> usize {
        self.index_to_index_inner(id)
    }
    /// index 为槽位/位置；返回该处完整当前身份，越界或空槽为 None，无副作用。
    fn node_at_index(&self, index: usize) -> Option<DenseNodeId> {
        self.index_node_at_index_inner(index)
    }
}
impl<N, E> DenseNodeIndex for DenseGraph<N, E> {
    /// self 为当前图；返回有效节点数，无副作用。
    fn node_count(&self) -> usize {
        self.dense_node_count_inner()
    }
    /// id 为当前图节点身份；返回当前紧凑位置，失效为 None，无副作用。
    fn to_dense(&self, id: DenseNodeId) -> Option<usize> {
        self.dense_to_dense_inner(id)
    }
    /// index 为当前紧凑位置；返回当前完整节点身份，越界为 None，无副作用。
    fn node_at_dense(&self, index: usize) -> Option<DenseNodeId> {
        self.dense_node_at_dense_inner(index)
    }
}
impl<N, E> crate::batch::BatchStorage for DenseGraph<N, E> {
    /// weight 为新节点权重；转发本类型 add_node 壳，成功返回身份并递增版本，VersionExhausted 无修改。
    fn add_node(&mut self, weight: N) -> Result<DenseNodeId, crate::GraphError> {
        self.protocol_batch_storage_add_node_inner(weight)
    }
    /// source、target 为当前有效端点，weight 为权重；转发本类型 add_edge 壳，返回新边或 MissingEndpoint/VersionExhausted，业务错误无修改。
    fn add_edge(
        &mut self,
        source: DenseNodeId,
        target: DenseNodeId,
        weight: E,
    ) -> Result<DenseEdgeId, crate::GraphError> {
        self.protocol_batch_storage_add_edge_inner(source, target, weight)
    }
    /// id 为当前身份，ids 为双向批前映射；转发本类型同名壳，删除成功同步失效和搬移，失效返回 false，VersionExhausted 无修改。
    fn batch_delete_node(
        &mut self,
        id: DenseNodeId,
        ids: &mut crate::common::BatchIds<DenseNodeId, DenseEdgeId>,
    ) -> Result<bool, crate::GraphError> {
        self.protocol_batch_storage_batch_delete_node_inner(id, ids)
    }
    /// id 为当前身份，ids 为双向批前映射；转发本类型同名壳，删除成功同步失效和搬移，失效返回 false，VersionExhausted 无修改。
    fn batch_delete_edge(
        &mut self,
        id: DenseEdgeId,
        ids: &mut crate::common::BatchIds<DenseNodeId, DenseEdgeId>,
    ) -> Result<bool, crate::GraphError> {
        self.protocol_batch_storage_batch_delete_edge_inner(id, ids)
    }
}
impl<N, E> graph_core::GraphBase for DenseGraph<N, E> {
    type NodeId = DenseNodeId;
    type EdgeId = DenseEdgeId;
}
impl<N, E> Default for DenseGraph<N, E> {
    /// 无参数；返回新空图，等同本类型 new，不修改已有对象。
    fn default() -> Self {
        Self::protocol_default_default_inner()
    }
}
impl<N, E> graph_core::NodeIds for DenseGraph<N, E> {
    type NodeIds<'a>
        = DenseNodes<'a, N>
    where
        Self: 'a;
    /// self 为当前图；返回当前紧凑存储顺序的节点身份枚举，无副作用。
    fn node_ids(&self) -> Self::NodeIds<'_> {
        self.protocol_node_ids_node_ids_inner()
    }
}
impl<N, E> graph_core::EdgeIds for DenseGraph<N, E> {
    type EdgeIds<'a>
        = DenseEdges<'a, E>
    where
        Self: 'a;
    /// self 为当前图；返回当前紧凑存储顺序的边身份枚举，无副作用。
    fn edge_ids(&self) -> Self::EdgeIds<'_> {
        self.protocol_edge_ids_edge_ids_inner()
    }
}
impl<N, E> graph_core::NodeAccess for DenseGraph<N, E> {
    type Node = N;
    type NodeRef<'a>
        = graph_core::NodeReference<DenseNodeId, &'a N>
    where
        Self: 'a;
    /// id 为本图节点身份；返回带身份共享权重引用，失效为 None，无副作用。
    fn node(&self, id: DenseNodeId) -> Option<Self::NodeRef<'_>> {
        self.protocol_node_access_node_inner(id)
    }
}
impl<N, E> graph_core::NodeMut for DenseGraph<N, E> {
    type NodeRefMut<'a>
        = graph_core::NodeReference<DenseNodeId, &'a mut N>
    where
        Self: 'a;
    /// id 为本图节点身份；返回带身份独占权重引用，失效为 None；仅权重可变，不改变版本。
    fn node_mut(&mut self, id: DenseNodeId) -> Option<Self::NodeRefMut<'_>> {
        self.protocol_node_mut_node_mut_inner(id)
    }
}
impl<N, E> graph_core::EdgeAccess for DenseGraph<N, E> {
    type Edge = E;
    type EdgeRef<'a>
        = graph_core::EdgeReference<DenseNodeId, DenseEdgeId, &'a E>
    where
        Self: 'a;
    /// id 为本图边身份；返回携带当前端点的共享权重引用，失效为 None，无副作用。
    fn edge(&self, id: DenseEdgeId) -> Option<Self::EdgeRef<'_>> {
        self.protocol_edge_access_edge_inner(id)
    }
}
impl<N, E> graph_core::EdgeMut for DenseGraph<N, E> {
    type EdgeRefMut<'a>
        = graph_core::EdgeReference<DenseNodeId, DenseEdgeId, &'a mut E>
    where
        Self: 'a;
    /// id 为本图边身份；返回携带当前端点的独占权重引用，失效为 None；端点不可变，权重修改不改变版本。
    fn edge_mut(&mut self, id: DenseEdgeId) -> Option<Self::EdgeRefMut<'_>> {
        self.protocol_edge_mut_edge_mut_inner(id)
    }
}
impl<N, E> graph_core::EdgeEndpoints for DenseGraph<N, E> {
    /// id 为本图边身份；返回当前源、目标，失效为 None，无副作用。
    fn endpoints(&self, id: DenseEdgeId) -> Option<(DenseNodeId, DenseNodeId)> {
        self.protocol_edge_endpoints_endpoints_inner(id)
    }
}
impl<N, E> graph_core::OutEdges for DenseGraph<N, E> {
    type OutEdges<'a>
        = std::iter::Copied<std::slice::Iter<'a, DenseEdgeId>>
    where
        Self: 'a;
    /// node 为本图节点；返回当前后端的出边顺序，失效节点为空，无副作用。
    fn out_edges(&self, node: DenseNodeId) -> Self::OutEdges<'_> {
        self.protocol_out_edges_out_edges_inner(node)
    }
}
impl<N, E> graph_core::InEdges for DenseGraph<N, E> {
    type InEdges<'a>
        = std::iter::Copied<std::slice::Iter<'a, DenseEdgeId>>
    where
        Self: 'a;
    /// node 为本图节点；返回按插入顺序的入边，失效节点为空，无副作用。
    fn in_edges(&self, node: DenseNodeId) -> Self::InEdges<'_> {
        self.protocol_in_edges_in_edges_inner(node)
    }
}
impl<N, E> graph_core::OutNeighbors for DenseGraph<N, E> {
    type OutNeighbors<'a>
        = crate::common::Neighbors<'a, Self>
    where
        Self: 'a;
    /// node 为本图节点；返回出边目标序列，保留自环、平行边重复和邻接顺序，失效节点为空，无副作用。
    fn out_neighbors(&self, node: DenseNodeId) -> Self::OutNeighbors<'_> {
        self.protocol_out_neighbors_out_neighbors_inner(node)
    }
}
impl<N, E> graph_core::InNeighbors for DenseGraph<N, E> {
    type InNeighbors<'a>
        = crate::common::Neighbors<'a, Self>
    where
        Self: 'a;
    /// node 为本图节点；返回入边源序列，保留自环、平行边重复和邻接顺序，失效节点为空，无副作用。
    fn in_neighbors(&self, node: DenseNodeId) -> Self::InNeighbors<'_> {
        self.protocol_in_neighbors_in_neighbors_inner(node)
    }
}
impl<N, E> graph_core::GraphVersion for DenseGraph<N, E> {
    type Version = u64;
    /// self 为当前图；返回单调拓扑版本，成功拓扑或显式顺序变更递增，无副作用。
    fn version(&self) -> u64 {
        self.protocol_graph_version_version_inner()
    }
}
impl<N, E> graph_core::GraphInsert for DenseGraph<N, E> {
    type Node = N;
    type Edge = E;
    type Error = crate::GraphError;
    /// weight 为移入权重；返回新节点身份并递增版本；VersionExhausted 时图不变，流程见本类型 add_node。
    fn insert_node(&mut self, weight: N) -> Result<DenseNodeId, Self::Error> {
        self.protocol_graph_insert_insert_node_inner(weight)
    }
    /// source、target 为本图端点，weight 为移入权重；成功返回新边身份并递增版本；MissingEndpoint/VersionExhausted 无修改，流程见本类型 add_edge。
    fn insert_edge(
        &mut self,
        source: DenseNodeId,
        target: DenseNodeId,
        weight: E,
    ) -> Result<DenseEdgeId, Self::Error> {
        self.protocol_graph_insert_insert_edge_inner(source, target, weight)
    }
}
impl<N, E> graph_core::GraphRemove for DenseGraph<N, E> {
    type Error = crate::GraphError;
    /// id 为本图身份；有效时删除并返回 true、递增版本，失效幂等返回 false；VersionExhausted 时图不变；拓扑发布后销毁权重，流程见本类型 delete_node。
    fn remove_node(&mut self, id: DenseNodeId) -> Result<bool, Self::Error> {
        self.protocol_graph_remove_remove_node_inner(id)
    }
    /// id 为本图身份；有效时删除并返回 true、递增版本，失效幂等返回 false；VersionExhausted 时图不变；拓扑发布后销毁权重，流程见本类型 delete_edge。
    fn remove_edge(&mut self, id: DenseEdgeId) -> Result<bool, Self::Error> {
        self.protocol_graph_remove_remove_edge_inner(id)
    }
}
impl<N, E> graph_core::Visitable for DenseGraph<N, E> {
    type Map = VecVisitMap;
    /// self 为当前图；返回按 node_bound 创建的独立清零位图，无图副作用；拓扑改变后必须重建。
    fn visit_map(&self) -> Self::Map {
        self.protocol_visitable_visit_map_inner()
    }
}
impl<N, E> graph_core::GraphSnapshot for DenseGraph<N, E> {
    type Error = std::convert::Infallible;
    type View<'a>
        = &'a Self
    where
        Self: 'a;
    // 拓扑只能通过 &mut Self 修改；N/E 可能包含内部可变性，属性不保证固定。
    const DATA_STABLE: bool = false;
    /// self 为共享图；返回借用自身的固定拓扑视图，无业务错误、无副作用；内部可变权重不保证固定（DATA_STABLE=false）。
    fn snapshot(&self) -> Result<Self::View<'_>, Self::Error> {
        self.protocol_graph_snapshot_snapshot_inner()
    }
}
impl<N, E, Q: Fn(&N) -> bool + ?Sized> graph_query::NodeSearch<Q> for DenseGraph<N, E> {
    type Error = std::convert::Infallible;
    type Iter<'a>
        = crate::common::NodeMatches<'a, Self, Q>
    where
        Self: 'a,
        Q: 'a;
    /// 借用权重谓词执行全扫描；不会创建属性索引，谓词 panic 原样传播。
    /// query 为借用的节点权重谓词；返回按枚举顺序的惰性扫描，无业务错误，不建索引，谓词 panic 传播，不修改图。
    fn search_nodes<'a>(&'a self, query: &'a Q) -> Result<Self::Iter<'a>, Self::Error> {
        self.protocol_node_search_search_nodes_inner(query)
    }
}
impl<N, E, Q: Fn(&E) -> bool + ?Sized> graph_query::EdgeSearch<Q> for DenseGraph<N, E> {
    type Error = std::convert::Infallible;
    type Iter<'a>
        = crate::common::EdgeMatches<'a, Self, Q>
    where
        Self: 'a,
        Q: 'a;
    /// query 为借用的边权重谓词；返回按枚举顺序的惰性扫描，无业务错误，不建索引，谓词 panic 传播，不修改图。
    fn search_edges<'a>(&'a self, query: &'a Q) -> Result<Self::Iter<'a>, Self::Error> {
        self.protocol_edge_search_search_edges_inner(query)
    }
}
impl<N, E> graph_core::GraphBatchEdit for DenseGraph<N, E> {
    type Node = N;
    type Edge = E;
    type Error = crate::GraphError;
    /// 按批前身份执行；稠密删除的移动会在批内映射；身份有效期受各存储代际边界限制。
    /// 返回的稠密位置为各项执行时的位置，后续删除可能使它失效。
    /// edits 按批前身份、输入顺序消费；返回执行时身份结果，后续搬移可能使其失效；首错返回下标和已完成前缀并保留其修改，空批无修改；核心流程见 crate::batch::edit_batch。
    fn edit_batch(
        &mut self,
        edits: Vec<graph_core::BatchOperation<Self>>,
    ) -> graph_core::BatchOutcome<Self> {
        self.protocol_graph_batch_edit_edit_batch_inner(edits)
    }
}
impl<N: Clone, E: Clone> graph_core::AtomicGraphBatchEdit for DenseGraph<N, E> {
    /// 在克隆的结构与权重上执行，全部成功后替换存储；成本为本图 Clone 加批次执行，见各存储类型的克隆成本说明。
    /// Clone 不隔离权重内部共享状态；操作不通过共享权重修改拓扑。
    /// panic 不承诺回滚；业务 Drop panic 时已发布拓扑仍自洽。
    /// 可继续使用范围按阶段区分，见 crate::batch::edit_batch_atomic 的 panic 契约。
    /// edits 同普通批语义；克隆执行后全成功才发布，错误保留原拓扑并返回下标/原因；空批不克隆，无操作删除不替换权重；Clone 不隔离内部共享，panic 不承诺回滚，流程见 crate::batch::edit_batch_atomic。
    fn edit_batch_atomic(
        &mut self,
        edits: Vec<graph_core::BatchOperation<Self>>,
    ) -> graph_core::AtomicBatchOutcome<Self> {
        self.protocol_atomic_graph_batch_edit_edit_batch_atomic_inner(edits)
    }
}
