//! SlotMap 稳定代际身份及共享 deque 邻接；边的双向链接均由存储私有维护。
use crate::{GraphError, SlotVisitMap};
use graph_core::{DenseNodeIndex, NodeIndexable};

#[path = "sparse_inner.rs"]
mod sparse_inner;
use pi_slot_deque::{Deque, DequeStorage};
use pi_slotmap::{new_key_type, Key, SlotMap};

new_key_type! {
    /// 稀疏节点代际键，仅可用于创建它的图；失效保证限于同槽位代际尚未回绕的区间。
    pub struct SparseNodeId;
    /// 稀疏边代际键；自环和平行边分别拥有独立身份，回绕边界与 SparseGraph 相同。
    pub struct SparseEdgeId;
    /// 私有邻接链接代际键；仅属于本图的共享链接池。
    struct LinkId;
}

/// 稀疏图出邻接重排错误；正常返回错误时图及版本保持原状。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SparseOrderError {
    /// 待重排节点不存在；优先于其他输入错误报告。
    MissingNode,
    /// 完整排列遗漏、重复、含失效边或非本节点出边。
    InvalidPermutation,
    /// 单边移动的 edge 或 before 不是本节点的有效出边。
    InvalidOutEdge,
    /// 实际变化需要新版本，但 u64 版本已经耗尽；无操作不报此错。
    VersionExhausted,
}

impl<N, E> graph_core::OrderedOutEdges for SparseGraph<N, E> {}

/// 节点、边和邻接均为普通共享借用，不持有排他的运行期读锁。
impl<N, E> graph_core::CoexistingGraphRead for SparseGraph<N, E> {}

/// 正常错误在准备阶段返回；成功提交后不再返回 Err，不包含 panic 回滚。
impl<N, E> graph_core::AtomicGraphInsert for SparseGraph<N, E> {}

/// 单次删除在提交前完成可失败检查；正常错误保留全部可观察状态。
impl<N, E> graph_core::AtomicGraphRemove for SparseGraph<N, E> {}

impl<N, E> graph_core::ReorderOutEdges for SparseGraph<N, E> {
    type Error = SparseOrderError;

    /// # 用途
    /// node 为本图节点，edges 为其完整出边排列；返回是否发生变化。
    /// 先验证节点和排列，再识别无操作，最后检查版本并准备重排。
    /// 错误映射见 SparseOrderError，失败保持图不变；身份和入边顺序不变。
    /// 目标复杂度 O(d) 时间及 O(d) 临时空间，d 为该节点出度。
    /// # Panics
    /// 分配失败沿用 Rust 容器行为，不保证转换为 SparseOrderError；不捕获 panic，
    /// 不承诺任意 panic 后恢复。Err 的原子性保证不扩展为通用 panic 回滚保证。
    fn reorder_out_edges(
        &mut self,
        node: SparseNodeId,
        edges: &[SparseEdgeId],
    ) -> Result<bool, Self::Error> {
        // 设计已确认：完整校验并识别无操作；变更前检查版本、准备全部资源。
        // 仅调整源节点出向关联，维护边的 out_link；不改 in_link 或主身份表。
        // 发布最终顺序及一次新版本；不得通过删除再插入实体边实现。
        self.reorder_out_edges_inner(node, edges)
    }

    /// # 用途
    /// node 为本图节点；edge 为移动边；before 为目标边，None 表示末尾。
    /// 先验证节点及两条边的归属，自身/原位移动为无操作，返回是否改变顺序。
    /// 原子提交、版本及错误状态遵循 graph_core::ReorderOutEdges。
    /// 目标复杂度 O(d) 时间及 O(d) 临时空间，不承诺单边移动为 O(1)。
    /// 分配与 panic 边界沿用 Self::reorder_out_edges，不承诺通用 panic 回滚。
    fn move_out_edge_before(
        &mut self,
        node: SparseNodeId,
        edge: SparseEdgeId,
        before: Option<SparseEdgeId>,
    ) -> Result<bool, Self::Error> {
        // 设计已确认：验证节点和边归属，构造保持其他边相对顺序的最终排列。
        // 完整提交流程复用 ReorderOutEdges::reorder_out_edges，不发布中间版本。
        self.move_out_edge_before_inner(node, edge, before)
    }
}
/// 稀疏节点生产状态；dense 与 node_ids 互为反查，邻接链接来自本图共享池。
struct Node<N> {
    /// 本存储拥有的业务权重；可变访问不递增拓扑版本。
    weight: N,
    /// 在紧凑身份表中的位置；末项填洞时同步反查。
    dense: usize,
    /// 显式逻辑顺序的出边关联；初始按插入顺序，允许原子重排。
    outgoing: Deque<LinkId, SparseEdgeId>,
    /// 按插入顺序保存的入边关联；删除保留其余关联相对顺序。
    incoming: Deque<LinkId, SparseEdgeId>,
}
/// 稀疏边生产状态；两个链接分别属于源出队列和目标入队列。
struct Edge<E> {
    /// 本存储拥有的业务权重；可变访问不递增拓扑版本。
    weight: E,
    /// 源节点的当前完整身份；必须与源节点出边关联一致。
    source: SparseNodeId,
    /// 目标节点的当前完整身份；必须与目标节点入边关联一致。
    target: SparseNodeId,
    /// 在紧凑身份表中的位置；末项填洞时同步反查。
    dense: usize,
    /// 共享链接池中源节点出向关联的键；必须指向本边。
    out_link: LinkId,
    /// 共享链接池中目标节点入向关联的键；必须指向本边。
    in_link: LinkId,
}

/// 稳定 ID 的有向多重图；节点/边插入与单边删除为 O(1)，删节点为 O(关联边数)。
/// 枚举按紧凑身份表顺序，删除时末项填洞；出邻接按显式顺序，入邻接按插入顺序。
/// 新边追加到出/入序列末尾，删除保留幸存关联相对顺序；重排不改变入邻接。
/// pi_slotmap 0.5 默认槽位代际在同槽位约 2^31 次删除/复用后重复；不得将失效键保留至回绕后使用。
/// u64 拓扑版本不阻止较早的槽位回绕；不提供整个图生命周期内旧键永不复活的保证。
/// Clone 的结构成本为 O(Sn + Se + Bn + V + E)：Sn/Se 为已初始化节点/边槽位数（含空洞），
/// Bn 为节点槽位反查表长度，V/E 为活节点/边数；权重 Clone 成本另计。
pub struct SparseGraph<N, E> {
    /// 节点主存储；每个有效身份仅对应一项，内部反查与关联保持一致。
    nodes: SlotMap<SparseNodeId, Node<N>>,
    /// 边主存储；端点与双向邻接保持一致。
    edges: SlotMap<SparseEdgeId, Edge<E>>,
    /// 全图共享双向关联池；每条活边拥有彼此独立的出、入链接。
    links: DequeStorage<LinkId, SparseEdgeId>,
    /// 紧凑节点身份表；与节点 dense 字段互为反查。
    node_ids: Vec<SparseNodeId>,
    /// 紧凑边身份表；与边 dense 字段互为反查。
    edge_ids: Vec<SparseEdgeId>,
    // 槽位反查保留完整代际键，避免通过索引扫描或伪造当前版本。
    /// 槽位到完整代际键的反查；空槽为 None，删除后清空。
    slots: Vec<Option<SparseNodeId>>,
    /// 成功拓扑或出邻接顺序修改的单调版本；权重修改与无操作不改变它。
    version: u64,
}

/// 私有链接类型不泄漏给调用者；空或无效节点产生空迭代。
pub struct SparseEdges<'a> {
    /// 借用现存关联序列的迭代状态；无效节点为 None，不承载图主状态。
    inner: Option<pi_slot_deque::Iter<'a, LinkId, SparseEdgeId>>,
}
impl Iterator for SparseEdges<'_> {
    type Item = SparseEdgeId;
    /// self 为剩余借用迭代状态；返回下一个身份，耗尽为 None，只推进迭代器、不修改图。
    fn next(&mut self) -> Option<Self::Item> {
        self.inner.as_mut()?.next().copied()
    }
}

impl<N, E> SparseGraph<N, E> {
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
    /// self 为当前图；返回借用的节点身份枚举，按当前紧凑存储顺序，无副作用。
    fn node_keys(&self) -> std::iter::Copied<std::slice::Iter<'_, SparseNodeId>> {
        self.node_keys_inner()
    }
    /// self 为当前图；返回借用的边身份枚举，按当前紧凑存储顺序，无副作用。
    fn edge_keys(&self) -> std::iter::Copied<std::slice::Iter<'_, SparseEdgeId>> {
        self.edge_keys_inner()
    }
    /// id 为本图节点身份；返回共享权重借用，失效为 None，不修改状态。
    fn node_weight(&self, id: SparseNodeId) -> Option<&N> {
        self.node_weight_inner(id)
    }
    /// id 为本图节点身份；返回独占权重借用，失效为 None；修改权重不改变拓扑版本。
    fn node_weight_mut(&mut self, id: SparseNodeId) -> Option<&mut N> {
        self.node_weight_mut_inner(id)
    }
    /// id 为本图边身份；返回当前源、目标及共享权重，失效为 None，无副作用。
    fn edge_data(&self, id: SparseEdgeId) -> Option<(SparseNodeId, SparseNodeId, &E)> {
        self.edge_data_inner(id)
    }
    /// id 为本图边身份；返回当前源、目标及独占权重，失效为 None；仅权重可变，版本不变。
    fn edge_data_mut(&mut self, id: SparseEdgeId) -> Option<(SparseNodeId, SparseNodeId, &mut E)> {
        self.edge_data_mut_inner(id)
    }
    /// id 为本图节点身份，outgoing 为 true 选出边、false 选入边。
    /// 返回当前关联顺序的借用迭代器；出边可重排，入边按插入顺序；失效为空。
    fn adjacent(&self, id: SparseNodeId, outgoing: bool) -> SparseEdges<'_> {
        self.adjacent_inner(id, outgoing)
    }
    /// weight 为移入存储的节点权重；返回新身份并递增版本。
    /// 版本耗尽返回 VersionExhausted，图不变；分配/Drop panic 不捕获。
    fn add_node(&mut self, weight: N) -> Result<SparseNodeId, GraphError> {
        // 设计已确认：检查下一版本；准备容量，写入带权重的节点和空邻接。
        // 登记本存储索引/反查后发布版本，返回新身份。
        self.add_node_inner(weight)
    }
    /// source、target 为本图端点，weight 为移入的边权重；允许自环和平行边。
    /// 返回新边身份并在双向邻接末尾登记，版本递增；先校验端点再检查版本。
    /// 端点缺失返回 MissingEndpoint，版本耗尽返回 VersionExhausted，业务错误不改变图。
    fn add_edge(
        &mut self,
        source: SparseNodeId,
        target: SparseNodeId,
        weight: E,
    ) -> Result<SparseEdgeId, GraphError> {
        // 设计已确认：先校验两个端点，再检查下一版本并准备存储。
        // 写入边，按源出边/目标入边顺序登记两条关联，再发布版本。
        self.add_edge_inner(source, target, weight)
    }
    /// id 必须为有效边；返回移出的边对象，断开双向关联并修复紧凑索引。
    /// 不递增版本、不主动销毁返回权重；失效 id 违反内部前提可能 panic。
    fn unlink_edge(&mut self, id: SparseEdgeId) -> Edge<E> {
        // 设计已确认：摘除边和双向关联；末边/身份填洞，修复对应反查或关联身份。
        // 返回移出对象，由调用方在拓扑和版本发布后销毁权重。
        self.unlink_edge_inner(id)
    }
    /// id 为本图边身份；有效时删除并返回 true，失效时幂等返回 false 且版本不变。
    /// 版本耗尽返回 VersionExhausted 且图不变；先完成拓扑和版本修复，再销毁权重。
    fn delete_edge(&mut self, id: SparseEdgeId) -> Result<bool, GraphError> {
        // 设计已确认：失效返回 false；预检版本，调用 unlink_edge 的唯一摘边流程。
        // 发布版本，再销毁移出边，返回 true。
        self.delete_edge_inner(id)
    }
    /// id 为本图节点身份；有效时连同所有关联边删除并返回 true；自环只删除一次。
    /// 失效幂等返回 false；版本耗尽返回 VersionExhausted 且图不变；先修复拓扑再销毁权重。
    fn delete_node(&mut self, id: SparseNodeId) -> Result<bool, GraphError> {
        // 设计已确认：失效返回 false；预检版本；按当前出边优先、再入边顺序逐条摘边，自环不重复。
        // 摘除节点，紧凑身份表填洞并修复反查，清槽位，发布版本后销毁边和节点。
        self.delete_node_inner(id)
    }
    /// id 为当前边身份，ids 为本批双向映射；删除并同步身份失效及搬移位置。
    /// 返回是否删除；失效幂等返回 false，版本耗尽无修改；Drop panic 不捕获。
    fn batch_delete_edge(
        &mut self,
        id: SparseEdgeId,
        ids: &mut crate::common::BatchIds<SparseNodeId, SparseEdgeId>,
    ) -> Result<bool, GraphError> {
        // 设计已确认：调用 delete_edge；成功时从 ids 移除该边的批前身份，不存在位置搬移。
        self.batch_delete_edge_inner(id, ids)
    }
    /// id 为当前节点身份，ids 为本批双向映射；删除并同步关联失效及搬移位置。
    /// 返回是否删除；失效幂等返回 false，版本耗尽无修改；Drop panic 不捕获。
    fn batch_delete_node(
        &mut self,
        id: SparseNodeId,
        ids: &mut crate::common::BatchIds<SparseNodeId, SparseEdgeId>,
    ) -> Result<bool, GraphError> {
        // 设计已确认：先按出边、入边顺序收集当前关联身份，再执行 delete_node。
        // 删除成功才从 ids 移除节点和全部收集边；自环重复移除幂等。
        self.batch_delete_node_inner(id, ids)
    }
}

// Deque 不允许直接 Clone；重建各自链接，保留节点/边 SlotMap 的完整代际身份。
impl<N: Clone, E: Clone> Clone for SparseGraph<N, E> {
    /// self 为源对象；返回独立拓扑并保持完整身份、版本与顺序，权重依其 Clone 语义。
    /// Clone/分配 panic 原样传播，不修改源图；权重的内部共享状态不保证隔离。
    fn clone(&self) -> Self {
        // 设计已确认：克隆节点和边的权重与完整代际身份；节点克隆暂留空邻接。
        // 按各节点原双向邻接顺序在独立链接池重建并回写边链接；复制索引与版本。
        self.clone_graph_inner()
    }
}
impl<N: Clone> Clone for Node<N> {
    /// self 为源节点；克隆 weight、复制 dense，但双向邻接置空，供 SparseGraph::clone 重建。
    /// 返回值不是已链接节点；权重 Clone panic 传播，不修改源节点。
    fn clone(&self) -> Self {
        Self {
            weight: self.weight.clone(),
            dense: self.dense,
            outgoing: Deque::new(),
            incoming: Deque::new(),
        }
    }
}
impl<E: Clone> Clone for Edge<E> {
    /// self 为源边；克隆 weight，原样复制端点、dense 和旧链接键。
    /// 返回值的链接键由 SparseGraph::clone 重建后替换；Clone panic 传播，不修改源边。
    fn clone(&self) -> Self {
        Self {
            weight: self.weight.clone(),
            source: self.source,
            target: self.target,
            dense: self.dense,
            out_link: self.out_link,
            in_link: self.in_link,
        }
    }
}
impl<N, E> NodeIndexable for SparseGraph<N, E> {
    /// self 为当前图；返回节点索引上界，无副作用，不一定等于有效节点数。
    fn node_bound(&self) -> usize {
        self.index_node_bound_inner()
    }
    /// id 必须为当前图有效节点身份；返回稳定槽位或当前紧凑位置；无效时断言 panic，无修改。
    fn to_index(&self, id: SparseNodeId) -> usize {
        self.index_to_index_inner(id)
    }
    /// index 为槽位/位置；返回该处完整当前身份，越界或空槽为 None，无副作用。
    fn node_at_index(&self, index: usize) -> Option<SparseNodeId> {
        self.index_node_at_index_inner(index)
    }
}
impl<N, E> DenseNodeIndex for SparseGraph<N, E> {
    /// self 为当前图；返回有效节点数，无副作用。
    fn node_count(&self) -> usize {
        self.dense_node_count_inner()
    }
    /// id 为当前图节点身份；返回当前紧凑位置，失效为 None，无副作用。
    fn to_dense(&self, id: SparseNodeId) -> Option<usize> {
        self.dense_to_dense_inner(id)
    }
    /// index 为当前紧凑位置；返回当前完整节点身份，越界为 None，无副作用。
    fn node_at_dense(&self, index: usize) -> Option<SparseNodeId> {
        self.dense_node_at_dense_inner(index)
    }
}
impl<N, E> crate::batch::BatchStorage for SparseGraph<N, E> {
    /// weight 为新节点权重；转发本类型 add_node 壳，成功返回身份并递增版本，VersionExhausted 无修改。
    fn add_node(&mut self, weight: N) -> Result<SparseNodeId, crate::GraphError> {
        self.protocol_batch_storage_add_node_inner(weight)
    }
    /// source、target 为当前有效端点，weight 为权重；转发本类型 add_edge 壳，返回新边或 MissingEndpoint/VersionExhausted，业务错误无修改。
    fn add_edge(
        &mut self,
        source: SparseNodeId,
        target: SparseNodeId,
        weight: E,
    ) -> Result<SparseEdgeId, crate::GraphError> {
        self.protocol_batch_storage_add_edge_inner(source, target, weight)
    }
    /// id 为当前身份，ids 为双向批前映射；转发本类型同名壳，删除成功同步失效和搬移，失效返回 false，VersionExhausted 无修改。
    fn batch_delete_node(
        &mut self,
        id: SparseNodeId,
        ids: &mut crate::common::BatchIds<SparseNodeId, SparseEdgeId>,
    ) -> Result<bool, crate::GraphError> {
        self.protocol_batch_storage_batch_delete_node_inner(id, ids)
    }
    /// id 为当前身份，ids 为双向批前映射；转发本类型同名壳，删除成功同步失效和搬移，失效返回 false，VersionExhausted 无修改。
    fn batch_delete_edge(
        &mut self,
        id: SparseEdgeId,
        ids: &mut crate::common::BatchIds<SparseNodeId, SparseEdgeId>,
    ) -> Result<bool, crate::GraphError> {
        self.protocol_batch_storage_batch_delete_edge_inner(id, ids)
    }
}
impl<N, E> graph_core::GraphBase for SparseGraph<N, E> {
    type NodeId = SparseNodeId;
    type EdgeId = SparseEdgeId;
}
impl<N, E> Default for SparseGraph<N, E> {
    /// 无参数；返回新空图，等同本类型 new，不修改已有对象。
    fn default() -> Self {
        Self::protocol_default_default_inner()
    }
}
impl<N, E> graph_core::NodeIds for SparseGraph<N, E> {
    type NodeIds<'a>
        = std::iter::Copied<std::slice::Iter<'a, SparseNodeId>>
    where
        Self: 'a;
    /// self 为当前图；返回当前紧凑存储顺序的节点身份枚举，无副作用。
    fn node_ids(&self) -> Self::NodeIds<'_> {
        self.protocol_node_ids_node_ids_inner()
    }
}
impl<N, E> graph_core::EdgeIds for SparseGraph<N, E> {
    type EdgeIds<'a>
        = std::iter::Copied<std::slice::Iter<'a, SparseEdgeId>>
    where
        Self: 'a;
    /// self 为当前图；返回当前紧凑存储顺序的边身份枚举，无副作用。
    fn edge_ids(&self) -> Self::EdgeIds<'_> {
        self.protocol_edge_ids_edge_ids_inner()
    }
}
impl<N, E> graph_core::NodeAccess for SparseGraph<N, E> {
    type Node = N;
    type NodeRef<'a>
        = graph_core::NodeReference<SparseNodeId, &'a N>
    where
        Self: 'a;
    /// id 为本图节点身份；返回带身份共享权重引用，失效为 None，无副作用。
    fn node(&self, id: SparseNodeId) -> Option<Self::NodeRef<'_>> {
        self.protocol_node_access_node_inner(id)
    }
}
impl<N, E> graph_core::NodeMut for SparseGraph<N, E> {
    type NodeRefMut<'a>
        = graph_core::NodeReference<SparseNodeId, &'a mut N>
    where
        Self: 'a;
    /// id 为本图节点身份；返回带身份独占权重引用，失效为 None；仅权重可变，不改变版本。
    fn node_mut(&mut self, id: SparseNodeId) -> Option<Self::NodeRefMut<'_>> {
        self.protocol_node_mut_node_mut_inner(id)
    }
}
impl<N, E> graph_core::EdgeAccess for SparseGraph<N, E> {
    type Edge = E;
    type EdgeRef<'a>
        = graph_core::EdgeReference<SparseNodeId, SparseEdgeId, &'a E>
    where
        Self: 'a;
    /// id 为本图边身份；返回携带当前端点的共享权重引用，失效为 None，无副作用。
    fn edge(&self, id: SparseEdgeId) -> Option<Self::EdgeRef<'_>> {
        self.protocol_edge_access_edge_inner(id)
    }
}
impl<N, E> graph_core::EdgeMut for SparseGraph<N, E> {
    type EdgeRefMut<'a>
        = graph_core::EdgeReference<SparseNodeId, SparseEdgeId, &'a mut E>
    where
        Self: 'a;
    /// id 为本图边身份；返回携带当前端点的独占权重引用，失效为 None；端点不可变，权重修改不改变版本。
    fn edge_mut(&mut self, id: SparseEdgeId) -> Option<Self::EdgeRefMut<'_>> {
        self.protocol_edge_mut_edge_mut_inner(id)
    }
}
impl<N, E> graph_core::EdgeEndpoints for SparseGraph<N, E> {
    /// id 为本图边身份；返回当前源、目标，失效为 None，无副作用。
    fn endpoints(&self, id: SparseEdgeId) -> Option<(SparseNodeId, SparseNodeId)> {
        self.protocol_edge_endpoints_endpoints_inner(id)
    }
}
impl<N, E> graph_core::OutEdges for SparseGraph<N, E> {
    type OutEdges<'a>
        = SparseEdges<'a>
    where
        Self: 'a;
    /// node 为本图节点；返回当前后端的出边顺序，失效节点为空，无副作用。
    fn out_edges(&self, node: SparseNodeId) -> Self::OutEdges<'_> {
        self.protocol_out_edges_out_edges_inner(node)
    }
}
impl<N, E> graph_core::InEdges for SparseGraph<N, E> {
    type InEdges<'a>
        = SparseEdges<'a>
    where
        Self: 'a;
    /// node 为本图节点；返回按插入顺序的入边，失效节点为空，无副作用。
    fn in_edges(&self, node: SparseNodeId) -> Self::InEdges<'_> {
        self.protocol_in_edges_in_edges_inner(node)
    }
}
impl<N, E> graph_core::OutNeighbors for SparseGraph<N, E> {
    type OutNeighbors<'a>
        = crate::common::Neighbors<'a, Self>
    where
        Self: 'a;
    /// node 为本图节点；返回出边目标序列，保留自环、平行边重复和邻接顺序，失效节点为空，无副作用。
    fn out_neighbors(&self, node: SparseNodeId) -> Self::OutNeighbors<'_> {
        self.protocol_out_neighbors_out_neighbors_inner(node)
    }
}
impl<N, E> graph_core::InNeighbors for SparseGraph<N, E> {
    type InNeighbors<'a>
        = crate::common::Neighbors<'a, Self>
    where
        Self: 'a;
    /// node 为本图节点；返回入边源序列，保留自环、平行边重复和邻接顺序，失效节点为空，无副作用。
    fn in_neighbors(&self, node: SparseNodeId) -> Self::InNeighbors<'_> {
        self.protocol_in_neighbors_in_neighbors_inner(node)
    }
}
impl<N, E> graph_core::GraphVersion for SparseGraph<N, E> {
    type Version = u64;
    /// self 为当前图；返回单调拓扑版本，成功拓扑或显式顺序变更递增，无副作用。
    fn version(&self) -> u64 {
        self.protocol_graph_version_version_inner()
    }
}
impl<N, E> graph_core::GraphInsert for SparseGraph<N, E> {
    type Node = N;
    type Edge = E;
    type Error = crate::GraphError;
    /// weight 为移入权重；返回新节点身份并递增版本；VersionExhausted 时图不变，流程见本类型 add_node。
    fn insert_node(&mut self, weight: N) -> Result<SparseNodeId, Self::Error> {
        self.protocol_graph_insert_insert_node_inner(weight)
    }
    /// source、target 为本图端点，weight 为移入权重；成功返回新边身份并递增版本；MissingEndpoint/VersionExhausted 无修改，流程见本类型 add_edge。
    fn insert_edge(
        &mut self,
        source: SparseNodeId,
        target: SparseNodeId,
        weight: E,
    ) -> Result<SparseEdgeId, Self::Error> {
        self.protocol_graph_insert_insert_edge_inner(source, target, weight)
    }
}
impl<N, E> graph_core::GraphRemove for SparseGraph<N, E> {
    type Error = crate::GraphError;
    /// id 为本图身份；有效时删除并返回 true、递增版本，失效幂等返回 false；VersionExhausted 时图不变；拓扑发布后销毁权重，流程见本类型 delete_node。
    fn remove_node(&mut self, id: SparseNodeId) -> Result<bool, Self::Error> {
        self.protocol_graph_remove_remove_node_inner(id)
    }
    /// id 为本图身份；有效时删除并返回 true、递增版本，失效幂等返回 false；VersionExhausted 时图不变；拓扑发布后销毁权重，流程见本类型 delete_edge。
    fn remove_edge(&mut self, id: SparseEdgeId) -> Result<bool, Self::Error> {
        self.protocol_graph_remove_remove_edge_inner(id)
    }
}
impl<N, E> graph_core::Visitable for SparseGraph<N, E> {
    type Map = SlotVisitMap<SparseNodeId>;
    /// self 为当前图；返回按 node_bound 创建的独立清零位图，无图副作用；拓扑改变后必须重建。
    fn visit_map(&self) -> Self::Map {
        self.protocol_visitable_visit_map_inner()
    }
}
impl<N, E> graph_core::GraphSnapshot for SparseGraph<N, E> {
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
impl<N, E, Q: Fn(&N) -> bool + ?Sized> graph_query::NodeSearch<Q> for SparseGraph<N, E> {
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
impl<N, E, Q: Fn(&E) -> bool + ?Sized> graph_query::EdgeSearch<Q> for SparseGraph<N, E> {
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
impl<N, E> graph_core::GraphBatchEdit for SparseGraph<N, E> {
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
impl<N: Clone, E: Clone> graph_core::AtomicGraphBatchEdit for SparseGraph<N, E> {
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
