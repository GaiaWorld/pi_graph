//! 拥有现有存储的端口图；校验连接并维护动态端口历史与独立修订号。
//! 首个后端为 SparseGraph，其他后端仅在满足能力与原子性契约后适用。
use graph_core::{
    EdgeAccess, EdgeIds, GraphBase, GraphInsert, GraphRemove, InEdges, NodeAccess, NodeIds,
    NodeMut, NodePorts, NodeRef, OutEdges, PortAccess,
};
use std::collections::{HashMap, HashSet};
use std::marker::PhantomData;

impl<G> graph_core::PortIds for PortGraph<G>
where
    G: NodeAccess,
    G::Node: NodePorts + Sized,
{
    /// 拥有编号列表，取得后不依赖已释放的临时节点 Guard。
    type InputPorts<'a>
        = std::vec::IntoIter<Self::PortId>
    where
        Self: 'a;
    /// 拥有编号列表，不扩大元数据借用有效期。
    type OutputPorts<'a>
        = std::vec::IntoIter<Self::PortId>
    where
        Self: 'a;
    /// # 用途
    /// node 为节点身份，缺失为空；收集全部输入编号，O(输入端口数) 时间与空间，不修改图。
    fn input_ports(&self, node: G::NodeId) -> Self::InputPorts<'_> {
        self.input_ports_inner(node)
    }
    /// # 用途
    /// node 为节点身份，缺失为空；收集全部输出编号，O(输出端口数) 时间与空间，不修改图。
    fn output_ports(&self, node: G::NodeId) -> Self::OutputPorts<'_> {
        self.output_ports_inner(node)
    }
}

impl<G> graph_core::NodeIds for PortGraph<G>
where
    G: NodeAccess + graph_core::NodeIds,
    G::Node: NodePorts + Sized,
{
    /// 原样复用底层迭代器，不分配或改变身份及顺序。
    type NodeIds<'a>
        = G::NodeIds<'a>
    where
        Self: 'a;
    /// # 用途
    /// 枚举全部可见身份，每个恰好一次；不改变图，顺序及资源约束沿用底层。
    fn node_ids(&self) -> Self::NodeIds<'_> {
        self.storage.node_ids()
    }
}

impl<G> graph_core::EdgeIds for PortGraph<G>
where
    G: NodeAccess + graph_core::EdgeIds,
    G::Node: NodePorts + Sized,
{
    /// 原样复用底层迭代器，不分配或改变身份及顺序。
    type EdgeIds<'a>
        = G::EdgeIds<'a>
    where
        Self: 'a;
    /// # 用途
    /// 枚举全部可见身份，每个恰好一次；不改变图，顺序及资源约束沿用底层。
    fn edge_ids(&self) -> Self::EdgeIds<'_> {
        self.storage.edge_ids()
    }
}

impl<G> graph_core::InEdges for PortGraph<G>
where
    G: NodeAccess + graph_core::InEdges,
    G::Node: NodePorts + Sized,
{
    /// 原样复用底层迭代器，不分配或改变身份及顺序。
    type InEdges<'a>
        = G::InEdges<'a>
    where
        Self: 'a;
    /// # 用途
    /// node 为待查节点，缺失返回空迭代器；不改变图，顺序及资源约束沿用底层。
    fn in_edges(&self, node: G::NodeId) -> Self::InEdges<'_> {
        self.storage.in_edges(node)
    }
}

impl<G> graph_core::OutEdges for PortGraph<G>
where
    G: NodeAccess + graph_core::OutEdges,
    G::Node: NodePorts + Sized,
{
    /// 原样复用底层迭代器，不分配或改变身份及顺序。
    type OutEdges<'a>
        = G::OutEdges<'a>
    where
        Self: 'a;
    /// # 用途
    /// node 为待查节点，缺失返回空迭代器；不改变图，顺序及资源约束沿用底层。
    fn out_edges(&self, node: G::NodeId) -> Self::OutEdges<'_> {
        self.storage.out_edges(node)
    }
}

impl<G> graph_core::InNeighbors for PortGraph<G>
where
    G: NodeAccess + graph_core::InNeighbors,
    G::Node: NodePorts + Sized,
{
    /// 原样复用底层迭代器，不分配或改变身份及顺序。
    type InNeighbors<'a>
        = G::InNeighbors<'a>
    where
        Self: 'a;
    /// # 用途
    /// node 为待查节点，缺失返回空迭代器；不改变图，顺序及资源约束沿用底层。
    fn in_neighbors(&self, node: G::NodeId) -> Self::InNeighbors<'_> {
        self.storage.in_neighbors(node)
    }
}

impl<G> graph_core::OutNeighbors for PortGraph<G>
where
    G: NodeAccess + graph_core::OutNeighbors,
    G::Node: NodePorts + Sized,
{
    /// 原样复用底层迭代器，不分配或改变身份及顺序。
    type OutNeighbors<'a>
        = G::OutNeighbors<'a>
    where
        Self: 'a;
    /// # 用途
    /// node 为待查节点，缺失返回空迭代器；不改变图，顺序及资源约束沿用底层。
    fn out_neighbors(&self, node: G::NodeId) -> Self::OutNeighbors<'_> {
        self.storage.out_neighbors(node)
    }
}

#[path = "port_graph_inner.rs"]
mod port_graph_inner;

/// 持有底层边引用或 Guard，仅把业务权重投影为 E，不公开可改写的端口记录。
pub struct PortEdgeView<R, E, P>
where
    R: graph_core::EdgeRef<Weight = PortEdge<E, P>>,
{
    /// 底层边访问对象，维护身份、节点端点与业务借用的共同有效期。
    edge: R,
    /// 关联业务数据和编号类型，不拥有额外业务值。
    marker: PhantomData<fn() -> (E, P)>,
}

impl<R, E, P> graph_core::EdgeRef for PortEdgeView<R, E, P>
where
    R: graph_core::EdgeRef<Weight = PortEdge<E, P>>,
{
    /// 沿用底层节点身份。
    type NodeId = R::NodeId;
    /// 沿用底层边身份。
    type EdgeId = R::EdgeId;
    /// 对外只读取业务数据，不暴露完整 PortEdge。
    type Weight = E;
    /// # 用途
    /// 返回底层边身份，不修改状态。
    fn id(&self) -> Self::EdgeId {
        self.edge.id()
    }
    /// # 用途
    /// 返回源节点身份，不修改状态。
    fn source(&self) -> Self::NodeId {
        self.edge.source()
    }
    /// # 用途
    /// 返回目标节点身份，不修改状态。
    fn target(&self) -> Self::NodeId {
        self.edge.target()
    }
    /// # 用途
    /// 返回业务数据借用，其有效期不超过 self 与底层 Guard。
    fn weight(&self) -> &E {
        self.edge.weight().data()
    }
}

impl<G, E> EdgeAccess for PortGraph<G>
where
    G: NodeAccess + EdgeAccess<Edge = PortEdge<E, <G::Node as NodePorts>::PortId>>,
    G::Node: NodePorts + Sized,
{
    /// 业务边数据，不包含包装层端口编号。
    type Edge = E;
    /// 保持底层 Guard 生命周期的业务边视图。
    type EdgeRef<'a>
        = PortEdgeView<G::EdgeRef<'a>, E, <G::Node as NodePorts>::PortId>
    where
        Self: 'a;
    /// # 用途
    /// id 为待查边，不存在返回 None；存在返回业务只读投影，不复制数据或改写端点。
    fn edge(&self, id: Self::EdgeId) -> Option<Self::EdgeRef<'_>> {
        self.edge_view_inner(id)
    }
}

impl<G, E> graph_core::EdgeEndpoints for PortGraph<G>
where
    G: NodeAccess + EdgeAccess<Edge = PortEdge<E, <G::Node as NodePorts>::PortId>>,
    G::Node: NodePorts + Sized,
{
    /// # 用途
    /// edge 为待查边，缺失为 None；节点端点从底层 EdgeRef 读取，与端口级查询一致。
    fn endpoints(&self, edge: G::EdgeId) -> Option<(G::NodeId, G::NodeId)> {
        self.endpoints_inner(edge)
    }
}

impl<G, E> graph_core::EdgePortEndpoints for PortGraph<G>
where
    G: NodeAccess + EdgeAccess<Edge = PortEdge<E, <G::Node as NodePorts>::PortId>>,
    G::Node: NodePorts + Sized,
{
    /// # 用途
    /// edge 为待查边；存在返回输出／输入地址，缺失返回 None，不修改状态。
    fn port_endpoints(
        &self,
        edge: G::EdgeId,
    ) -> Option<(
        graph_core::PortEndpoint<G::NodeId, Self::PortId>,
        graph_core::PortEndpoint<G::NodeId, Self::PortId>,
    )> {
        self.port_endpoints_inner(edge)
    }
}

impl<G, E> graph_core::InPortEdges for PortGraph<G>
where
    G: graph_core::CoexistingGraphRead
        + EdgeAccess<Edge = PortEdge<E, <G::Node as NodePorts>::PortId>>,
    G::Node: NodePorts + Sized,
{
    /// 拥有筛选后的边身份列表，不借用临时节点或边 Guard；每次查询允许分配。
    type InPortEdges<'a>
        = std::vec::IntoIter<G::EdgeId>
    where
        Self: 'a;
    /// # 用途
    /// node／port 为输入地址，缺失返回空；扫描节点入边，按目标编号筛选，每边一次。
    /// 时间 O(节点入度)，临时空间 O(匹配入边数)，不保证聚合顺序，不修改图。
    fn in_port_edges(&self, node: G::NodeId, port: Self::PortId) -> Self::InPortEdges<'_> {
        self.in_port_edges_inner(node, port)
    }
}

impl<G, E> graph_core::PortConnect for PortGraph<G>
where
    G: graph_core::CoexistingGraphRead
        + EdgeAccess<Edge = PortEdge<E, <<G as NodeAccess>::Node as NodePorts>::PortId>>
        + graph_core::AtomicGraphInsert
        + GraphInsert<
            Node = <G as NodeAccess>::Node,
            Edge = PortEdge<E, <<G as NodeAccess>::Node as NodePorts>::PortId>,
        >,
    <G as NodeAccess>::Node: NodePorts + Sized,
    <G as GraphInsert>::Error: std::error::Error + Send + Sync + 'static,
{
    /// 连接附带的拥有型业务数据。
    type ConnectionData = E;
    /// # 用途
    /// source／target 为输出／输入地址，data 为新边数据；遵循 PortConnect 的类型与容量约束。
    /// 成功调用底层插边一次，保持原身份并使 revision 加一；正常 Err 不改变全部状态。
    /// 修订号耗尽为 RevisionExhausted；底层错误作为 StorageFailure 的报告原因保留。
    /// 首个 SparseGraph 后端允许并存节点只读视图；自环复用同一视图。
    /// 泛型后端必须显式满足 CoexistingGraphRead；写入前释放全部读取视图。
    fn connect(
        &mut self,
        source: graph_core::PortEndpoint<G::NodeId, Self::PortId>,
        target: graph_core::PortEndpoint<G::NodeId, Self::PortId>,
        data: E,
    ) -> pi_result::TypedResult<G::EdgeId, graph_core::PortConnectError> {
        // 设计已确认：校验端点及类型 -> 扫描目标入边检查重复和单值容量 -> 检查修订号。
        // 释放读取视图后构造 PortEdge 并调用底层插边；成功仅发布一次修订号，失败不补偿删边。
        self.connect_inner(source, target, data)
    }
}

/// 底层共存保证经只读视图和身份迭代保持，不因包装层自动授予其他后端。
impl<G, E> graph_core::CoexistingGraphRead for PortGraph<G>
where
    G: graph_core::CoexistingGraphRead
        + EdgeAccess<Edge = PortEdge<E, <G::Node as NodePorts>::PortId>>,
    G::Node: NodePorts + Sized,
{
}

/// 持有底层节点只读引用或 Guard 的端口视图；不缓存借用其内部的端口对象。
/// 视图取得后才借用 NodePorts，因此无需自引用、克隆类型标识或延长 Guard 生命周期。
pub struct NodePortsView<R: NodeRef>
where
    R::Weight: NodePorts,
{
    /// 底层节点访问对象；析构时释放其持有的访问资源。
    node: R,
}

impl<R: NodeRef> NodePorts for NodePortsView<R>
where
    R::Weight: NodePorts,
{
    /// 沿用节点模型的稳定编号。
    type PortId = <R::Weight as NodePorts>::PortId;
    /// 沿用节点模型的连接值类型，不要求 Clone。
    type ValueType = <R::Weight as NodePorts>::ValueType;
    /// 输入元数据借用当前视图中的节点权重。
    type InputRef<'a>
        = <R::Weight as NodePorts>::InputRef<'a>
    where
        Self: 'a;
    /// 输出元数据借用当前视图中的节点权重。
    type OutputRef<'a>
        = <R::Weight as NodePorts>::OutputRef<'a>
    where
        Self: 'a;
    /// 输入编号迭代器的借用不能超过视图。
    type InputPorts<'a>
        = <R::Weight as NodePorts>::InputPorts<'a>
    where
        Self: 'a;
    /// 输出编号迭代器的借用不能超过视图。
    type OutputPorts<'a>
        = <R::Weight as NodePorts>::OutputPorts<'a>
    where
        Self: 'a;

    /// # 用途
    /// port 为输入编号；不存在返回 None，存在返回借用视图的元数据，不修改状态。
    fn input_port(&self, port: Self::PortId) -> Option<Self::InputRef<'_>> {
        self.node.weight().input_port(port)
    }

    /// # 用途
    /// port 为输出编号；不存在返回 None，存在返回借用视图的元数据，不修改状态。
    fn output_port(&self, port: Self::PortId) -> Option<Self::OutputRef<'_>> {
        self.node.weight().output_port(port)
    }

    /// # 用途
    /// 枚举输入编号，保持节点实现的顺序；不修改状态，不提前释放节点 Guard。
    fn input_ports(&self) -> Self::InputPorts<'_> {
        self.node.weight().input_ports()
    }

    /// # 用途
    /// 枚举输出编号，保持节点实现的顺序；不修改状态，不提前释放节点 Guard。
    fn output_ports(&self) -> Self::OutputPorts<'_> {
        self.node.weight().output_ports()
    }
}

/// 与底层实体边共同保存的端口连接记录，不复制节点级端点。
/// 源和目标节点仍由底层图维护，两端方向分别固定为输出和输入。
pub struct PortEdge<E, P> {
    /// 源节点输出端口的稳定编号，仅由受控连接入口指定。
    source_port: P,
    /// 目标节点输入端口的稳定编号，仅由受控连接入口指定。
    target_port: P,
    /// 业务边数据，不能通过业务可写访问改变端口编号。
    data: E,
}

impl<E, P> PortEdge<E, P> {
    /// # 用途
    /// source_port 为输出编号，target_port 为输入编号，data 为拥有的业务数据。
    /// 仅构造导入材料，不证明端口存在或类型兼容；导入时统一校验，不修改图。
    pub fn new(source_port: P, target_port: P, data: E) -> Self {
        Self::new_inner(source_port, target_port, data)
    }

    /// # 用途
    /// 返回源输出编号的借用，不修改连接，不延长 self 生命周期。
    pub fn source_port(&self) -> &P {
        &self.source_port
    }

    /// # 用途
    /// 返回目标输入编号的借用，不修改连接。
    pub fn target_port(&self) -> &P {
        &self.target_port
    }

    /// # 用途
    /// 读取业务边数据，不暴露可改写的端口记录。
    pub fn data(&self) -> &E {
        &self.data
    }
}

/// 一个节点身份存续期间的已用编号历史；包含当前与已删除端口。
/// 当前端口集合从节点 NodePorts 读取，避免维护两份当前声明。
struct PortHistory<P> {
    /// 曾经作为输入出现的编号；删除后保留，节点删除后随节点历史移除。
    inputs: HashSet<P>,
    /// 曾经作为输出出现的编号；与输入方向独立记录。
    outputs: HashSet<P>,
}

/// 包装层构造与节点替换失败的统一上下文，后端原因保留在 pi_result 报告链。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PortGraphError {
    /// 节点端口枚举重复或枚举与查询结果不一致。
    InvalidSchema,
    /// 导入边违反端点存在、类型、容量或禁止重复连接的规则；附带具体连接原因。
    InvalidConnection,
    /// 要替换的节点不存在。
    MissingNode,
    /// 被删除或改变连接值类型／输入形态的端口仍有关联边。
    PortInUse,
    /// 新增编号不属于当前端口，却出现在该节点同方向的已用历史中。
    PortIdReused,
    /// 后端或资源准备失败，原始原因保留在报告链。
    StorageFailure,
    /// 包装层修订号已达到 u64 上限，不能提交实际修改。
    RevisionExhausted,
}

impl std::fmt::Display for PortGraphError {
    /// 按错误类别返回稳定的诊断消息，不修改状态。
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::InvalidSchema => "节点端口声明不一致",
            Self::InvalidConnection => "导入图包含非法端口连接",
            Self::MissingNode => "节点不存在",
            Self::PortInUse => "修改端口定义前必须断开关联边",
            Self::PortIdReused => "端口编号已经使用并删除，不能复用",
            Self::StorageFailure => "端口图存储失败",
            Self::RevisionExhausted => "端口图修订号已耗尽",
        })
    }
}

impl std::error::Error for PortGraphError {}

/// 拥有底层图及端口编号历史；不提供可变底层图或整节点可写引用。
/// 首个支持形态为 SparseGraph<N, PortEdge<E, N::PortId>>，N 实现 NodePorts。
/// 历史保证从导入开始，导入之前删除过的编号无法从当前图恢复。
/// 业务模型不得经内部可变性改变端口身份、存在性、类型或形态；执行期间拓扑稳定。
pub struct PortGraph<G>
where
    G: NodeAccess,
    G::Node: NodePorts + Sized,
{
    /// 唯一拓扑与节点／边数据来源；不另存边端点或当前端口声明。
    storage: G,
    /// 以底层完整节点身份区分历史，节点删除后清理；新节点身份使用新历史。
    history: HashMap<G::NodeId, PortHistory<<G::Node as NodePorts>::PortId>>,
    /// 包装层的可观察修改计数；导入为 0，成功编辑加一，不复用底层拓扑版本。
    revision: u64,
}

impl<G> PortGraph<G>
where
    G: NodeAccess,
    G::Node: NodePorts + Sized,
{
    /// # 用途
    /// graph 为转移所有权的现有图，允许非空；须枚举节点与边以完成全图校验。
    /// 成功保留既有节点／边身份、业务数据及顺序，当前编号初始化为已用历史。
    /// 先验证声明，再验证端点、类型、容量与重复连接，最后发布完整包装对象。
    /// 失败返回类型化报告，不修改原图内容，但不承诺返还已消费的 graph。
    /// 历史以本次导入为起点，不验证此前编号是否复用；不进行自动修复或删边。
    pub fn try_from_graph<E>(graph: G) -> pi_result::TypedResult<Self, PortGraphError>
    where
        G: graph_core::CoexistingGraphRead
            + NodeIds
            + EdgeIds
            + EdgeAccess<Edge = PortEdge<E, <G::Node as NodePorts>::PortId>>,
    {
        // 设计已确认：扫描节点声明并准备编号历史 -> 全图校验连接 -> 一次构造包装层。
        // 任一步失败丢弃临时材料，不对底层图实施编辑；分配 panic 不承诺转换为 Err。
        Self::try_from_graph_inner(graph)
    }

    /// # 用途
    /// 消费 self 并取出原底层图，丢弃包装层编号历史；不改变图内容或身份。
    /// 再次导入将建立新的历史起点，不是保留历史的持久化往返格式。
    pub fn into_inner(self) -> G {
        self.storage
    }

    /// # 用途
    /// 返回本包装层修订号；导入从 0 开始，成功替换即使内容相同也递增。
    /// 成功插节点、连接、断边、删节点也各递增一次；失败及删除不存在元素不变。
    /// 仅可在本包装层存续期间比较，不是持久化身份，也不是底层 GraphVersion。
    pub fn revision(&self) -> u64 {
        self.revision
    }

    /// # 用途
    /// id 为现有节点，candidate 为拥有的新完整节点；不要求业务节点 Clone。
    /// 允许改名和业务值、添加未使用编号；删除／改类型／改输入形态的端口须无关联边。
    /// 未改变定义的端口保留连接；当前不存在但历史已用的编号返回 PortIdReused。
    /// 全部校验和历史资源准备完成后提交新节点及历史，正常 Err 时图与历史保持原状。
    /// 不承诺返还 candidate；允许重复替换同一合法定义，不承诺观察副作用幂等。
    /// 使用底层 NodeMut 取得独占权重并整体替换，不将可写引用暴露给调用方。
    /// 提交前检查修订号耗尽；成功修订号加一，底层拓扑版本不要求改变。
    /// 用户定义 Hash/Eq/Drop、分配与底层访问的 panic 不转换为 Err；不承诺通用回滚。
    pub fn replace_node<E>(
        &mut self,
        id: G::NodeId,
        candidate: G::Node,
    ) -> pi_result::TypedResult<(), PortGraphError>
    where
        G: graph_core::CoexistingGraphRead
            + NodeMut
            + InEdges
            + OutEdges
            + EdgeAccess<Edge = PortEdge<E, <G::Node as NodePorts>::PortId>>,
    {
        // 设计已确认：取新旧声明 -> 校验新增编号历史 -> 检查变化端口关联边 -> 准备历史。
        // 失败不提交；完成全部可失败准备后替换节点并提交历史，不通过删节点重建实现。
        self.replace_node_inner(id, candidate)
    }

    /// # 用途
    /// node 为拥有的新节点；验证 NodePorts 声明并准备历史容量后，调用底层插入。
    /// 成功返回底层原始 NodeId，登记当前端口历史并使修订号加一，不添加边。
    /// InvalidSchema、RevisionExhausted 或 StorageFailure 时图、历史与修订号保持原状。
    /// 不承诺返还 node；正常错误原子性不扩展为分配、Hash/Eq/Drop 的 panic 回滚。
    pub fn insert_node(
        &mut self,
        node: <G as NodeAccess>::Node,
    ) -> pi_result::TypedResult<G::NodeId, PortGraphError>
    where
        G: graph_core::AtomicGraphInsert + GraphInsert<Node = <G as NodeAccess>::Node>,
        <G as GraphInsert>::Error: std::error::Error + Send + Sync + 'static,
    {
        // 设计已确认：验证声明 -> 准备独立历史及 map 容量、修订号 -> 底层插入 -> 登记历史并发布。
        // 底层成功后不再执行可返回 Err 的步骤，不通过失败后删节点补偿伪装原子性。
        self.insert_node_inner(node)
    }

    /// # 用途
    /// edge 为底层边身份；存在则删除同一实体边并返回 true，修订号加一。
    /// 不存在返回 false，即使修订号耗尽也不报错；不更改端口声明或编号历史。
    /// RevisionExhausted 或底层失败映射 StorageFailure，正常 Err 保持原状态。
    pub fn disconnect(&mut self, edge: G::EdgeId) -> pi_result::TypedResult<bool, PortGraphError>
    where
        G: graph_core::AtomicGraphRemove + EdgeAccess,
        <G as GraphRemove>::Error: std::error::Error + Send + Sync + 'static,
    {
        // 设计已确认：检查存在性 -> 检查修订号 -> 底层原子删边 -> 发布一次修订号。
        self.disconnect_inner(edge)
    }

    /// # 用途
    /// node 为待删除节点；存在则调用底层删除节点及全部关联边，再清理对应历史。
    /// 返回 true 并使修订号只加一；不存在返回 false，不改变历史或修订号。
    /// RevisionExhausted 或底层失败映射 StorageFailure，正常 Err 保持全部状态。
    /// 不逐条调用 disconnect，避免部分删除和多次发布；重复删除为 false。
    pub fn remove_node(&mut self, node: G::NodeId) -> pi_result::TypedResult<bool, PortGraphError>
    where
        G: graph_core::AtomicGraphRemove,
        <G as GraphRemove>::Error: std::error::Error + Send + Sync + 'static,
    {
        // 设计已确认：检查存在性 -> 检查修订号 -> 底层原子删节点与关联边 -> 清理历史并发布。
        self.remove_node_inner(node)
    }
}

impl<G> GraphBase for PortGraph<G>
where
    G: NodeAccess,
    G::Node: NodePorts + Sized,
{
    /// 完整保留底层节点身份，不创建第二套包装身份。
    type NodeId = G::NodeId;
    /// 完整保留底层边身份，断开即删除该实体。
    type EdgeId = G::EdgeId;
}

impl<G> NodeAccess for PortGraph<G>
where
    G: NodeAccess,
    G::Node: NodePorts + Sized,
{
    /// 节点模型与底层一致，只读对象不得通过内部可变性改写端口定义。
    type Node = G::Node;
    /// 保留底层只读引用或 Guard，不将节点可写能力转发给调用方。
    type NodeRef<'a>
        = G::NodeRef<'a>
    where
        Self: 'a;

    /// # 用途
    /// id 为节点身份；不存在返回 None，存在返回底层只读对象，不改变状态。
    /// 资源和重入限制沿用 G，借用不超过 self 及底层 Guard 的有效期。
    fn node(&self, id: Self::NodeId) -> Option<Self::NodeRef<'_>> {
        self.storage.node(id)
    }
}

impl<G> graph_core::PortBase for PortGraph<G>
where
    G: NodeAccess,
    G::Node: NodePorts + Sized,
{
    /// 使用节点模型声明的端口身份，历史按节点与方向隔离。
    type PortId = <G::Node as NodePorts>::PortId;
    /// 连接兼容性使用节点模型的类型标识，不要求 Clone。
    type ValueType = <G::Node as NodePorts>::ValueType;
}

impl<G> PortAccess for PortGraph<G>
where
    G: NodeAccess,
    G::Node: NodePorts + Sized,
{
    /// 持有底层节点访问对象，端口对象只在该视图上借用。
    type PortsRef<'a>
        = NodePortsView<G::NodeRef<'a>>
    where
        Self: 'a;

    /// # 用途
    /// node 为底层节点身份；不存在返回 None，存在则将只读对象包装成端口视图。
    /// 不复制节点或元数据，锁定及多视图存活约束沿用底层 G。
    fn node_ports(&self, node: Self::NodeId) -> Option<Self::PortsRef<'_>> {
        self.node_ports_inner(node)
    }
}
