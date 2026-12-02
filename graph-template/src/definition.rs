use std::collections::HashMap;

use graph_storage::{GraphError, SparseEdgeId, SparseGraph, SparseNodeId};

#[path = "definition_inner.rs"]
mod definition_inner;

/// 同时标识模板和该模板的一个精确版本；版本号由目录维护方解释。
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct TemplateVersion {
    /// 跨版本稳定的模板标识。
    pub template_id: String,
    /// 在同一模板内唯一的版本标识，不表达排序或版本范围。
    pub version: String,
}

/// 源模板节点标识，只在所属模板版本内解释。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct TemplateNodeId(
    /// # 用途
    /// 保存所属模板版本内的节点编号。
    pub u64,
);

/// 源模板连线标识，只在所属模板版本内解释，用于定位错误。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct TemplateEdgeId(
    /// # 用途
    /// 保存所属模板版本内的连线编号。
    pub u64,
);

/// 引用位标识，只在直接包含它的模板版本内解释。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ReferenceId(
    /// # 用途
    /// 保存直接包含该引用位的模板版本内的编号。
    pub u64,
);

/// 公开端口标识，只在所属模板版本与对应方向内解释。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct PublicPortId(
    /// # 用途
    /// 保存模板版本内、对应方向下的公开端口编号。
    pub u64,
);

/// 模板图节点；两种节点共同参与本层图的接线。
pub enum TemplateNode<N> {
    /// 生成时复制成一个实例节点。
    Node {
        /// 在所属版本内唯一，供追溯使用；重建底层图时保留。
        id: TemplateNodeId,
        /// 生成实例节点时复制的业务初始数据。
        data: N,
    },
    /// 生成时展开被引用的模板图；自身不成为实例节点。
    Reference {
        /// 在所属版本内唯一，供引用路径使用；重建底层图时保留。
        id: ReferenceId,
        /// 在父图中的可选显示名，例如「初审」；省略时可显示子模板名。
        name: Option<String>,
        /// 被引用模板的精确版本；不按显示名查找。
        target_version: TemplateVersion,
    },
}

/// 本层某图节点上所选的端口；方向由边的源端与目标端或公开端口表确定。
pub enum TemplatePort<P> {
    /// 普通节点的业务端口，编号作为不透明数据保留。
    Node {
        /// 本层普通节点的端口编号。
        port: P,
    },
    /// 引用位节点所引用版本的公开端口。
    Reference {
        /// 被引用版本在对应方向上的公开端口标识。
        port: PublicPortId,
    },
}

/// 整张模板的公开端口在本层图中的落点。
pub struct TemplateEndpoint<P> {
    /// 所属模板图中的节点身份，不能用作跨图或持久化标识。
    pub node: SparseNodeId,
    /// 该节点上的端口选择，须与节点种类一致。
    pub port: TemplatePort<P>,
}

/// 模板图的边数据；边两端的节点身份由 SparseGraph 持有。
pub struct TemplateEdge<E, P> {
    /// 在所属版本内唯一的连线标识，供定位诊断；重建底层图时保留。
    pub id: TemplateEdgeId,
    /// 源节点的输出端口选择。
    pub source_port: TemplatePort<P>,
    /// 目标节点的输入端口选择。
    pub target_port: TemplatePort<P>,
    /// 生成实例边时复制的业务初始数据。
    pub data: E,
}

/// 一份模板的局部定义。图是拓扑的唯一来源；顺序列表不持有拓扑或业务数据。
/// 编辑方法维护本层图、声明顺序和公开端口映射；跨版本引用在展开前校验。
/// 用作草稿时可编辑；已发布版本不再改写由目录维护方负责。
/// 编辑参数中的图内 ID 必须来自当前草稿；裸 ID 不能区分来自不同图的同值身份。
pub struct TemplateDefinition<N, E, P> {
    /// 该版本的显示名，例如「审核」；不参与版本及引用身份判定。
    pub name: String,
    /// 本层有向图，包含普通节点、引用位及两者之间的接线。
    graph: SparseGraph<TemplateNode<N>, TemplateEdge<E, P>>,
    /// 本层节点的声明顺序；每个现存图节点恰好出现一次，包括引用位节点。
    node_order: Vec<SparseNodeId>,
    /// 本层连线的声明顺序；每条现存图边恰好出现一次。
    edge_order: Vec<SparseEdgeId>,
    /// 各项依次保存公开输入标识及对应的本层输入端地址。
    public_inputs: Vec<(PublicPortId, TemplateEndpoint<P>)>,
    /// 各项依次保存公开输出标识及对应的本层输出端地址。
    public_outputs: Vec<(PublicPortId, TemplateEndpoint<P>)>,
}

/// 公开端口所在的方向表；同一编号可分别用于输入与输出。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PublicPortDirection {
    /// 输入映射。
    Input,
    /// 输出映射。
    Output,
}

/// 本层草稿编辑的失败原因；跨版本问题由展开接口诊断。
#[derive(Debug)]
pub enum TemplateEditError {
    /// 同类节点已使用该模板节点标识。
    DuplicateNode {
        /// 已使用的普通节点标识。
        id: TemplateNodeId,
    },
    /// 已存在同标识的引用位。
    DuplicateReference {
        /// 已使用的引用位标识。
        id: ReferenceId,
    },
    /// 已存在同标识的边。
    DuplicateEdge {
        /// 已使用的模板连线标识。
        id: TemplateEdgeId,
    },
    /// 本层图中不存在所选的节点。
    MissingNode {
        /// 未找到的图内身份。
        node: SparseNodeId,
    },
    /// 所选节点是普通节点，不能切换子模板版本。
    NotReference {
        /// 所选节点的本层图内身份。
        node: SparseNodeId,
    },
    /// 本层图中不存在要修改的边。
    MissingEdge {
        /// 未找到的图内边身份。
        edge: SparseEdgeId,
    },
    /// 所选端口与节点种类不相符。
    PortKindMismatch {
        /// 端口选择所指的图内节点。
        node: SparseNodeId,
    },
    /// 节点仍是某个公开端口的落点，须先改接或移除该端口。
    NodeExposed {
        /// 阻塞删除的第一个公开端口的方向。
        direction: PublicPortDirection,
        /// 在该方向表中的公开端口标识。
        port: PublicPortId,
    },
    /// 稀疏图拒绝本次写入。
    Storage {
        /// 底层图报告的失败原因。
        cause: GraphError,
    },
}

impl<N, E, P> TemplateDefinition<N, E, P> {
    /// 用 name 作为显示名创建空草稿；不创建目录条目或版本。
    pub fn new(name: String) -> Self {
        Self::new_inner(name)
    }

    /// 借用本层图，供已有图查询和遍历接口使用；不展开引用位，不修改定义。
    /// 图的枚举顺序不等于声明顺序；需要声明顺序时使用 node_order 和 edge_order。
    pub fn graph(&self) -> &SparseGraph<TemplateNode<N>, TemplateEdge<E, P>> {
        &self.graph
    }

    /// 借用本层节点声明顺序，包含引用位；不修改定义。
    pub fn node_order(&self) -> &[SparseNodeId] {
        &self.node_order
    }

    /// 借用本层边声明顺序；不修改定义。
    pub fn edge_order(&self) -> &[SparseEdgeId] {
        &self.edge_order
    }

    /// 借用 direction 所选方向的公开端口声明顺序；不修改定义。
    pub fn public_ports(
        &self,
        direction: PublicPortDirection,
    ) -> &[(PublicPortId, TemplateEndpoint<P>)] {
        match direction {
            PublicPortDirection::Input => &self.public_inputs,
            PublicPortDirection::Output => &self.public_outputs,
        }
    }

    /// 将 node 移入本层图并追加到节点声明顺序，返回本层图内身份。
    /// 同类模板标识已存在或底层拒绝写入时，不改变草稿；不查询目录。
    pub fn add_node(&mut self, node: TemplateNode<N>) -> Result<SparseNodeId, TemplateEditError> {
        self.add_node_inner(node)
    }

    /// 将本层引用位 node 指向精确的 target_version，成功返回 ()；重复设置同一版本效果相同。
    /// 保留引用位身份和名称、所有连线、公开端口映射及声明顺序，不改图拓扑。
    /// 节点缺失返回 MissingNode，普通节点返回 NotReference；错误不改变草稿。
    /// 不查询目录，允许目标缺失或接线暂不兼容；发布前用 crate::validate 定位问题。
    /// 只编辑当前草稿；不会改写目录或更新已生成实例。
    pub fn set_reference_version(
        &mut self,
        node: SparseNodeId,
        target_version: TemplateVersion,
    ) -> Result<(), TemplateEditError> {
        self.set_reference_version_inner(node, target_version)
    }

    /// 删除本层 node 及关联边，保留幸存节点和边的相对声明顺序。节点不存在时返回 false。
    /// 若仍有公开端口指向该节点，先按输入、再按输出的声明顺序报告首个阻塞项，不改草稿。
    /// 底层返回错误时草稿不变。权重析构若在图提交后 panic，顺序仍按存活元素修复。
    pub fn remove_node(&mut self, node: SparseNodeId) -> Result<bool, TemplateEditError> {
        // 设计已确认：查节点是否存在；先检查公开端口，有引用则返回阻塞项。
        // 用清理守卫包住底层删除：正常返回或因 panic 解栈时，按存活节点、边原地保留顺序项。
        // 底层错误不改变拓扑，清理因此不改变顺序；守卫不访问或析构业务权重。
        self.remove_node_inner(node)
    }

    /// 连接本层 source 到 target，并移入 edge 记录。成功时追加声明顺序并返回图内边 ID。
    /// 要求边标识唯一、节点存在、两端端口选择与节点种类相符；失败不改变草稿。
    /// 不查询子模板，也不校验实际业务端口。
    pub fn add_edge(
        &mut self,
        source: SparseNodeId,
        target: SparseNodeId,
        edge: TemplateEdge<E, P>,
    ) -> Result<SparseEdgeId, TemplateEditError> {
        self.add_edge_inner(source, target, edge)
    }

    /// 修改本层 edge 的 source_port 和 target_port，保留两个节点、边身份、数据和顺序。
    /// 两个选择都须与各端节点种类相符；先检查源端，再检查目标端，通过后一起替换。
    /// 成功返回 ()；边不存在或选择不匹配时草稿不变。不查询子模板或业务端口声明。
    /// 旧端口值在两端提交后析构；若析构 panic，panic 传播，两个新端口均已生效。
    pub fn set_edge_ports(
        &mut self,
        edge: SparseEdgeId,
        source_port: TemplatePort<P>,
        target_port: TemplatePort<P>,
    ) -> Result<(), TemplateEditError> {
        // 设计已确认：先检查边和两端选择，全部通过后取得边权重的独占访问。
        // 分别移出两端旧值并写入新值，暂存旧值；两端均提交后才析构旧值。
        self.set_edge_ports_inner(edge, source_port, target_port)
    }

    /// 删除本层 edge 及其顺序项，保留幸存边相对顺序；不存在返回 false。
    /// 底层返回错误时草稿不变；析构 panic 时按 remove_node 的存活清理规则维护边顺序。
    pub fn remove_edge(&mut self, edge: SparseEdgeId) -> Result<bool, TemplateEditError> {
        self.remove_edge_inner(edge)
    }

    /// 在 direction 方向设定 port 的 endpoint；新端口追加，已有端口原地改接。
    /// 若节点不存在或端口选择种类不符，返回错误且原映射不变；不查询子模板。
    pub fn set_public_port(
        &mut self,
        direction: PublicPortDirection,
        port: PublicPortId,
        endpoint: TemplateEndpoint<P>,
    ) -> Result<(), TemplateEditError> {
        self.set_public_port_inner(direction, port, endpoint)
    }

    /// 移除 direction 方向的 port，保留其他端口相对顺序；不存在返回 false，无图拓扑修改。
    pub fn remove_public_port(
        &mut self,
        direction: PublicPortDirection,
        port: PublicPortId,
    ) -> bool {
        self.remove_public_port_inner(direction, port)
    }
}

/// 调用方提供的内存版本目录。版本只做精确匹配；已发布的键不应指向其他定义。
pub type TemplateCatalog<N, E, P> = HashMap<TemplateVersion, TemplateDefinition<N, E, P>>;
