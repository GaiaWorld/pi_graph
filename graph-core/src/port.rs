//! 可选端口协议；节点级算法继续使用既有图能力。
//! 端口连接值类型与输入接收形态分离，不在此执行数据聚合。
//! 图级协议与节点级声明分离；派生宏只生成 NodePorts，不取得图编辑权限。
use crate::{EdgeEndpoints, GraphBase};
use std::hash::Hash;

/// 输入端口接收各条入边值的形态，不改变每条边的连接值类型。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum InputMode {
    /// 最多一条入边，接收该边的原始值；无入边时无值，默认值或执行失败由执行层决定。
    Single,
    /// 允许多条入边，每条边贡献一个元素；一条入边得到长度为 1 的数组，无入边得到空数组。
    Array,
}

/// 连接失败的统一类型化上下文，通过报告的 current_context 匹配。
/// 后端原始原因保留在报告链中；运行时诊断可作为附件，不对身份增加 Debug 约束。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PortConnectError {
    /// 源节点不存在，或指定输出端口不存在。
    InvalidOutputEndpoint,
    /// 目标节点不存在，或指定输入端口不存在。
    InvalidInputEndpoint,
    /// 两端连接值类型以 Eq 比较不相等。
    TypeMismatch,
    /// 单值输入已有一条入边，不能再建立第二条。
    InputOccupied,
    /// 完整输出端点与输入端点之间已经存在连接。
    DuplicateConnection,
    /// 后端声明的额外拓扑限制拒绝连接，例如禁止自环。
    TopologyRejected,
    /// 存储或资源准备失败，原始原因应保留在报告链中。
    StorageFailure,
    /// 连接所需的包装层修订号已耗尽，不能提交新连接。
    RevisionExhausted,
}

impl std::fmt::Display for PortConnectError {
    /// 按错误类别返回稳定的诊断消息，不修改状态。
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::InvalidOutputEndpoint => "输出端点不存在",
            Self::InvalidInputEndpoint => "输入端点不存在",
            Self::TypeMismatch => "端口连接值类型不兼容",
            Self::InputOccupied => "单值输入端口已被占用",
            Self::DuplicateConnection => "端点对已存在连接",
            Self::TopologyRejected => "后端拓扑策略拒绝连接",
            Self::StorageFailure => "连接存储失败",
            Self::RevisionExhausted => "端口图修订号已耗尽",
        })
    }
}

impl std::error::Error for PortConnectError {}

/// 一个节点内的端口地址；方向由使用该地址的输入／输出 API 确定。
/// 完整身份包含节点、方向和端口编号，不将编号解释为排列位置。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct PortEndpoint<N, P> {
    /// 端口所属节点的身份，不拥有节点数据。
    pub node: N,
    /// 节点内、方向内唯一的稳定编号。
    pub port: P,
}

/// 在现有节点、边身份之上增加端口身份和连接值类型。
/// 不要求端口编号连续，不要求值类型使用 Rust TypeId。
/// 同一有效节点身份、同一方向内，已删除端口的完整身份不得分配给新端口；
/// 允许复用代际身份的底层索引，但完整 PortId 必须不同，不规定具体分配算法。
/// 任意端口有连接时，必须先断开全部关联边，才能删除、改变连接值类型或输入形态。
/// 无连接时允许原端口修改定义；改名不改变身份，也不要求断开连接。
/// 未连接端口在结构上合法，节点能否执行由执行层判断。
pub trait PortBase: GraphBase {
    /// 同节点、同方向内唯一的稳定身份；改名和重排不得改变，删除后完整身份不复用。
    type PortId: Copy + Eq + Hash;
    /// 单条边的值类型标识；相等即兼容，不包含输入的聚合形态。
    type ValueType: Eq;
}

/// 已取得的端口元数据，可由普通引用、Guard 或拥有型对象实现。
/// 借用不得超过本对象及其访问资源有效期，不要求克隆名字或类型标识。
pub trait PortRef {
    /// 与图的连接值类型一致。
    type ValueType: Eq;

    /// # 用途
    /// 返回单条边的值类型标识；不修改状态，借用受 self 有效期约束。
    fn value_type(&self) -> &Self::ValueType;

    /// # 用途
    /// 返回可选的可读名字；不参与身份与兼容判定，不要求名字唯一。
    /// 返回借用受 self 及 Guard 有效期约束，不修改状态。
    fn name(&self) -> Option<&str>;
}

/// 在通用端口元数据上增加输入的接收形态。
pub trait InputPortRef: PortRef {
    /// # 用途
    /// 返回单值或数组形态；不修改状态，不根据当前入边数动态切换。
    fn mode(&self) -> InputMode;
}

/// 节点模型自身的端口声明；不依赖图身份，不读取或创建图边。
/// 图后端可通过本协议桥接 PortAccess 和 PortIds，但不自动获得这些图级能力。
/// enum 按当前变体暴露声明；改变已连接端口定义前仍须遵守 PortBase 的断边约束。
/// 端口身份、类型、形态和存在性不得通过共享借用发生变化；名字不参与连接判断。
pub trait NodePorts {
    /// 节点内、方向内唯一的稳定编号，不因声明重排改变。
    type PortId: Copy + Eq + Hash;
    /// 每条边的值类型标识，不包含输入接收形态。
    type ValueType: Eq;
    /// 输入元数据访问对象，借用不超过对象及节点有效期。
    type InputRef<'a>: InputPortRef<ValueType = Self::ValueType>
    where
        Self: 'a;
    /// 输出元数据访问对象，不携带输入聚合形态。
    type OutputRef<'a>: PortRef<ValueType = Self::ValueType>
    where
        Self: 'a;
    /// 当前声明的全部输入编号，每个恰好一次，包括未连接端口。
    type InputPorts<'a>: Iterator<Item = Self::PortId>
    where
        Self: 'a;
    /// 当前声明的全部输出编号，每个恰好一次，包括未连接端口。
    type OutputPorts<'a>: Iterator<Item = Self::PortId>
    where
        Self: 'a;

    /// # 用途
    /// port 为输入编号，存在返回元数据对象，不存在返回 None；不改变状态。
    fn input_port(&self, port: Self::PortId) -> Option<Self::InputRef<'_>>;

    /// # 用途
    /// port 为输出编号，存在返回元数据对象，不存在返回 None；不改变状态。
    fn output_port(&self, port: Self::PortId) -> Option<Self::OutputRef<'_>>;

    /// # 用途
    /// 枚举当前节点的输入编号；不改变状态，基础协议不保证顺序。
    fn input_ports(&self) -> Self::InputPorts<'_>;

    /// # 用途
    /// 枚举当前节点的输出编号；不改变状态，基础协议不保证顺序。
    fn output_ports(&self) -> Self::OutputPorts<'_>;
}

/// 取得节点端口视图，再通过 NodePorts 查询声明，不要求节点已有连接。
/// 与端口枚举同时实现时，存在性和元数据必须一致。
/// 已删除的端口身份查询为 None，不得因新端口复用底层索引而重新命中。
pub trait PortAccess: PortBase {
    /// 持有节点借用或 Guard 的端口视图，不要求 Copy、Clone 或 Deref。
    /// 元数据和迭代器借用该视图，不能超过其有效期，不要求自引用结构。
    type PortsRef<'a>: NodePorts<PortId = Self::PortId, ValueType = Self::ValueType>
    where
        Self: 'a;

    /// # 用途
    /// node 为待查节点；不存在返回 None，存在则返回端口视图，包括零端口节点。
    /// 不修改图；元数据在视图上借用，锁定、重入和并行访问限制由后端说明。
    /// 调用方不得假定两个节点视图可同时存活，自环校验应复用同一个节点视图。
    fn node_ports(&self, node: Self::NodeId) -> Option<Self::PortsRef<'_>>;
}

/// 枚举节点声明的端口，包括尚未连接的端口，不要求访问元数据。
/// 枚举期间端口声明须稳定，顺序由后端决定，不承诺按编号排序。
pub trait PortIds: PortBase {
    /// 输入编号迭代器，每个输入端口恰好一次。
    type InputPorts<'a>: Iterator<Item = Self::PortId>
    where
        Self: 'a;
    /// 输出编号迭代器，每个输出端口恰好一次。
    type OutputPorts<'a>: Iterator<Item = Self::PortId>
    where
        Self: 'a;

    /// # 用途
    /// node 为待查节点；不存在返回空迭代器，存在则枚举全部输入编号。
    /// 不修改图，不以是否有入边筛选端口。
    fn input_ports(&self, node: Self::NodeId) -> Self::InputPorts<'_>;

    /// # 用途
    /// node 为待查节点；不存在返回空迭代器，存在则枚举全部输出编号。
    /// 不修改图，不以是否有出边筛选端口。
    fn output_ports(&self, node: Self::NodeId) -> Self::OutputPorts<'_>;
}

/// 返回同一条边的端口级端点；存在性必须与 EdgeEndpoints 一致。
/// 源节点、目标节点必须分别与节点级 endpoints 的两个结果相同。
/// 所有可见边都必须有可见且存在的输出端口和输入端口。
pub trait EdgePortEndpoints: PortBase + EdgeEndpoints {
    /// # 用途
    /// edge 为待查边；不存在返回 None，存在返回（输出端点，输入端点）。
    /// 两端的 node 与节点级查询一致，port 在相应方向有效；不修改图。
    fn port_endpoints(
        &self,
        edge: Self::EdgeId,
    ) -> Option<(
        PortEndpoint<Self::NodeId, Self::PortId>,
        PortEndpoint<Self::NodeId, Self::PortId>,
    )>;
}

/// 枚举一个输入端口的关联边，用于单值接收或数组聚合。
/// 不保证顺序、插入顺序或跨次读取保序，执行方不可据此推断稳定数组次序。
/// 与节点级 InEdges 同时实现时，结果等于该节点入边按目标端口筛选的集合。
pub trait InPortEdges: EdgePortEndpoints {
    /// 每条关联边恰好一次；枚举期间拓扑与端口声明须稳定。
    type InPortEdges<'a>: Iterator<Item = Self::EdgeId>
    where
        Self: 'a;

    /// # 用途
    /// node 为目标节点，port 为输入编号；任一不存在返回空迭代器。
    /// 返回当前可见的全部关联边，不修改图；顺序由后端决定。
    fn in_port_edges(&self, node: Self::NodeId, port: Self::PortId) -> Self::InPortEdges<'_>;
}

/// 原子建立受类型、单值输入容量及重复端点对约束的端口连接。
/// 不要求 GraphInsert，不新增节点，不执行上游节点或聚合实际值。
/// 若另提供其他编辑入口，所有入口均须保持相同的端口不变量。
pub trait PortConnect: PortAccess + EdgePortEndpoints {
    /// 新边的业务数据；不要求与 EdgeAccess 或 GraphInsert 的关联类型同名。
    type ConnectionData;
    /// # 用途
    /// source 为输出地址，target 为输入地址，data 为转移给后端的新边数据。
    /// self 中的所有既有连接须已满足本协议约束，类型标识以 Eq 判断兼容。
    /// 成功返回新 EdgeId，节点级与端口级端点一致，原有身份及数据保持有效。
    /// 单值输入最多一条入边；数组输入允许多条，但禁止重复的完整端点对。
    /// 正常返回 Err 时，节点、边、端口声明、既有属性、顺序及版本均保持原状；
    /// 不承诺返还已消费的 data。重复成功请求会失败，不具备返回原边的幂等语义。
    /// 自环策略由后端声明；不承诺无环。新边与聚合顺序由后端决定。
    /// 错误报告的当前上下文为对应 PortConnectError，后端原因保留在报告链中。
    /// 多个拒绝条件同时满足时不规定优先级，例如重复连接同时使单值输入超限。
    /// TopologyRejected 仅表达后端额外拓扑限制，不能替代其他明确分类。
    fn connect(
        &mut self,
        source: PortEndpoint<Self::NodeId, Self::PortId>,
        target: PortEndpoint<Self::NodeId, Self::PortId>,
        data: Self::ConnectionData,
    ) -> pi_result::TypedResult<Self::EdgeId, PortConnectError>;
}
