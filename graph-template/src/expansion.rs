use crate::{
    GraphInstance, PublicPortId, ReferenceId, TemplateCatalog, TemplateEdgeId, TemplateVersion,
};

#[path = "expansion_inner.rs"]
mod expansion_inner;

/// 从根模板出发定位一处模板声明或版本访问。
#[derive(Debug)]
pub struct TemplateLocation {
    /// 该位置对应的精确版本；版本缺失时保留被请求的版本。
    pub version: TemplateVersion,
    /// 从本次根模板出发依次经过的引用位；根模板使用空路径。
    pub reference_path: Vec<ReferenceId>,
}

/// 展开失败的结构化原因。
#[derive(Debug)]
pub enum TemplateErrorKind {
    /// 目录没有请求的精确版本；位置包含到达该版本的路径。
    MissingVersion,
    /// 当前引用链重入已在链中的版本；位置包含闭环的最后一跳。
    ReferenceCycle,
    /// 子模板没有该方向上的公开端口。
    MissingPublicPort {
        /// 出错的连线或公开端口声明。
        declaration: EndpointDeclaration,
        /// 本层中使用该子模板的引用位。
        reference: ReferenceId,
        /// 引用位当前指向、且缺少该公开端口的精确版本。
        target_version: TemplateVersion,
        /// 在被引用版本中查找的公开端口标识。
        port: PublicPortId,
    },
    /// 已解析的节点或边无法写入实例图。
    Storage {
        /// 稀疏图报告的原因。
        cause: graph_storage::GraphError,
    },
}

/// 指明哪处声明要求解析该端点；标识相对于诊断位置的版本。
#[derive(Debug)]
pub enum EndpointDeclaration {
    /// 本层连线的输出侧。
    EdgeSource {
        /// 该连线的本地标识。
        edge: TemplateEdgeId,
    },
    /// 本层连线的输入侧。
    EdgeTarget {
        /// 该连线的本地标识。
        edge: TemplateEdgeId,
    },
    /// 本层公开输入的映射。
    PublicInput {
        /// 声明的公开输入标识。
        port: PublicPortId,
    },
    /// 本层公开输出的映射。
    PublicOutput {
        /// 声明的公开输出标识。
        port: PublicPortId,
    },
}

/// 结构失败或实例写入失败，供上层定位和展示。
#[derive(Debug)]
pub struct TemplateError {
    /// 从本次根模板出发的问题位置。
    pub location: TemplateLocation,
    /// 失败类别及其结构化详情。
    pub kind: TemplateErrorKind,
}

/// 检查 root 可达的模板定义与所有公开端口，包括未接线的公开端口。
/// catalog 按精确版本查找，在调用期间只读；不检查不可达模板，不构造实例，不复制业务数据。
/// 成功表示引用无环、精确版本均存在且跨模板端点可解析；本层不变量由编辑入口维护。
/// 同一份定义的首条结构错误按 [instantiate] 所述流程稳定选择。
/// 不校验节点是否声明该端口编号、端口类型、连接容量或重复端点对。
/// 结构规则与 [instantiate] 相同；未实现的设计桩会 panic。
pub fn validate<N, E, P>(
    root: &TemplateVersion,
    catalog: &TemplateCatalog<N, E, P>,
) -> Result<(), TemplateError> {
    expansion_inner::validate_inner(root, catalog)
}

/// 用 root 的精确版本和只读 catalog 生成一张新图，保留每个生成节点的模板来源。
/// 每次引用分别复制节点、边和业务端口编号，复制语义由各类型的 Clone 决定。
/// 节点和边分别按引用位的声明顺序做深度优先展开：先写子图，再写本层，层内按声明顺序写入。
/// 新图的入边、出边保持对应的边写入顺序；实例 ID 只在当前图内解释。
/// 正常返回 Err 时没有半张图交付，不修改目录。
/// 结构校验见 [validate]；另可能返回底层图写入错误，不转换 Clone 或分配的 panic。
/// 未实现的设计桩会 panic。
pub fn instantiate<N: Clone, E: Clone, P: Clone>(
    root: &TemplateVersion,
    catalog: &TemplateCatalog<N, E, P>,
) -> Result<GraphInstance<N, E, P>, TemplateError> {
    // 设计已确认：从 root 精确取定义；进入版本时若它已在当前引用链中则报循环，其他独立引用位仍可使用它。
    // 按节点顺序访问引用位并校验子图，再按声明顺序解析本层公开输入、公开输出和边；先源后目标。
    // 边两端节点以图拓扑为准，公开端口落点取自映射；不重复检查编辑时建立的本层不变量。
    // 普通节点保留业务端口编号；引用位沿子模板同方向公开端口继续解析。
    // 结构校验失败即返回声明位置；validate 到此为止，不复制业务数据。
    // 按子图在前、层内按声明的顺序为每个「引用位路径、本层普通图节点」分配实例节点。
    // 复制节点数据；来源登记模板版本与业务标识，不记录图内的模板 SparseNodeId。
    // 将解析后的两端换为实例节点 ID，按子图在前、层内按声明的顺序写边；失败丢弃临时实例。
    // 完整成功后一起交付主模板版本、实例图和来源索引。
    expansion_inner::instantiate_inner(root, catalog)
}
