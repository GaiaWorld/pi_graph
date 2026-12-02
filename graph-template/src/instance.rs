use std::collections::HashMap;

use graph_storage::{SparseGraph, SparseNodeId};

use crate::{ReferenceId, TemplateNodeId, TemplateVersion};

/// 实例边数据。拓扑端点由稀疏图持有，这里只记录端口选择和业务数据。
pub struct InstanceEdge<E, P> {
    /// 源实例节点的输出端口编号。
    pub source_port: P,
    /// 目标实例节点的输入端口编号。
    pub target_port: P,
    /// 从声明此边的模板连线复制的初始数据。
    pub data: E,
}

/// 一个实例节点在展开前的出处，与实例节点身份独立。
pub struct NodeOrigin {
    /// 声明该节点的精确模板版本。
    pub version: TemplateVersion,
    /// 节点在该模板版本中的本地标识。
    pub node: TemplateNodeId,
    /// 从实例根逐层经过的引用位；空路径表示主模板本层。
    pub reference_path: Vec<ReferenceId>,
}

/// 已经完整展开的图。图和来源一起拥有，公开只读访问以维持两者对应关系。
pub struct GraphInstance<N, E, P> {
    /// 展开所用的主模板精确版本。
    pub(crate) root_version: TemplateVersion,
    /// 所有展开节点和边所属的单张图。
    pub(crate) graph: SparseGraph<N, InstanceEdge<E, P>>,
    /// 以本实例节点身份索引，每个生成节点恰好有一个来源。
    pub(crate) node_origins: HashMap<SparseNodeId, NodeOrigin>,
}

impl<N, E, P> GraphInstance<N, E, P> {
    /// 借用已展开的图，不改变图或来源；可使用已有图读取和遍历接口。
    pub fn graph(&self) -> &SparseGraph<N, InstanceEdge<E, P>> {
        &self.graph
    }

    /// 借用创建该图所用的主模板版本，不查询当前版本目录。
    pub fn root_version(&self) -> &TemplateVersion {
        &self.root_version
    }

    /// node 为本实例的节点 ID，找到时借用来源，否则返回 None；不修改状态。
    /// 实例节点 ID 不带图身份，调用方须从当前实例中取得 node。
    pub fn node_origin(&self, node: SparseNodeId) -> Option<&NodeOrigin> {
        self.node_origins.get(&node)
    }
}
