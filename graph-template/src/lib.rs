//! 版本化图模板、跨层接线与实例节点来源。

mod definition;
mod expansion;
mod instance;

pub use definition::{
    PublicPortDirection, PublicPortId, ReferenceId, TemplateCatalog, TemplateDefinition,
    TemplateEdge, TemplateEdgeId, TemplateEditError, TemplateEndpoint, TemplateNode,
    TemplateNodeId, TemplatePort, TemplateVersion,
};
pub use expansion::{
    instantiate, validate, EndpointDeclaration, TemplateError, TemplateErrorKind, TemplateLocation,
};
pub use instance::{GraphInstance, InstanceEdge, NodeOrigin};
