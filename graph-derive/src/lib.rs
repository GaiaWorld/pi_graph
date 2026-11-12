//! 业务枚举派生宏入口；生成类型安全的标签、借用投影及扫描谓词。
//! 宏按需显式依赖；graph-core 不默认依赖本 crate。
//!
//! ## 示例
//!
//! ```rust
//! use graph_derive::NodeExt;
//! use graph_core::{Project, ProjectMut};
//!
//! #[derive(NodeExt)]
//! enum Tile {
//!     Ground { elevation: i16 },
//!     Water { depth: u16 },
//! }
//!
//! let mut tile = Tile::Ground { elevation: 3 };
//! assert_eq!(tile.label(), TileLabel::Ground);
//! assert!(tile.is_ground());
//! *tile.as_ground_mut().unwrap().elevation_mut() = 5;
//! let view = Project::<TileGround>::project(&tile).unwrap();
//! assert_eq!(*view.elevation(), 5);
//! ```
//!
//! 生成项以原枚举名称为前缀；元组字段使用 field_0 等访问器。
//! 支持泛型及生命周期；字段借用不能超过视图或源 Guard 的有效期。
//! 可使用 #[graph(core = path)] 覆盖运行时路径；不透明类型宏参数含 Self 时明确报错。
//! 不生成索引，is_variant 谓词使用后端现有扫描查询。
use proc_macro::TokenStream;

mod expand;
mod ports;
mod properties;
use expand::expand_inner;
use properties::properties_inner;

/// # 用途
/// input 为节点 struct 或 enum 的派生输入，按显式属性声明端口。
/// 只生成节点级 NodePorts；显式属性与诊断契约见 ports 模块。
#[proc_macro_derive(NodePorts, attributes(graph, ports, input, output))]
pub fn node_ports(input: TokenStream) -> TokenStream {
    ports::derive(input)
}

/// # 用途
/// 为节点 enum 生成字段键和默认索引 schema；当前为明确报错的设计入口。
/// input 为 enum derive 输入，声明契约见 properties；不建立运行索引。
#[proc_macro_derive(NodeProperties, attributes(graph, index))]
pub fn node_properties(input: TokenStream) -> TokenStream {
    properties_inner::node_properties(input)
}

/// # 用途
/// 为边 enum 生成字段键和默认索引 schema；当前为明确报错的设计入口。
/// input 为 enum derive 输入，错误不得空展开冒充成功。
#[proc_macro_derive(EdgeProperties, attributes(graph, index))]
pub fn edge_properties(input: TokenStream) -> TokenStream {
    properties_inner::edge_properties(input)
}

/// # 用途
/// 为节点业务枚举生成标签、投影和扫描选择器；不生成存储或真实索引。
/// input 为 enum derive 输入；具体生成命名与形态契约见 expand 模块；支持泛型及所有变体字段形态。
/// 无效输入返回带源定位的 compile_error，不允许空展开冒充成功。
#[proc_macro_derive(NodeExt, attributes(graph))]
pub fn node_ext(input: TokenStream) -> TokenStream {
    expand_inner::node_ext(input)
}

/// # 用途
/// 为边业务枚举生成模型辅助；与 NodeExt 共用展开流程，角色为边。
/// input 为 derive 输入；诊断规则同 node_ext，不为无属性连接生成伪属性。
#[proc_macro_derive(EdgeExt, attributes(graph))]
pub fn edge_ext(input: TokenStream) -> TokenStream {
    expand_inner::edge_ext(input)
}
