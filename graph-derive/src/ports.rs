//! NodePorts 派生入口；只生成节点端口声明，不连接图或填充业务字段。
//!
//! 输入支持 struct 和 enum；struct 的端口写在类型上，enum 的端口写在各变体上。
//! enum 类型上只放公共配置；具名、元组、单元形态均不根据字段推断端口。
//! 属性候选：#[ports(value_type = DataType)]、
//! #[input(id = 0, ty = DataType::Number, name = "a")]、
//! #[input(id = 1, ty = DataType::Number, array)]、
//! #[output(id = 0, ty = DataType::Number)]。
//! 未写 array 即 Single；输出禁止 array；name 缺省为 None，不自动取字段或变体名。
//! 同一方向编号必须唯一，输入输出可以同号，同类型端口可以有多个。
//! 每个 enum 变体独立校验编号；不同变体相同编号不代表不同的代际身份，
//! 图后端必须阻止带连接的变体切换，删除后完整编号也不得复用给另一端口。
//!
//! 生成 graph_core::NodePorts 实现与同模型可见性的元数据访问类型；
//! 不生成 GraphBase、PortAccess、PortConnect，不默认增加模型 Clone/Send/Sync/static。
//! 生成访问对象必须实现 PortRef／InputPortRef，类型标识按借用暴露；
//! 输出不增加输入形态。空端口和空 enum 返回空枚举，不产生伪端口。
//! 泛型和生命周期保留原 where 约束；仅生成实现自身需要的 ValueType: Eq 约束。
//! 运行时路径沿用 #[graph(core = path)] 与 pi_graph_core 重命名解析；
//! 不要求依赖 graph-query、graph-index、pi_graph_ports 或其派生 crate。
//!
//! 缺少 value_type、重复配置、非法属性位置、未知参数、重复编号、非法编号、
//! 输出使用 array、非法 name、union、生成符号冲突均源定位 compile_error。
//! 不允许通过运行时 panic 检查可静态发现的声明错误；失败不产生部分成功展开。
//! 编号、名字和类型从显式声明获得，不依赖声明位置，不执行数据复制或数组聚合。
//!
//! 首版 PortId 固定 u32；id 必须为可解析为 u32 的整数文字，不接受计算表达式。
//! value_type 是公共类型路径，ty 是可在常量上下文求值的该类型表达式，不能依赖 self。
//! 名字只能为字符串文字，省略为 None；array 为不带值的输入标记。
//! 对模型 Foo 生成 `FooInputPort<T>` 与 `FooOutputPort<T>`，T 为 ValueType，
//! 避免把业务模型泛型带入元数据；类型可见性沿用模型，字段私有。
//! 输入真实字段为 value_type:T、name:Option<&'static str>、mode:InputMode；
//! 输出字段为 value_type:T、name:Option<&'static str>。元数据按值构造并实现引用协议，
//! 不要求 T:Clone/Copy，value_type 返回对该拥有值的借用。
//! 每次查询只构造命中的一个对象，编号迭代按源码声明次序生成拥有型固定数组迭代器；
//! 此次序只是本派生的枚举保证，不决定入边或聚合数组顺序。
//! enum 的端口列表由当前变体选择，模式匹配忽略业务字段，不移动或克隆字段。
//! 生成命名按模型前缀隔离；与用户同模块其他项的碰撞由 Rust 名称诊断定位。
//! 原泛型 Self 表达式、不透明类型宏中的 Self 约束沿用现有 Ext 的类型处理限制。
use proc_macro::TokenStream;
#[path = "ports_inner.rs"]
mod ports_inner;

/// # 用途
/// input 为完整 struct／enum 派生输入；成功时生成本模块所述节点级协议。
/// 非法声明应返回源定位编译错误；不修改源文件、图或业务值，不执行 I/O。
/// 全部声明校验成功后生成协议实现；失败返回源定位诊断。
pub(crate) fn derive(input: TokenStream) -> TokenStream {
    // 设计已确认：解析路径和声明 -> 校验方向、编号与符号 -> 生成元数据、查询和枚举。
    ports_inner::derive(input)
}
