//! 派生宏展开壳：NodeExt 与 EdgeExt 共用同一 enum 生成协议。
//! 支持命名字段、元组和无字段变体，以及类型/生命周期/常量泛型和 where 约束。
//! 对 enum E 的变体 V，生成 ELabel、EV 标记、EVRef/EVMut 视图；沿用 enum 可见性。
//! ELabel 无泛型且派生 Debug/Clone/Copy/PartialEq/Eq/Hash；变体与原 enum 同名。
//! 标记为无泛型零大小类型；视图带新借用生命周期及原泛型，私有字段保留引用。
//! 视图用 PhantomData 关联原 enum，避免未使用泛型和生命周期丢失；无字段变体也有空视图。
//! E::label/is_v/as_v/as_v_mut 及 `Project<EV>`/`ProjectMut<EV>` 均按变体匹配。
//! is_v 是 Fn(&E)->bool 兼容谓词；错误变体投影返回 None，不改变 enum 判别式。
//! 字段访问返回 &F / &mut F；命名字段用 field/field_mut，元组用 field_0/field_0_mut。
//! 原泛型默认值与约束须按声明/impl 所在位置合法保留，不添加 Copy/Clone 等业务约束。
//! 名称转换使用 heck 的 snake_case；原始标识符去除 r# 后参与组合，访问器按需用 raw ident。
//! 生成项内部冲突须在源位置诊断；同模块外部项冲突由 Rust 编译器诊断，不声称宏可扫描模块。
//! 仅 enum 可派生；重复使用两种宏、struct/union、不支持或重复的 graph 参数均编译失败。
//! 共用 enum 级 #[graph(core = path, query = path, index = path)]；各参数独立可选。
//! Ext 仅使用 core；query/index 必须解析为合法 Rust Path 但不解析依赖、不生成引用，
//! 因而仅用 Ext 不需要新增运行时依赖。未知参数和跨多个 graph 属性的重复参数均报错。
//! core 默认按 pi_graph_core 包名解析依赖重命名。
//! 设计已确认、扩展尚未实现：expand_inner.rs::runtime 当前仅支持 core，既有行为保留。
//! query/index 的支持及消费者/诊断验收属于待实现范围，当前输入仍会被拒绝。
//! 路径规则：显式覆盖优先；FoundCrate::Name 若为未重命名包键 pi_graph_core，生成 ::graph_core；
//! 真正重命名依赖使用其 extern 名（连字符规范为下划线）。Itself 仅在运行时库目标使用 crate，
//! 同包独立测试/示例通过显式 graph(core=graph_core) 覆盖，不将测试 crate 当作运行时库。
//! 生成视图的字段类型及 where 等约束中的 Self（含嵌套及关联类型）必须绑定原 enum 完整实参，
//! 不得在视图上下文重新解释为视图类型；保留原泛型和约束语义。
//! 不透明类型宏及相关约束中的宏 token 若含 Self，明确源定位报错，不猜测或改写宏语义；
//! 调用方须在该宏中使用显式 enum 类型。不含 Self 的宏 token 原样保留。
//! EVRef 与 EVMut 都生成 fn field(&self)->&F；只有 EVMut 生成 fn field_mut(&mut self)->&mut F。
//! 两种访问的返回生命周期均绑定本次接收者借用，不直接延长为视图内部生命周期。
//! 同一 EVMut 的可写字段重复借用必须经 Rust 借用检查，不能产生重叠可写引用。
//! as_v(&self)->Option<EVRef<'_,原实参>>；as_v_mut(&mut self)->Option<EVMut<'_,原实参>>。
//! 不依赖调用方 prelude/import。
//! 不注册 index 属性，不生成字段索引、查询 DSL 或 walker 方法。
use proc_macro2::TokenStream;
#[path = "expand_inner.rs"]
pub(crate) mod expand_inner;
/// 业务角色；两类宏生成相同模型访问能力，不产生存储依赖。
#[derive(Clone, Copy)]
pub(crate) enum ModelKind {
    /// 节点业务模型。
    Node,
    /// 边业务模型。
    Edge,
}
/// # 用途
/// input 为完整 derive token，kind 为角色；返回生成声明或带源位置的 compile_error。
/// 不更改源 enum，不执行 I/O 写入，不创建图或索引；非法输入不得通过 panic 报错。
/// 生成代码使用的唯一协议为本模块头部契约及 graph_core::Project/ProjectMut。
pub(crate) fn derive(input: TokenStream, kind: ModelKind) -> TokenStream {
    // 设计已确认：解析 enum 与 graph 属性；检查名称冲突及支持形态；解析运行时路径。
    // 生成标签、标记、视图和访问器及投影实现；失败返回源定位 compile_error，不部分成功。
    expand_inner::derive(input, kind)
}
