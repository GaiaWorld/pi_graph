//! 新属性派生的设计壳；不改变现有 NodeExt/EdgeExt 生成行为。
//! NodeProperties/EdgeProperties 仅用于 enum，可与对应 Ext 同时派生；禁止两种角色
//! 同时用于一个模型。支持命名/元组/空变体及现有泛型/生命周期/Self 限制。
//!
//! 对 enum User 的 Person { name: String }：生成 UserPersonNameKey<原泛型>，
//! 由 User::person_name_key() 构造；元组字段采用 UserPersonField0Key / person_field_0_key。
//! 键以 PhantomData<fn(&User<原实参>)> 关联模型，手写 Clone/Copy/Eq 实现不增加业务泛型约束。
//! 实现 PropertyKey、PropertyReplace、PropertyIndexDefaults、SchemaKey；Node 另实现
//! NodeProperty<Value=字段类型>，Edge 对应 EdgeProperty。字段键 read 按变体借用，
//! replace 错误变体 Err(value) 且不修改；不改变变体、拓扑，不直接取得图可写权限。
//! ORDINAL 按变体/字段原始次序（含未索引字段）分配；零字段模型无伪属性键。
//!
//! 字段允许 #[index(hash)]、#[index(sorted)] 或 #[index(hash, sorted)]；重复种类、
//! 未知参数、enum/变体级 index 均源定位报错。此声明只提供默认启用建议，不创建容器。
//! 每字段生成单一默认配置位置，构造前 ConfigureField 覆盖；重复覆盖报错。
//! 默认索引生成 UserIndexes<原泛型,I> 和 UserIndexConfig<原泛型>，I: Copy+Eq+Hash。
//! UserIndexes 的真实字段为声明了索引的 HashSlot/SortedSlot；无声明字段不引入
//! Clone/Hash/Ord 约束。通过 ModelIndexes/FieldLookup 及 ConfigureField 实现接运行时；
//! 元组链不是唯一字段查找依据，生成的具体 schema 为每个字段提供精确的类型化实现。
//! 槽位结构体声明本身也必须携带对应字段的 Clone/Eq/Hash 或 Clone/Ord 约束；
//! schema impl 沿用这些约束，不污染模型及普通字段键。零槽位或未被槽位使用的
//! 模型泛型通过 PhantomData<fn(&模型)> 保留，不新增模型 Clone/static 约束。
//! 每字段只保留一份 `Option<PropertyIndexConfig<Key>>` 覆盖记录；None 为未输入，
//! Some(Default/Default) 仍算已输入，不能用默认值本身判断是否重复覆盖。
//! Addition 仅包含已注册字段的拥有型键，Change 增加完整身份；每字段 Replacement
//! 包含该字段全部槽的旧/新键，未注册字段可用 ()，不克隆未索引字段。
//! 同字段双注册时两个槽分别拥有键，分别以 Option 表达启停/不适用；
//! Addition/Change/Replacement 均覆盖两槽，所有字段 Clone 在准备期完成。
//! commit_field 只接收一份完整材料，协调层在两槽及旧值清理完成前保持 Invalid；
//! 不承诺提交 Hash/Eq/Ord 或分配不会 panic，也不把统一提交称为 panic 回滚事务。
//! 具体预期形态参考 graph-index/tests/schema_shape.rs；它为手写编译样本，不是宏展开验收。
//! schema 默认配置构造为 UserIndexConfig::new()，每字段覆盖记录均为 None。
//! 生成项的真实布局：UserIndexes 的槽字段以变体/字段/种类命名；UserIndexConfig
//! 每字段一个覆盖记录（含未索引字段）；UserIndexAddition 每启用槽一份 `Option<Value>`；
//! UserIndexChange 包含 id:I 及 UserIndexAddition；每字段替换材料包含 id 和各槽 before/after。
//! 材料与 schema 同可见性，字段私有；命名冲突校验包括所有材料类型和 I 泛型名称。
//! 原模型泛型中已有 I 时须使用不会冲突的内部身份参数名，不能拒绝合法业务泛型。
//! 每字段 FieldLookup 实现不能因 Value 不满足 Eq/Ord 而破坏整个 schema：实现保持
//! 方法级 where 约束；未注册能力返回 None，不要求未索引字段满足 Eq/Ord/Clone。
//! ConfigureField 先校验字段重复 DuplicateOverride、两种 Enabled 支持，再一次写入；
//! 任一 Err 保留全部配置。Default 按 INDEXES，Disabled 关闭，Enabled 仅启用已注册槽。
//! 注册重复校验按 (ORDINAL,IndexKind)，同字段双注册合法，禁用也不能掩盖重复注册。
//! proc-macro crate 的四个 derive 函数必须留在 lib.rs（Rust 强制导出位置），
//! 仅原样委托输入；TokenStream 转换与角色选择在配对芯，生成协议由本壳声明。
//! 构建期统一校验冲突和配置支持。
//! 添加默认未注册的种类须用户提供扩展 schema，不允许 Enabled 静默忽略。
//!
//! 查询构造采用 graph-query 的通用 PropertyQueryExt（eq/range）及 PredicateExt
//! （and/or/ordered），不在每模型重新生成同名算法；键的 Value 约束由方法表达。
//! 模型生成方法仅为字段键构造，不默认生成 Walker 方法或类型擦除注册表。
//!
//! 运行时路径：#[graph(core=path, query=path, index=path)]，默认分别按 pi_graph_core /
//! pi_graph_query / pi_graph_index 解析，继承现有重命名/Itself 规则；新派生消费者显式
//! 依赖这三个运行时包。共用 graph 参数校验规则见 expand.rs；每个参数独立可选，
//! 未知参数、非法路径、跨多个 graph 属性重复同名参数均源定位报错。
//! Ext 接受并校验 query/index，但只使用 core，不因其存在而解析额外依赖。
//! 联合派生共享相同 core 配置，不设置另一个属性命名空间；实际解析兼容性尚待实现验证。
//! 生成项可见性沿用 enum，符号碰撞含键、schema/config、字段键方法必须源定位检测；
//! 公有 enum 的私有字段类型不擅自提升可见性，沿用 Rust 隐私诊断。
//! 未完成的本派生必须显式 compile_error，禁止空 token 或部分展开冒充成功。
use proc_macro2::TokenStream;
#[path = "properties_inner.rs"]
pub(crate) mod properties_inner;

/// 属性派生角色，影响字段写键和默认 schema 的节点/边归属。
#[derive(Clone, Copy)]
pub(crate) enum PropertyRole {
    /// 节点业务模型。
    Node,
    /// 边业务模型。
    Edge,
}

/// # 用途
/// input 为完整 enum derive token；role 选择节点或边。
/// 成功生成上述声明，非法输入源定位 compile_error；不修改图，不创建索引，不执行 I/O。
/// 当前设计入口明确报告尚未实现，既有 Ext 行为保持。
pub(crate) fn derive(input: TokenStream, role: PropertyRole) -> TokenStream {
    // 设计已确认：解析角色/路径/字段声明 -> 校验符号和索引参数 -> 生成键及 schema/config。
    // 泛型 Self 重绑定及诊断遵循原 Ext；失败不产生部分成功输出。
    properties_inner::derive(input, role)
}
