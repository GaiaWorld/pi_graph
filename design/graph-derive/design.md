# graph-derive：业务枚举派生宏

实现根 graph-derive；入口 src/lib.rs；生成契约与流程壳 src/expand.rs；芯 src/expand_inner.rs。
运行时扩展 graph-core/src/project.rs、reference.rs、lib.rs。用户已同意以下第一版边界并要求设计轻审通过后实现。

## 已确认范围

独立 pi_graph_derive proc-macro crate，Rust 名 graph_derive；消费者显式依赖。NodeExt/EdgeExt 只用于业务 enum，生成同样访问能力。运行时 crate 不默认依赖宏。不生成真实索引、Walker DSL 或字段查询 DSL；is_variant 谓词兼容现有扫描。来源参考 https://bryncooke.github.io/graph-api/user_guide/derive_macros.html 。

## 生成 API 与协作

完整生成命名、输入形态、泛型、可见性、诊断与路径语法以 src/expand.rs 为单一来源。示例 Tile::Ground 生成 TileLabel、TileGround 标记、TileGroundRef/TileGroundMut 及 label/is_ground/as_ground/as_ground_mut；命名字段返回字段引用，元组字段用 field_0，无字段变体也支持投影。

Project 只读协议保持；新增 ProjectMut<P> 独占借用协议，不授予额外写入权限。NodeReference/EdgeReference/OptionalEdgeReference 基于已有 Deref/DerefMut 和权重投影能力转发，输出受 self 及 Guard 生命周期约束；缺省边无属性返回 None。索引后端不能通过该宏获得原本未开放的可写权重。

宏依赖 syn 2、quote 1、proc-macro2 1、proc-macro-crate 3 和 heck 0.5；运行时路径默认按 pi_graph_core 包名发现，支持依赖重命名及显式 #[graph(core = path)]。不新增公共标签 trait，标签由生成 enum 和固有方法表达。模块外的同名项冲突由 Rust 编译器诊断，宏只校验自身生成符号冲突。

用户确认的实现边界修订：可解析类型中的递归/关联 Self 继续支持；不透明类型宏及相关约束宏 token 含 Self 时源定位报错，要求显式 enum 类型。不含 Self 的宏保持原 token，不得自行替换或 stringify 改变含义。此限制经实现独立审查发现后获得用户确认，取代此前所有嵌套 Self 的无条件支持表述。

## 验收

公开消费者测试覆盖两类宏、三种字段形态、所有生成访问、只读可写投影、错误变体、可缺省属性、泛型/生命周期/const 泛型/where/默认参数、同名变体不同 enum、raw 标识符、嵌套模块及可见性。compile-fail 测试覆盖 struct/union、未知/重复属性、重复生成、内部冲突及借用逃逸。独立消费者覆盖运行时依赖重命名和路径覆盖。通过实际图存储和扫描搜索测试生成谓词，而非只比较 token。

## 状态与验证

设计独立轻审复审通过。实现阶段对不透明宏含 Self 的边界经用户确认修订后，已完成宏芯及编译验收，同一独立 functional-review 会话最终复审通过，无剩余阻塞。

最终由主会话复验：cargo check --workspace --all-targets --quiet、cargo test --workspace --quiet、cargo fmt --all -- --check 全部成功，零编译警告。UI 消费者 3 个 compile-pass、25 个 compile-fail 全通过；独立路径消费者 default/renamed/explicit/itself 全通过，另有真实图扫描和 Guard 投影测试。未提交或发布。

实现工作流外层因未完成编号删除而提前结束，未运行外层审查节点；完成结论依据实现会话独立审查通过及主会话实际复验，不以外层 FLOW_COMPLETE 冒充完整验收。
