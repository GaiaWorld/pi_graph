# 属性查询与索引设计

实现根：graph-index；跨包契约在 graph-core/src/property.rs、mutation.rs 与 graph-query/src/property_query.rs。主壳/芯为 graph-index/src/indexed.rs / indexed_inner.rs、collection.rs / collection_inner.rs。

当前主线：先逐步完成内存同步索引。SparseGraph 单字段节点 Hash 已实现；异步、增量构建、发布与联合读取仅保留既有协议，暂停扩展，不是同步能力的前置条件。

## 问题与需求

属性图需要按业务字段寻找节点/边，并在图变化后保持检索正确。原有扫描能表达条件，但不能代替真实属性索引。

已确认的总体目标：类型化属性键及等值/范围条件；Hash/排序索引及统一写入维护；derive 生成字段键、查询构造与默认索引描述。默认索引允许构造时覆盖/禁用/增加，不隐含唯一性。总体目标不代表当前实现范围。

### 当前可观察能力

- 已有 SparseGraph 可建立一个节点字段的 Hash 索引；Equal 条件返回全部匹配身份，无序、去重，重复属性值保留多个节点。
- 插入、属性替换、删除更新局部桶，无需每次全量重建。不匹配字段变体的节点可存在，错误 setter 不改变模型。
- 保留完整 SparseNodeId；删除/复用槽位不能使旧代际误命中新节点，ID 仍须来自本图。
- 提交中 panic 后拒绝查询及继续写入，重建成功后恢复；不承诺任意 panic 下图数据回滚。
- 当前使用 IndexedGraph 固有入口，无 NodeSearch/IndexedNodeMut trait 或监听器实现。

### 同步扩展的设计壳

新增声明与接线不代表业务可用。跨模块路径为：可选属性派生生成字段键及具体 schema/config → ConfigureField 构造前覆盖 → NodeIndexes/EdgeIndexes 绑定角色 → IndexedGraph::new 离线构建 → 既有 NodeSearch/EdgeSearch 执行结构条件。旧单字段 Hash 固有入口保持。

- 多字段指独立字段槽及 And/Or，不建立复合键。schema.rs 定义真实 HashSlot/SortedSlot、字段身份、配置校验、准备/提交材料；具体 schema 可手写或由新派生生成。
- 普通过滤无序；ordered.rs 的 Ordered 明确单字段升降序，可结合范围过滤，无排序索引时扫描后排序；同值身份顺序任意。execution.rs 已为具体条件接入 Evaluate/ExecuteQuery，芯为明确未实现桩，不与任意闭包搜索重叠。
- model_sets.rs 的 NodeIndexes/EdgeIndexes 将同模型/同身份类型的两种角色区分；sync_edit.rs 负责多字段写入及删节点级联边清理，自环去重，平行边保留独立身份。
- 默认配置在构造前通过 ConfigureField 覆盖；注册决定静态约束，运行禁用不取消 Clone/Hash/Ord。未注册种类的 Enabled 必须报错；增加能力需新的具体静态 schema。
- graph-derive/src/properties.rs 保存可选 NodeProperties/EdgeProperties 的生成契约，入口当前明确 compile_error；保留 NodeExt/EdgeExt 行为。查询构造共用 graph-query/src/builders.rs，不重复生成算法。
- 普通 Err 原状，准备期 panic 不改图；提交期间保持 Invalid 直到所有槽和旧值清理完成。受控修改 trait/通知尚未接入，不将 setter 冒充监听器协议。

### 逐步补齐项

排序索引构建/查询/维护、边索引、多字段集合、运行配置覆盖、通用 trait 适配及 derive 集成均待完成。先闭合每种同步能力的真实使用路径，再扩展后续协议；不从大量接口声明推断功能可用。

索引统一命名为排序索引（SortedIndex、IndexKind::Sorted、PropertyIndexConfig::sorted），强调按属性值有序组织；Range<K> 继续表示范围查询条件。命名不代表已实现有序遍历、排序输出或分页能力；后续按明确查询契约补齐。

## 数据表示与协作

- graph-core::PropertyKey 关联模型与值类型；PropertyReplace 只提供独占字段替换，不能独立保证索引一致。现有 NodeProperty/EdgeProperty 的写入能力需要关联值类型一致。
- graph-query 的 Equal/Range/And/Or 是条件描述；仅 Equal 当前有具体索引执行。闭包扫描实现已有泛型 NodeSearch，未来适配须处理重叠实现问题。
- graph-index::HashIndex 拥有克隆的属性值和身份桶；SortedIndex、IndexChain 是后续容器声明。具体字段、变体和约束在 collection.rs 单源定义。
- IndexedGraph 拥有底层图、索引及重建配置，真实字段和状态约束在 indexed.rs；不开放底层引用来绕过维护。
- graph-index 单向依赖 graph-storage 实现明确的 SparseGraph 适配，后者不反向依赖索引。任意 GraphInsert/GraphRemove 不足以证明联合事务能力。

字段键构建要求 Clone，当前查询/写入还要求 Eq；字段值要求 Clone + Eq + Hash。后续排序索引要求 Clone + Ord。普通扫描和整个业务模型不因此要求 Clone，也不以 Any/TypeId 强制模型为 static。

## 一致性与取舍

具体分支、提交顺序和恢复流程只在 indexed.rs 的方法契约及流程注释维护，文档不复述算法。

普通 Err 保留图及索引原状。提交期 panic 不伪装成业务错误；失效后完整重建。Clone/Hash/Eq/Drop 的 panic 原样传播。调用方及业务模型不得以内部可变性、外部别名或不遵守契约的属性键修改索引相关字段；包装所有权不能自动阻止业务类型自身的旁路。

当前 setter 不发送事件。后续若实现 IndexedNodeMut/IndexedEdgeMut，必须满足 graph-core/src/mutation.rs 的提交后通知规则，不能将索引提交交给 MutationListener。

NodeIndexable 是身份到槽位映射，与属性索引不同；GraphVersion 仅跟踪拓扑，不能用来判断属性索引是否新鲜。

## 最小异步读取路径

当前继续闭合读取视图 → 邻接游标 → 节点数据读取 → BFS；索引构建、发布与恢复暂不扩展。AsyncNodeAccess 在 graph-core/src/async_access.rs 定义，异步取得复用 NodeRef 的访问对象，允许借用、Send Guard 或拥有型解码数据，不强制模型 Clone。BFS 保持只返回 ID；调用者在同一读取视图上取得节点并同步读取 weight，节点读取的重试/停止不交给 BFS。graph-query/tests/async_read_contract.rs 仅核查公共组合签名，不执行遍历桩。

已确认首个后端为 SparseGraph 的借用式只读异步适配 SparseAsyncRead（graph-storage/src/async_read.rs），同一视图固定拓扑与业务数据，不复制模型。共享借用阻止普通独占编辑；调用方还须保证模型内部可变性及外部别名不会改写数据，Sync 本身不能证明冻结。视图无远端租约，派生对象受借用生命周期限制，错误为 Infallible；节点缺失为 None，邻接缺失为空。邻接游标直接保存实际 OutNeighbors 迭代器而非物化全部邻居，保留平行边和自环顺序。此适配仅验证协议，真实分页/Pending/取消/失败需测试后端覆盖，不能证明远端 I/O 性能。既有 GraphSnapshot 不扩展，BFS 仍只输出 ID；非法起点违反其既有前提，首版不添加自动读取起点。适配及 BFS 的芯仍为显式失败桩，当前只完成设计接线。

验收分工：公开路径覆盖同视图 BFS 后读取数据、层序、环/平行边/自环去重、非 Clone 模型、空/失效身份及读取对象与游标共存；脚本化读取后端覆盖创建游标 Pending、逐项 Pending 后取消再推进、错误只报告一次及资源释放。节点读取错误由调用者决定重试，不能错误地耗尽 BFS；芯测试仅补充状态转换边界。编译消费者不执行桩，不计为行为通过。

2026-11-11 独立 design 轻审通过：范围为 AsyncNodeAccess、SparseAsyncRead/SparseAsyncNeighbors、AsyncBfs 的读取组合与必要存储引用；无阻塞待定或确定性设计缺陷。工作区全目标编译及格式检查通过，编译消费者不计行为验收；现有设计桩警告如实保留。该结论不包含 DFS 实现、异步索引构建/发布/恢复或实际异步运行正确性，可以进入代码实现阶段。

## 后续异步设计保留项

已确认磁盘/远端 I/O 方向、Send Future/游标、运行时无关及同步快路径。具体协议在以下源码声明中保留；无具体后端，也未连接同步 IndexedGraph：

| 声明位置 | 保留的职责及关键决定 |
|---|---|
| graph-core/src/async_visit.rs；graph-query/src/async_query.rs | 可失败分页 ID 读取；取消不漏未交付项；首次读取 Err 后耗尽 |
| graph-query/src/async_walker.rs | 异步 BFS 正向分页、DFS 正向游标栈；同步 DFS 保持已有逆序；实现仍是桩 |
| graph-index/src/async_index.rs | 异步候选检索不漏真匹配；最终属性与可见性由查询执行层复核 |
| graph-index/src/async_build.rs、build_batch.rs | 分批首次构建/已有代际增量维护；批次幂等、源位置与目标版本关联；写入取消不等于未执行 |
| graph-index/src/build_metadata.rs | 检查点、会话与封存代际共享来源/配置上下文及位置类型；令牌真实性须由后端验证 |
| graph-index/src/publication.rs、read_session.rs | 完整查询清单 CAS 发布；操作身份去重和状态确认；读取固定兼容图/索引代际 |

发布只切换查询读版本，不是源图/远端索引的分布式写事务。已封存不等于已发布，已发布不等于仍为最新；旧读会话资源或租约失效时报错，不切换新状态。相关取消/恢复、输入完整性及资源保留规则以对应源码契约为准。

## 同步范围收尾与实现边界

六项同步能力以 schema.rs、model_sets.rs、sync_edit.rs、sync_query.rs、execution.rs 和 graph-derive/src/properties.rs 为设计入口。重复覆盖使用 SchemaError::DuplicateOverride；增加默认未注册能力由新的具体静态 schema 提供，不依赖尚无执行适配的 IndexChain。

查询首版允许全量身份/引用枚举：局部保留 NodeReference/EdgeReference，再借用形成行流交给 ExecuteQuery，候选限制与精确复核在执行层进行。引用缓冲 O(V/E)，不能宣传为避免全表扫描；排序索引不改变普通过滤无序语义。库内协调模块经 IndexedGraph 壳的 pub(crate) 字段访问源图、两组索引及状态，库外仍不能取得底层图借用。

Rust proc-macro 的 derive 导出函数位于 crate 根，graph-derive/src/lib.rs 四个入口原样委托到各自配对芯；TokenStream 转换和角色选择由芯完成，生成契约仍在 expand.rs/properties.rs。该宏包已通过新版 zcode lint。旧 Ext 参数解析器尚未实现新共用路径契约，新属性宏尚未生成任何成功输出；这是明确的待实现范围，不属于新增功能已可用的证明。

以下仍是实现/后续范围与验证限制：

- 同步扩展已有角色/schema/配置/执行声明，实际构建、查询、维护及属性派生仍为未实现入口；graph-index/tests/schema_contract.rs 已编译核查泛型公共消费者的配置、构造、组合排序查询与节点/边写入签名；schema_shape.rs 另以手写预期展开形态检查借用模型、仅 Ord 不 Hash 的排序字段、不可克隆未索引字段及同字段 Hash+Sorted 双槽的独立拥有型键材料；具体 schema 自动生成及运行行为仍待验证，不阻塞当前单字段 Hash。
- async_build.rs / async_index.rs：源枚举、内容校验、检查点保留期及真实后端适配。
- publication.rs / read_session.rs：完整清单的具体资源布局及静态类型绑定；发布/联合读取/AsyncSearch 尚未实现。
- 工作区最低 Rust 版本未声明；开发环境使用 rustc 1.100.0-nightly，不将语法最低版本当作工作区 MSRV。

局部未知点继续以源码 @to_design 标记；后续完成对应能力时更新本节，不增加并行状态册。

## 验证与证据边界

工作目录 D:/dev/pi_graph。本次整理前 cargo test -p pi_graph_index --quiet 通过 3 个真实集成测试；整理后运行相同测试、工作区编译、格式及文档检查确认无行为变化。实际本轮检查结果在会话汇报，不将编译/文档通过称为全部设计通过。

反向编译验收位于 graph-index/src/schema.rs 的 HashSlot/SortedSlot 与 graph-query/src/property_query.rs 的 And 文档：f32 即使禁用也不能登记 Hash/Sorted 槽，跨模型条件不可组合。cargo test -p pi_graph_index -p pi_graph_query --doc --quiet 已通过 3 项 compile_fail；这是静态约束验收，不验证查询/更新算法。

同步验收入口为 graph-index/tests/node_hash.rs：已有图构建含重复值/错误变体；插改删局部维护及失效代际；提交中断后拒绝查询及重建恢复。整理不改断言、不新增业务能力。

级联删除前提已通过 graph-index/tests/cascade_prerequisites.rs 验证：公共出入边枚举可收集自环/平行边并读取旧权重；一次底层删节点只推进一次版本并保留无关边。索引联合删除的材料与流程在 sync_edit.rs::PreparedNodeRemoval/remove_node，实际算法尚未实现。

已有边界：graph-index 的 PreparedNodeRemoval 为设计声明，尚未使用，新增一组 dead_code 警告，graph-query 异步 Walker 桩仍有 5 组；本轮未重跑全工作区测试，不声称全量回归通过。最新工作区全目标编译、指定 index/query 包测试及格式检查通过，含 4 项集成测试和 3 项 compile_fail 文档测试，另 21 项文档示例忽略。新版 lint 在 graph-core 通用适配/引用模块的命中须按实际职责判断，不能直接将原 55 条诊断视为代码缺陷；其中十项缺用途已补齐，通用模块无需为机械命中强拆芯，依赖包尚未完成全量机械检查。独立 zcode 轻审已完成三轮：本次四项项目问题（异步 Walker 的 self 委托、用途小结、执行流程单源、Ext 状态标记）已修正并复核，无新确定性缺陷；新版规范已允许过程宏根入口，本轮四个入口修正后宏包 lint 通过，无新增壳结构体或公开签名。已逐项核实并更新 double_derive 的 Hash 全限定路径和 index_attribute 的编译器帮助文本快照，错误类别及源位置保持不变。重新运行 cargo test -p pi_graph_derive --quiet 全部通过，含 28 项 UI 用例、运行时消费者及文档测试；该结论限于当前开发工具链。
