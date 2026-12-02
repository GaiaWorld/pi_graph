# 端口图设计

实现根：graph-core/、graph-storage/、graph-derive/。
协议入口：graph-core/src/port.rs、access.rs、edit.rs。
包装层壳芯：graph-storage/src/port_graph.rs、port_graph_inner.rs。
宏壳芯：graph-derive/src/ports.rs、ports_inner.rs；过程宏根入口为 lib.rs::node_ports。
当前阶段：端口查询／编辑及 NodePorts 宏展开已实现，并通过独立规范／规格审查；范围外异步读取等桩未实现。

## 范围与需求

概念单源见 concepts.md。节点具有输入／输出端口，端口按节点、方向、稳定编号定位，带连接值类型和可选名字。类型相同即兼容。同节点允许多个同类型端口。

单值输入最多一条入边；数组输入每条边贡献一个元素，一条边也得到长度为 1 的数组，无边为空数组。单值无边时无值，执行策略由执行层决定。输出多边分发同一值。完整端点对禁止重复连接；聚合顺序由后端决定。图结构允许未连接输入，不实现执行器。

同一节点身份、同一方向内完整 PortId 删除后不复用，改名与重排不改身份。已连接端口的删除、类型或接收形态变化必须先断开其全部边；其他端口连接不受影响。

## 协议与消费者

- NodePorts：节点自身声明，不依赖图身份，是派生宏生成目标。
- PortBase、PortIds：图级端口类型与编号枚举。
- PortAccess::node_ports：取得实现 NodePorts 的节点端口视图，元数据借用该视图。
- EdgePortEndpoints：同一实体边的端口端点，投影节点须与 EdgeEndpoints 一致。
- InPortEdges：执行器取得输入关联边；输出连接通过 OutEdges 与端点查询取得。
- PortConnect：原子受校验连接，返回 pi_result::TypedResult<EdgeId, PortConnectError>。

图的 NodeId／EdgeId、节点级邻接及算法协议保持不变，不把端口提升为节点。只读复合能力不强制加入 GraphBase／ReadGraph。错误使用 crates.io pi_result 0.1.1，错误上下文显式实现标准库 Display／Error，不直接依赖 thiserror；旧 API 不整体迁移。

## 存储与所有权

PortGraph<G> 拥有存储、每节点每方向的已用编号历史和独立 revision。首个后端是 SparseGraph<N,PortEdge<E,P>>，P 与 N::PortId 一致。PortEdge 保存两端编号与业务 E；节点级端点只由底层图维护；当前声明只从 NodePorts 读取。

NodePortsView 持有节点引用／Guard，查询时才借用其权重，避免自引用和 Clone 要求。PortEdgeView 持有底层边对象，对外 weight 只暴露 E。PortIds 与 InPortEdges 使用拥有型编号列表，允许查询分配；后者时间 O(节点入度)，空间 O(匹配边数)。不额外建立端口邻接索引。

包装层不提供可变底层访问、NodeMut、GraphInsert、批量编辑或任意属性 setter。节点经 replace_node 整体提交：新编号检查历史，变化端口检查关联边；仅业务值或名字变化可保留连接。不要求 N 或 ValueType:Clone。

非空导入完整校验当前枚举声明与实际连接，历史从导入时开始；不证明导入前的编号使用情况。into_inner 丢弃历史，再导入是新保证起点。不能穷举无限编号域验证恶意 NodePorts 实现；手写实现须遵守枚举／查询一致与共享访问不改定义的协议。

## 后端能力与提交边界

CoexistingGraphRead（access.rs）显式保证节点／边对象与入边迭代可共存，不代表快照或多线程。SparseGraph 显式实现，包装层条件保持。替换所需出边 ID 先收集，释放出边迭代后再嵌套读取，避免扩展标记范围。

AtomicGraphInsert／AtomicGraphRemove（edit.rs）显式增强正常 Err 的完整可观察状态原子性；基础 GraphInsert／GraphRemove 保持兼容。包装层写入口依赖增强能力。SparseGraph 的接线按准备后提交的现有实现保证；不以读取能力推导写原子性。

底层插入／删除关联 Error 约束为 std::error::Error + Send + Sync + 'static，可通过 Report::new(error).change_context(领域上下文) 保留原始类型。正常 Err 保持拓扑、身份、业务值、历史、顺序及版本；容量和分配器状态不在可观察保证内。Hash/Eq/Drop、分配或底层访问 panic 不承诺回滚。插入先准备历史和容量，底层成功后不再执行可返回 Err 的步骤；删除节点用底层一次原子级联，不逐边补偿。替换用 NodeMut 整体移出旧值，提交历史和修订号后再释放旧值。

独立 revision:u64 导入为 0；每次成功编辑加一，替换相同内容也加一；失败或删除不存在元素不变，耗尽后拒绝实际变更。不直接转发底层 GraphVersion。节点身份回绕保证沿用后端，不能保留旧键跨越其有效保证区间。

## 宏

NodePorts derive 的语法、生成类型布局和诊断单源在 graph-derive/src/ports.rs。支持 struct 类型级、enum 变体级显式声明，固定 u32 文字编号、常量类型标识表达式、可选名字与输入 array 标记；不推导业务字段、不执行值填充。

参考 pi_graph_ports_derive 0.2.0 发布源码，其 TypeId 匹配和按源节点收集不适合多个同类型编号端口，故未依赖或复用其执行机制。参考地址：https://docs.rs/crate/pi_graph_ports_derive/0.2.0/source/src/lib_inner.rs 。

## 验证设计

公开壳行为验收放在 graph-storage/tests/port_graph_contract.rs（实现阶段创建），以 SparseGraph + 手写 NodePorts 绕过宏桩：
- 非空导入保留身份、业务数据、顺序，非法端点／类型／单值多边／重复连接拒绝；校验前后观察所有可见状态。
- 公共入口串联插入、连接、改名替换、断开、删除端口、拒绝重用编号；跨调用验证历史，且不同节点／方向相同编号不冲突。
- 使用可注入失败且实现原子能力的后端，验证每个正常错误分支不改变业务值、拓扑、端点、顺序、历史和修订号；报告 downcast 保留原始后端错误类型。
- revision 耗尽通过同模块测试夹具设置，验证实际修改拒绝、缺失元素删除仍为 false；不增加生产可写修订号接口。
- 自环、同类型多端口、非 Clone 类型标识、同时存活的节点／边 Guard；生命周期 compile-fail 验证端口引用不能越过视图。

芯单测只补充声明差集、历史新增／删除分类、连接容量与重复检测等边界计算，不替代跨调用提交验收。读取共存能力以 SparseGraph 的真实嵌套共享读取验证；错误接链以独立泛型编译样本验证，不调用行为桩。

宏成功展开在 graph-derive/tests 的集成样本验证 struct／enum、泛型生命周期、空端口、非 Clone 类型标识、同类型不同编号、运行时依赖重命名和现有 NodeExt 组合；trybuild 验证重复编号、错误属性位置、未知参数、错误 id／name、输出 array、缺失 value_type 等源定位失败。不在设计期运行会调用未实现桩的业务验收。

## 审查范围与当前证据

独立审查主体为端口新增文件及相关协议新增声明、Cargo 接线。sparse.rs 只审查新增的 CoexistingGraphRead／AtomicGraphInsert／AtomicGraphRemove 接线及支撑语义的只读实现证据；既有 SparseEdges::next、Clone 与旧文档不转换为本次设计所有权。grid.rs、async_read.rs 的既有 lint 问题亦非本次修复范围；没有隐藏、抑制或宣称其通过。

工作区编译、格式以及错误接链测试最近成功（1 passed）；query 5、storage 4、index 1 项 dead_code 警告（测试目标重复报告）。zcode 0.1.22 使用 nightly-2026-07-14、Dylint 6.3.2；定向 pi_graph_derive lint 成功，工作区 lint 失败，110 项错误位于范围外 grid.rs（109）和 async_read.rs（1）。完整原始输出及运行前后 49 个文件指纹保存在 .opencode/port-review/lint-derive.json 和 lint-workspace-bound.json；编译／格式／错误接链证据为 checks.json。证据目录只保存工具材料，不是额外设计稿。

2026-11-11 端口设计独立轻审通过。用户随后授权全工作区 lint 修复与实现：既有壳芯转换独立复审通过，全工作区 zcode lint 已通过；端口实现独立规范／规格审查通过，无阻塞发现。有效实现证据 .opencode/port-review/implementation-final.json：存储芯 12、公开契约 8、错误接链 1 项通过，derive 全包含 41 个 UI 样本及路径消费者通过，workspace check/fmt/zcode lint 成功。既有 dead_code 警告保留，不宣称 Clippy 零警告。工作流曾误纳范围外 T1–T4 并触发重复保护；实际实现与独立审查仅涵盖 T5–T18 和端口宏，不将范围外桩伪报完成。未提交发布。
