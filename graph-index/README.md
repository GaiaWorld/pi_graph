# pi_graph_index / graph_index

强类型属性索引与拥有型图包装。**当前可运行范围是 SparseGraph 的单字段节点 Hash 索引。**

## 使用入口

字段键实现 graph_core::PropertyKey；需要修改字段时另实现 PropertyReplace。键的 Clone + Eq 用于保留配置和识别同一字段，字段值要求 Clone + Eq + Hash；整个业务模型不要求 Clone。

~~~rust,ignore
type Users = graph_index::IndexedGraph<
    graph_storage::SparseGraph<Person, ()>,
    graph_index::HashIndex<Username, graph_storage::SparseNodeId>,
    graph_index::IndexEnd,
>;

let mut users = Users::new(source, Username, ())?;
let id = users.insert_node(Person::User("alice".into()))?;
let query = graph_index::Equal { key: Username, value: "alice".into() };
let matches: Vec<_> = users.search_nodes(&query)?.collect();
users.set_node_property(id, Username, "bob".into())?;
users.remove_node(id)?;
~~~

完整可执行的模型、字段键及调用见 [tests/node_hash.rs](tests/node_hash.rs)。上例使用该测试的业务类型，文档片段不作为独立可编译示例。

## 能力范围

| 能力 | 当前状态 |
|---|---|
| 已有 SparseGraph 构建节点 Hash，Equal 查询 | 已实现，允许重复值、无序返回完整 ID |
| 插入、字段替换、删节点 | 已实现，只更新受影响桶；底层删除同时清理关联边 |
| 提交中断后拒绝查询、全量重建 | 已实现，不承诺图数据回滚 |
| IndexEnd 空集合 | 已实现 |
| 排序索引、多字段、边索引、配置覆盖 | 已有 schema/角色/准备提交协议与构建壳，执行未实现 |
| NodeSearch / EdgeSearch | 多字段角色包装已有 trait 接线及明确未实现桩；现有单字段 Hash 仍用固有入口 |
| IndexedNodeMut / IndexedEdgeMut、观察者 | 尚未接入 |
| derive 字段键与 index 声明 | 新增可选 NodeProperties/EdgeProperties 设计入口，调用会明确编译报错；旧 Ext 保持 |
| 异步构建、发布、联合读取 | 保留协议草案，无后端实现，暂停扩展 |

方法的前提、失败状态与核心流程以源码壳为准；当前设计与取舍见 [design.md](../design/property-query/design.md)。

## 文件职责

~~~text
src/
├── lib.rs                    # 模块接线与公开重导出
├── collection.rs             # 索引真实容器、集合构建契约
├── collection_inner.rs       # 空集合、节点 Hash 构建
├── indexed.rs                # IndexedGraph 真实状态与同步操作契约
├── indexed_inner.rs          # 查询、局部维护、构造与重建实现
├── schema.rs                 # 字段槽、配置、候选与准备提交声明
├── model_sets.rs             # 节点/边角色构建壳，芯尚未实现
├── execution.rs              # 具体结构条件执行适配壳
├── sync_query.rs             # 通用 NodeSearch/EdgeSearch 接线壳
├── sync_edit.rs              # 多字段受控写入与级联清理壳
├── build_batch.rs            # 后续异步批次与进度类型
├── build_batch_inner.rs      # 批次只读进度访问
├── async_build.rs            # 后续增量构建会话协议
├── async_index.rs            # 后续异步检索/构建协议
├── build_metadata.rs         # 后续恢复及封存元数据
├── publication.rs            # 后续清单条件发布协议
└── read_session.rs           # 后续联合读会话协议
~~~

依赖方向为 graph-index → graph-core / graph-query / graph-storage，graph-storage 不反向依赖本包。芯只使用其他模块的壳或独立声明，不互相依赖芯。

## 检查

在工作区根执行：

~~~text
cargo test -p pi_graph_index
cargo check --workspace --all-targets
cargo fmt --all -- --check
cargo doc -p pi_graph_index --no-deps
~~~

同步行为由 3 个公开入口集成测试覆盖。tests/schema_contract.rs 仅编译检查泛型公共消费者的类型接线，不执行新路径、不计为行为测试。片段示例不代替真实测试；异步协议尚无行为验收。工作区仍有异步 Walker 桩的 5 组 dead_code 警告。此前全量回归遇到 graph-derive 的 double_derive 诊断快照差异，见设计文档的验证边界。
