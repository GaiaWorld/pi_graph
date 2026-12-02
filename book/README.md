# 中文用户指南：构建与维护

从仓库根目录运行：

~~~sh
mdbook build book
mdbook serve book
~~~

HTML 输出位于 `target/pi-graph-book/index.html`。写作以 pi_graph 当前公开 API 为准；上游基线为 [graph-api 的目录源码](https://github.com/BrynCooke/graph-api/blob/31fd688528805093da57099012e290b407ff4e2b/graph-api-book/src/SUMMARY.md)，对应其中的完整用户指南。

## 覆盖与验收计划

1. 按上游用户指南组织：快速开始、模型、属性图及四个索引／搜索章节、派生宏、基本操作、图遍历及四个 Walker 分节。导航入口见 [SUMMARY.md](src/SUMMARY.md)。
2. 上游的 23 个步骤各有独立中文页；每页都应包含用途、带说明的图解、句法、参数、返回值、同步／异步示例、常见使用场景和最佳实践。没有直接对应的功能时给出 pi_graph 的做法，不介绍虚构接口。
3. 示例从 crate 中的 Rust 集成测试按锚点引用。新增或修改步骤时，同时更新目录与两种示例，然后执行：

~~~sh
cargo test -p pi_graph_storage --test guide_intro --test guide_walker_steps
cargo test -p pi_graph_derive --test guide_intro
cargo test -p pi_graph_index --test node_hash --test schema_runtime
mdbook build book
~~~

检查构建输出无预处理错误，生成的每个步骤都有一张可加载的图、完整栏目及同步／异步两段展开后的运行示例；句法片段不计入运行示例。另检查导航和本地链接可达。

## pi_graph 专题

[专题目录](src/user_guide/pi_graph_features.md)下有八章：端口图、图模板、规则地图、存储与编辑、图视图、图算法、扩展查询和索引实战。每章须有图解、句法、参数和返回、测试引用、异步边界、适用场景与最佳实践。涉及同步专用接口时，明确可在何处接入异步读取，而不提供虚构的异步入口。

~~~sh
cargo test --workspace --test guide_intro --test guide_views_and_queries --test port_graph_contract --test expansion --test grid_acceptance --test storage --test ordered_adjacency --test custom_storage --test async_sparse_walk --test node_hash --test schema_runtime
mdbook build book
~~~
