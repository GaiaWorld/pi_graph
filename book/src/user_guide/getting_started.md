# 快速开始

## 安装

在工作区外开发时，可先使用本地源码依赖（按你自己的目录调整路径）：

```toml
[dependencies]
graph-core = { package = "pi_graph_core", path = "../pi_graph/graph-core" }
graph-storage = { package = "pi_graph_storage", path = "../pi_graph/graph-storage" }
graph-query = { package = "pi_graph_query", path = "../pi_graph/graph-query" }
```

这里的连字符是 Cargo 依赖名；Rust 中写作下划线。工作区内检验示例：

    cargo test -p pi_graph_storage --test guide_walker_steps

## 构建并查询

创建两个节点、一条有向边，再从源节点走到目标节点。

```rust,noplayground
{{#include ../../../graph-storage/tests/guide_intro.rs:basic}}
```

## 异步读取

SparseAsyncRead 借用内存图，演示与异步后端相同的查询接口。下面的 `await` 位于异步函数中，由应用选择执行器调用。

```rust,noplayground
{{#include ../../../graph-storage/tests/guide_intro.rs:basic_async}}
```

下一步：[定义业务模型](defining_a_model.md)，或直接查看[查询步骤](walker/steps.md)。
