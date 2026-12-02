# 无索引查询

对 SparseGraph 使用 nodes_by_query／edges_by_query：条件是借用权重的 Rust 谓词。它们分别枚举全图节点或边。若已知起点，用 edges(direction, &predicate) 仅检查该节点的邻接。不要把扫描当成索引查询。

```rust,noplayground
{{#include ../../../../graph-storage/tests/guide_intro.rs:scan}}
```

异步用 SparseAsyncRead 加 async_nodes_by_query、async_edges_by_query 或 async_edges；条件是同步谓词，后端读取才可能挂起。见[节点搜索](../walker/steps/vertices.md)和[邻接搜索](../walker/steps/edges.md)。
