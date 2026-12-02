# 基本操作

## 选择存储

从通用有向 SparseGraph 开始。需要密集存储可考虑 DenseGraph，不应假定交换删除后的槽位和 Sparse 代际 ID 有相同语义。GridGraph 用于规则网格；PortGraph 在节点之间连接有类型的端口。

## 插入、读取与删除

```rust,noplayground
{{#include ../../../graph-storage/tests/guide_intro.rs:edit}}
```

## 异步读取

```rust,noplayground
{{#include ../../../graph-storage/tests/guide_intro.rs:edit_async}}
```

通过能力 trait 访问：例如 GraphInsert、NodeAccess、EdgeEndpoints、GraphRemove。Sparse 删除节点会移除相连的边。异步读取用 AsyncNodeAccess／AsyncEdgeAccess 等 trait；图的写入参见[先选取再写入](walker/steps/mutate.md)。
