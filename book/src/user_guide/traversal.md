# 图遍历

## 概览

查询由起点、移动和消费步骤拼成。比如「从甲出发 → 找甲认识的人 → 找他们创建的项目」。链保存当前结果的位置和上下文，等消费时才读取。

```text
甲 ──认识──▶ 乙 ──创建──▶ 项目
```

## 遍历顺序

链式查询按步骤和后端邻接顺序交付结果，可保留平行边和重复路径。它没有默认 DFS，也不会隐式去重。需要按宽度或深度访问可达节点时，显式选择 Bfs／Dfs 或 AsyncBfs／AsyncDfs，再以 walk／async_walk 接到查询链。

## 两跳查询

```rust,noplayground
{{#include ../../../graph-storage/tests/guide_intro.rs:walk}}
```

## 异步两跳查询

```rust,noplayground
{{#include ../../../graph-storage/tests/guide_intro.rs:walk_async}}
```

下一步：[Walker 概览](walker/overview.md) · [全部 Walker 步骤](walker/steps.md) · [上下文系统](walker/context_system.md) · [最佳实践](walker/best_practices.md)。
