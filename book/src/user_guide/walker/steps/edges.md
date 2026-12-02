# 沿边移动（edges）

## 用途与行为

从节点位置打开局部邻接；`Both` 同一锚点的自环只交付一次，平行边各算一条。`limit_per_anchor` 对每个输入项重新计数，匹配后、下游过滤前计入，不探读下一条。单独从全图边开始可用 `all_edges` / `edges_by_query` 和对应异步方法。

## 图解

![节点位置：甲，经过打开出边并应用条件，得到边位置：甲→乙](images/edges.svg)

- 输入位置是甲，方向相对甲解释。
- 输出是「甲认识乙」这条边；要到乙，再走 target。

## 句法

```rust,noplayground
q.out_edges()
q.in_edges()
q.edges(direction, &condition).limit_per_anchor(n)
q.async_out_edges()
q.async_in_edges()
q.async_edges(direction, &condition).limit_per_anchor(n)
```

## 参数

- `direction`：`Outgoing`、`Incoming` 或 `Both`。
- `condition`：当前后端支持的边条件；`n` 是每个输入记录的局部配额。

## 返回值

边位置查询，保留上游上下文。一个输入分叉时需要可克隆上下文；`Both` 只交付一次同一个自环。

## 示例

从甲找至多一条「认识」出边，并验证完整边 ID。 使用[共享示例图与导入](../steps.md#示例约定)。

### 同步：out_edges / in_edges / edges

```rust,noplayground
{{#include ../../../../../graph-storage/tests/guide_walker_steps.rs:edges_sync}}
```

### 异步：async_out_edges / async_in_edges / async_edges

```rust,noplayground
{{#include ../../../../../graph-storage/tests/guide_walker_steps.rs:edges_async}}
```

### 回溯入边

从乙打开「认识」入边，再用源端点回到甲：

~~~rust,noplayground
{{#include ../../../../../graph-storage/tests/guide_walker_steps.rs:edges_incoming}}
~~~

方向只决定枚举哪些边；它不改变边的源和目标。

## 常见使用场景

- 沿指定类型的关系做两跳查询。
- 在高出度节点只取前几条匹配边。

## 最佳实践

- 知道方向时就指定方向。
- 候选配额用 `limit_per_anchor`，总结果配额用 `take`。
