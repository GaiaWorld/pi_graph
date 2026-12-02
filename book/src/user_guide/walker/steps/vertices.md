# 节点搜索与枚举（vertices）

## 用途与行为

全图枚举包含孤立节点。条件由后端解释：Sparse 示例是权重谓词，IndexedGraph 可使用字段索引。不保证跨后端顺序。

## 图解

![节点表：甲、乙、项目，经过谓词：名字不是乙，得到节点流：甲、项目](images/vertices.svg)

- 输入是图中所有可见节点；孤立节点也参加。
- 条件只命中甲和项目，输出不会自动读取邻接。

## 句法

```rust,noplayground
graph.query().all_nodes()
graph.query().nodes_by_query(&condition)
view.query().async_all_nodes()
view.query().async_nodes_by_query(&condition)
```

## 参数

- `graph`／`view`：具有节点枚举或节点搜索能力的图。
- `condition`：由后端解释的条件；Sparse 用 `Fn(&N) -> bool`。

## 返回值

节点位置的惰性查询，初始上下文为 `()`。没有匹配时结果为空；搜索失败在推进时报告。

## 示例

分别验证条件命中数和全图节点数。 使用[共享示例图与导入](../steps.md#示例约定)。

### 同步：all_nodes / nodes_by_query

```rust,noplayground
{{#include ../../../../../graph-storage/tests/guide_walker_steps.rs:vertices_sync}}
```

### 异步：async_all_nodes / async_nodes_by_query

```rust,noplayground
{{#include ../../../../../graph-storage/tests/guide_walker_steps.rs:vertices_async}}
```

## 常见使用场景

- 从人员集合开始推荐查询。
- 扫描所有节点以找出孤立节点。

## 最佳实践

- 已知 ID 时用按 ID 起点，避免全图扫。
- 不要依赖不同后端的默认顺序。
