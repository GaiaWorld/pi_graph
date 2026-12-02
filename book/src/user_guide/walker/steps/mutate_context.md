# 修改当前上下文（mutate_context）

## 用途与行为

闭包借元素及可变上下文，位置保持不变；这里修改的是查询上下文而非图。异步版本等待读取，普通修改闭包仍同步。

## 图解

![甲携带空字符串，经过读取名字并追加，得到甲携带字符串「甲」](images/mutate_context.svg)

- 变化发生在当前项所拥有的字符串。
- 图节点的权重和位置都不改变。

## 句法

```rust,noplayground
q.mutate_node_context(edit)
q.mutate_edge_context(edit)
q.async_mutate_node_context(edit, map_error)
q.async_mutate_edge_context(edit, map_error)
```

## 参数

- `edit` 借当前元素和 `&mut context`，返回 `Result<(), _>`。
- `map_error` 转换后端的执行错误。

## 返回值

同位置、同上下文类型；返回错误时停止，不交付当前项。

## 示例

把甲的名字追加到当前业务字符串。 使用[共享示例图与导入](../steps.md#示例约定)。

### 同步：mutate_node_context / mutate_edge_context

```rust,noplayground
{{#include ../../../../../graph-storage/tests/guide_walker_steps.rs:mutate_context_sync}}
```

### 异步：async_mutate_node_context / async_mutate_edge_context

```rust,noplayground
{{#include ../../../../../graph-storage/tests/guide_walker_steps.rs:mutate_context_async}}
```

## 常见使用场景

- 累积路径描述。
- 就地更新路径成本与统计字段。

## 最佳实践

- 只修改上下文时也可按位置使用 `map_context`。
- 需要修改图时使用独立写入步骤。
