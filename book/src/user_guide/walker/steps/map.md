# 读取并映射业务值（map）

## 用途与行为

值映射阶段退出图位置链；需要继续走图时改用 `map_context` 或 `read_node_context`。临时 Guard 的借用不能从回调逃逸，返回拥有型值。标准异步值流另有 `values_stream`、`try_values_stream` 和 `await_values_stream`。

## 图解

![节点位置：甲，经过借读取对象；生成字符串，得到值流：字符串「甲」](images/map.svg)

- 回调只临时借用权重，字符串由结果拥有。
- 输出是普通业务值，不再有可用于移动的图位置。

## 句法

```rust,noplayground
q.map_node(map)
q.map_edge(map)
q.values(map_item)
q.async_map_node(map, map_error)
q.async_map_edge(map, map_error)
q.await_values(async_map_item)
```

## 参数

- `map`：临时借元素，消费上下文并返回 `Result<V, _>`。
- `map_item`／`async_map_item`：消费完整 `Traverser`；后者返回业务 Future。
- `map_error`：转换后端执行错误。

## 返回值

同步 `map_node`／`map_edge` 返回可失败迭代器；异步返回可逐项推进或收集的值流。

## 示例

从甲的节点读取名称并收集为字符串列表。 使用[共享示例图与导入](../steps.md#示例约定)。

### 同步：map_node / map_edge / values / try_values

```rust,noplayground
{{#include ../../../../../graph-storage/tests/guide_walker_steps.rs:map_sync}}
```

### 异步：async_map_node / async_map_edge / async_values / await_values

```rust,noplayground
{{#include ../../../../../graph-storage/tests/guide_walker_steps.rs:map_async}}
```

## 常见使用场景

- 提取名字或构造 DTO。
- 批量读取关联对象并生成业务报告行。

## 最佳实践

- 要继续移动时先写上下文，最后再退出位置链。
- 不要从短期 Guard 返回引用，提取拥有型值。
