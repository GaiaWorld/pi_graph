# 附加上下文快照（push_context）

## 用途与行为

显式从元素读取并返回所需字段；新上下文是 `(旧值, 新值)`，不会默认复制模型。后续一对多分叉可能要求 Clone，可先提取小值或者使用 Arc。

## 图解

![位置甲；上下文 ()，经过读甲名字并创建快照，得到位置甲；上下文 ((), 甲)](images/push_context.svg)

- 节点位置保持不变。
- 快照是回调明确选取的值，不是模型整体克隆。

## 句法

```rust,noplayground
q.push_node_context(snapshot)
q.push_edge_context(snapshot)
q.async_push_node_context(snapshot, map_error)
q.async_push_edge_context(snapshot, map_error)
```

## 参数

- `snapshot` 借元素和旧上下文，返回 `Result<D, _>`。
- `map_error` 负责异步后端错误转换。

## 返回值

同位置查询，上下文类型从 `C` 变为 `(C, D)`，旧值移动而非复制。

## 示例

保存甲的名字，同时保留初始上下文。 使用[共享示例图与导入](../steps.md#示例约定)。

### 同步：push_node_context / push_edge_context

```rust,noplayground
{{#include ../../../../../graph-storage/tests/guide_walker_steps.rs:push_context_sync}}
```

### 异步：async_push_node_context / async_push_edge_context

```rust,noplayground
{{#include ../../../../../graph-storage/tests/guide_walker_steps.rs:push_context_async}}
```

## 常见使用场景

- 在后续读取项目时保留创建者名字。
- 把边标签加入路径上下文。

## 最佳实践

- 只提取后续需要的字段。
- 上下文层数过多时改用命名结构体或 `map_context`。
