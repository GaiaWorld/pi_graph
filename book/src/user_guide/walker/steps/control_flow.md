# 控制结果与提前停止（control_flow）

## 用途与行为

四种决定是 `Keep`、`Skip`、`Stop`、`KeepAndStop`。同步判定可以就地更新上下文，await 判定拥有上下文并返回更新后的值。停止不会多读一项。

## 图解

![当前项：甲；后续：乙，经过决定：KeepAndStop，得到交付甲；释放余下查询](images/control_flow.svg)

- 回调先处理甲的上下文，再决定如何继续。
- 这里交付甲后停止，不拉取乙。

## 句法

```rust,noplayground
q.control_results(decide)
q.async_control_results(decide)
q.await_control_results(async_decide)
```

## 参数

- `decide`：接收 `(&position, &mut context)`；返回 `ResultControl`。
- `async_decide`：接收 `(view, &position, context)`，异步返回 `Result<(ResultControl, context), _>`；Future 不借临时位置。

## 返回值

同位置的查询；`Keep` 交付，`Skip` 丢弃继续，`Stop` 丢弃并停，`KeepAndStop` 交付后停。

## 示例

只交付一项并停止；异步示例使用拥有型判定。 使用[共享示例图与导入](../steps.md#示例约定)。

### 同步：control_results

```rust,noplayground
{{#include ../../../../../graph-storage/tests/guide_walker_steps.rs:control_flow_sync}}
```

### 异步：async_control_results / await_control_results

```rust,noplayground
{{#include ../../../../../graph-storage/tests/guide_walker_steps.rs:control_flow_async}}
```

## 常见使用场景

- 找到足够多的候选时停下。
- 等待外部判定后决定是否保留该项。

## 最佳实践

- 纯布尔选择用过滤即可。
- 异步 Future 如需位置，先复制 ID；取消单次等待不会撤销外部副作用。
