# 从初值折叠（fold）

## 用途与行为

按顺序把完整结果移入累积函数。空流返回初值；首次错误停止。`await_fold` 可以在业务累积时异步读取，取消整个终结会丢弃部分累积。

## 图解

![流：甲、乙；初值 0，经过0 → 1 → 2，得到结果：2](images/fold.svg)

- 每处理一项就把旧累积值和该项移入闭包。
- 终值离开查询链，不再能接图步骤。

## 句法

```rust,noplayground
q.fold(initial, accumulate)
q.fold_async(initial, accumulate).await
q.await_fold(initial, async_accumulate).await
```

## 参数

- `initial`：空流时返回的初值。
- `accumulate`：接收累积值与完整查询项，返回新值。
- `async_accumulate`：还收到固定视图，返回 `Future<Output = Result<A, _>>`。

## 返回值

`Result<A, E>`。按上游顺序处理；首错或取消异步终结时放弃部分累积。

## 示例

用初值 0 对两个节点计数，再看异步终结写法。 使用[共享示例图与导入](../steps.md#示例约定)。

### 同步：fold

```rust,noplayground
{{#include ../../../../../graph-storage/tests/guide_walker_steps.rs:fold_sync}}
```

### 异步：fold_async / await_fold

```rust,noplayground
{{#include ../../../../../graph-storage/tests/guide_walker_steps.rs:fold_async}}
```

## 常见使用场景

- 汇总路径成本。
- 按类别累积计数或生成报表。

## 最佳实践

- 选对初值；验证空输入。
- 只数结果时用 `count`，无须自己写累加。
