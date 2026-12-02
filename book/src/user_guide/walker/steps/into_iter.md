# 接入标准迭代器与 Stream（into_iter）

## 用途与行为

同步实现 Rust Iterator，异步实现 futures-core Stream。每项为 `Result<Traverser<…>, …>`；首错交付一次，随后耗尽。标准 Stream 保留在途推进，可通过 futures-util 的 StreamExt 接入执行器。

## 图解

![查询：甲、乙，经过包装成 Iterator / Stream，得到标准消费者按需取结果](images/into_iter.svg)

- 转换本身不推进原查询。
- 标准消费者逐项收到 Result，首次错误后耗尽。

## 句法

```rust,noplayground
q.into_iter()
q.into_stream()
```

## 参数

- 无额外参数；转移查询所有权。
- 标准异步接口来自 `futures_core::Stream`。

## 返回值

同步 `Iterator` 或异步 `Stream`，项为 `Result<Traverser<…>, E>`；停止消费并丢弃包装会释放查询。

## 示例

同步用标准收集，异步用 `poll_fn` 取得首项。 使用[共享示例图与导入](../steps.md#示例约定)。

### 同步：into_iter

```rust,noplayground
{{#include ../../../../../graph-storage/tests/guide_walker_steps.rs:into_iter_sync}}
```

### 异步：into_stream

```rust,noplayground
{{#include ../../../../../graph-storage/tests/guide_walker_steps.rs:into_iter_async}}
```

## 常见使用场景

- 用标准迭代器适配器处理结果。
- 把查询输出接入异步流处理服务。

## 最佳实践

- 同步用 `collect::<Result<Vec<_>, _>>()` 传播错误。
- 已转换为标准接口后若仍需图移动，应把这些步骤放在转换前。
