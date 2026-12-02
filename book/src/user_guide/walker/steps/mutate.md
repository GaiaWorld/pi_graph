# 先选取再写入（mutate）

## 用途与行为

读阶段先产出完整的拥有型目标；读错零写入。写入顺序执行，首错报告失败原目标、错误及未启动项，已成功的变更不回滚。异步显式完成选取后再构建可恢复批次。

## 图解

![读阶段：选中甲，经过结束读借用；执行写入，得到报告：1 次成功](images/mutate.svg)

- 先得到完整目标，才允许写入。
- 写失败时，报告区分失败项与尚未启动项。

## 句法

```rust,noplayground
select_and_write(&mut graph, select, apply)
write_batch(targets, apply)
let mut batch = async_write_batch(targets, async_apply);
batch.run().await
```

## 参数

- `select`：共享借用图，返回拥有型目标列表或选取错误。
- 同步 `apply` 借目标；异步 `async_apply` 消费目标，失败用 `WriteFailure` 归还它。

## 返回值

同步返回 `WriteReport`（一体化入口外层还有选取 `Result`）；异步 `run` 首次返回 `Some(report)`，以后 `None`。

## 示例

同步删除节点；异步用共享写入句柄模拟执行批次。 使用[共享示例图与导入](../steps.md#示例约定)。

### 同步：select_and_write / write_batch

```rust,noplayground
{{#include ../../../../../graph-storage/tests/guide_walker_steps.rs:mutate_sync}}
```

### 异步：async_write_batch

```rust,noplayground
{{#include ../../../../../graph-storage/tests/guide_walker_steps.rs:mutate_async}}
```

## 常见使用场景

- 先选出要删除的关联，再逐个删除。
- 经索引选取目标后更新索引字段。

## 最佳实践

- 不要把部分成功当事务回滚。
- 检查报告再决定是否重试；失败目标可能已部分生效。
