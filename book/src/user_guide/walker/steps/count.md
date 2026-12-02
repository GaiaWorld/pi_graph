# 计数（count）

## 用途与行为

只数成功项，重复项分别计数。`CountError` 区分上游错误与 usize 溢出；不缓存完整结果。

## 图解

![结果流：甲、甲，经过成功结果逐项计数，得到结果：2](images/count.svg)

- 虽然是同一个节点 ID，也是两个结果。
- 计数不保存完整结果。

## 句法

```rust,noplayground
q.count()
q.count_async().await
```

## 参数

- 无额外参数；消耗查询。

## 返回值

`Result<usize, CountError<E>>`，区分上游错误和计数溢出；空流为 0。

## 示例

用重复 ID 验证计数的是结果数而非身份数。 使用[共享示例图与导入](../steps.md#示例约定)。

### 同步：count

```rust,noplayground
{{#include ../../../../../graph-storage/tests/guide_walker_steps.rs:count_sync}}
```

### 异步：count_async

```rust,noplayground
{{#include ../../../../../graph-storage/tests/guide_walker_steps.rs:count_async}}
```

## 常见使用场景

- 统计路径数或符合条件的边数。
- 对筛选比例做粗略检查。

## 最佳实践

- 唯一节点数要先去重。
- 只判断是否存在时用 `first`，避免把流读完。
