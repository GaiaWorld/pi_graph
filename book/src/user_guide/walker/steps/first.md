# 提取第一项（first）

## 用途与行为

消费查询，至多推进一次。返回 `Ok(None)` 表示空流，成功立即释放余下查询；无排序要求时“第一”取决于上游顺序。

## 图解

![结果流：乙、甲，经过消耗查询；拉一项，得到Some(乙)](images/first.svg)

- 第一项就绪后，后面的甲不会再被拉取。
- 空流返回 None，不需要提前全量收集。

## 句法

```rust,noplayground
q.first()
q.first_async().await
```

## 参数

- 无额外参数，消耗当前查询。

## 返回值

`Result<Option<Traverser<…>>, E>`；空为 `None`，首错原样返回。

## 示例

故意令乙位于输入首项，验证提取次序。 使用[共享示例图与导入](../steps.md#示例约定)。

### 同步：first

```rust,noplayground
{{#include ../../../../../graph-storage/tests/guide_walker_steps.rs:first_sync}}
```

### 异步：first_async

```rust,noplayground
{{#include ../../../../../graph-storage/tests/guide_walker_steps.rs:first_async}}
```

## 常见使用场景

- 判断是否至少有一条匹配边。
- 找一条见证路径即可。

## 最佳实践

- 需要保留查询进度时用 `next` 而非消费式 `first`。
- 若业务上的第一项必须有序，先明确排序规则。
