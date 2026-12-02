# 收集查询结果（collect）

## 用途与行为

普通收集返回 Vec；泛型收集直接写入 `Default + Extend` 集合，异步集合还要求 Send。集合决定是否去重；失败丢弃部分集合。

## 图解

![结果：甲、甲，经过逐项加入 VecDeque，得到集合：甲、甲](images/collect.svg)

- 每次把一个完整结果放进目标集合。
- 查询不自动去重，最终次序和去重由集合规则决定。

## 句法

```rust,noplayground
q.collect()
q.collect_into::<Collection>()
q.collect_async().await
q.collect_into_async::<Collection>().await
```

## 参数

- `Collection`：`Default + Extend<Traverser<…>>`；异步还要求 `Send`。
- 默认收集无需参数，输出 `Vec`。

## 返回值

返回 `Result<集合, E>`；错误时释放部分集合，取消异步终结也不交付部分结果。

## 示例

将两个相同节点结果放入 VecDeque，验证重复保留。 使用[共享示例图与导入](../steps.md#示例约定)。

### 同步：collect / collect_into

```rust,noplayground
{{#include ../../../../../graph-storage/tests/guide_walker_steps.rs:collect_sync}}
```

### 异步：collect_async / collect_into_async

```rust,noplayground
{{#include ../../../../../graph-storage/tests/guide_walker_steps.rs:collect_async}}
```

## 常见使用场景

- 准备可重复访问的展示列表。
- 收集拥有型目标后结束读借用，进入写阶段。

## 最佳实践

- 对可能很大的结果优先流式消费。
- 只需要 ID 或业务字段时先映射，再收集。
