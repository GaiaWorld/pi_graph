# 保留一个结果或终结归约（reduce）

## 用途与行为

上游 Walker 的 reduce 选出一个原元素后仍能移动，对应 `select_by`。比较器返回 Greater 才替换，同分保留第一项。pi_graph 的 `reduce` 则用首项作初值并终结，空流返回 None。

## 图解

![候选流：甲、乙，经过比较原项；同分保留甲，得到选中甲 → 仍可沿边走](images/reduce.svg)

- 择优输出原项而不是新值。
- 若要把甲乙合并成新结果，使用终结式 reduce。

## 句法

```rust,noplayground
q.select_by(compare)
q.async_select_by(compare)
q.reduce(merge)
q.reduce_async(merge).await
```

## 参数

- `compare`：借用候选项及当前最佳项，返回 `Ordering`，仅 `Greater` 替换。
- `merge`：消费两个完整项，返回合并后的项。

## 返回值

`select_by` 返回至多一项的查询，正常耗尽才交付；`reduce` 返回 `Result<Option<Traverser<…>>, E>` 并结束链。

## 示例

选择一项后继续走边，并对照终结式归约。 使用[共享示例图与导入](../steps.md#示例约定)。

### 同步：select_by / reduce

```rust,noplayground
{{#include ../../../../../graph-storage/tests/guide_walker_steps.rs:reduce_sync}}
```

### 异步：async_select_by / reduce_async

```rust,noplayground
{{#include ../../../../../graph-storage/tests/guide_walker_steps.rs:reduce_async}}
```

## 常见使用场景

- 找到评分最高的节点后，只遍历其关系。
- 把无初值的结果流归约成一个业务结果。

## 最佳实践

- 候选流必须可耗尽；否则先限量。
- 需要求和的明确初值时改用 `fold`。
