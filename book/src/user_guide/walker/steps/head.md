# 目标端点（head）

## 用途与行为

有向边 `甲 → 乙` 的 head 是乙。即使从乙沿入边找到这条边，目标仍是乙；反向视图会改变当前视图的端点。

## 图解

![边位置：甲→乙，经过读取目标端点，得到节点位置：乙](images/head.svg)

- 箭头指向乙。
- 即使从乙的入边找到这条边，目标仍是乙。

## 句法

```rust,noplayground
q.target()
q.async_target()
```

## 参数

- 无额外参数。
- `q` 必须是边位置查询，视图需能读取端点。

## 返回值

节点位置查询；上下文原样转移。已交付边没有端点时报告一致性错误。

## 示例

从固定边 ID 取目标，并验证为乙。 使用[共享示例图与导入](../steps.md#示例约定)。

### 同步：target

```rust,noplayground
{{#include ../../../../../graph-storage/tests/guide_walker_steps.rs:head_sync}}
```

### 异步：async_target

```rust,noplayground
{{#include ../../../../../graph-storage/tests/guide_walker_steps.rs:head_async}}
```

## 常见使用场景

- 沿出边进入关注对象。
- 从一条创建关系走到项目。

## 最佳实践

- 需要进入边另一端时先确认方向，不要将 `target` 理解为「相对当前锚点的另一端」。
