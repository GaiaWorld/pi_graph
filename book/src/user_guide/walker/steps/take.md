# 限制全流结果数（take）

## 用途与行为

整条结果流共用配额；与局部 `limit_per_anchor` 不同。零配额不读取上游，交付第 n 项即释放上游。挂起不消耗配额。

## 图解

![结果流：甲、乙、项目，经过总额度 n = 2，得到甲、乙；释放上游](images/take.svg)

- 两个结果共享一个总配额。
- 项目未被拉取；换一个锚点也不重置配额。

## 句法

```rust,noplayground
q.take(n)
q.async_take(n)
```

## 参数

- `n: usize`：整条查询成功交付的最大数量。

## 返回值

同位置查询；挂起不扣额度，错误不会当作成功项计数，首错结束。

## 示例

限定全图节点结果流只交付两项。 使用[共享示例图与导入](../steps.md#示例约定)。

### 同步：take

```rust,noplayground
{{#include ../../../../../graph-storage/tests/guide_walker_steps.rs:take_sync}}
```

### 异步：async_take

```rust,noplayground
{{#include ../../../../../graph-storage/tests/guide_walker_steps.rs:take_async}}
```

## 常见使用场景

- 预览搜索结果。
- 只对前 n 项启动后续读活动或业务检查。

## 最佳实践

- 想对每个锚点取 n 条时用局部配额。
- 要取最佳 n 项，先确认输入顺序。
