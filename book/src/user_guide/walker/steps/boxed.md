# 擦除查询的具体类型（boxed）

## 用途与行为

隐藏长泛型链或统一分支类型，仍保留固定视图、位置、上下文与错误类型，因而可继续遍历。异步版本依旧保留 Pending 的推进语义。

## 图解

![查询链：已知具体类型，经过擦除具体步骤类型，得到同视图、同位置的查询](images/boxed.svg)

- 擦除隐藏的是嵌套的 Rust 类型。
- 结果和可用的后续移动不变。

## 句法

```rust,noplayground
q.boxed()
q.boxed_async()
```

## 参数

- 无额外参数；消耗原查询。
- 要统一分支，视图、位置、上下文和错误类型仍须相容。

## 返回值

`BoxedTraversal` 或 `BoxedAsyncTraversal`；继续实现对应遍历协议。

## 示例

擦除节点查询后仍能沿出边走到乙。 使用[共享示例图与导入](../steps.md#示例约定)。

### 同步：boxed

```rust,noplayground
{{#include ../../../../../graph-storage/tests/guide_walker_steps.rs:boxed_sync}}
```

### 异步：boxed_async

```rust,noplayground
{{#include ../../../../../graph-storage/tests/guide_walker_steps.rs:boxed_async}}
```

## 常见使用场景

- 根据配置选择不同但产出相同的查询链。
- 在模块边界控制复杂的泛型类型。

## 最佳实践

- 先确认不是简单泛型函数就能解决。
- 擦除带来间接调用，热路径应按实际负载评估。
