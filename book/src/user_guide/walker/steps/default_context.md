# 初始化默认上下文（default_context）

## 用途与行为

普通起点默认带 `()`。需要自定义默认值时用 `map_context` 明确构造，而后仍保留图位置。也可用 `seed` / `async_seed` 提供已有完整项。

## 图解

![起点：甲；上下文 ()，经过明确构造 Vec::default()，得到位置甲；携带空列表](images/default_context.svg)

- 初始上下文为单位值。
- 每个输入项独立构造自己的默认列表。

## 句法

```rust,noplayground
q.map_context(|position, old| make_default(position, old))
q.async_map_context(|position, old| make_default(position, old))
```

## 参数

- 闭包借位置并消费旧上下文；返回新上下文。
- `Default::default()` 可用作构造逻辑，类型需能推断。

## 返回值

同位置、同错误类型的查询，但上下文替换成新的类型。

## 示例

为甲初始化一个空的字符串列表。 使用[共享示例图与导入](../steps.md#示例约定)。

### 同步：map_context

```rust,noplayground
{{#include ../../../../../graph-storage/tests/guide_walker_steps.rs:default_context_sync}}
```

### 异步：async_map_context

```rust,noplayground
{{#include ../../../../../graph-storage/tests/guide_walker_steps.rs:default_context_async}}
```

## 常见使用场景

- 初始化每条路径的累积器。
- 给每个起点分配独立的空列表。

## 最佳实践

- 要保留旧值时返回元组或使用 push。
- 不要为多个输入复用会意外串数据的可变容器。
