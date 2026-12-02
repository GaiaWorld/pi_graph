# 输出调试结果（dbg）

## 用途与行为

惰性地向标准错误打印位置与上下文的 Debug 表示，不隐式加载权重。不要把敏感业务值放进将被打印的上下文；生产观测适合用 probe 自定义字段。

## 图解

![成功项：甲及上下文，经过向标准错误打印 Debug，得到原项继续交付](images/dbg.svg)

- 打印和交付发生在同一次推进。
- 不会为了打印主动读取节点或边权重。

## 句法

```rust,noplayground
q.debug_results()
q.async_debug_results()
```

## 参数

- 无额外参数；当前位置和上下文必须实现 `Debug`。

## 返回值

原样继续传递的查询；没有额外的结果或隐式读取。

## 示例

给单节点链加调试输出，再计数确认结果仍在。 使用[共享示例图与导入](../steps.md#示例约定)。

### 同步：debug_results

```rust,noplayground
{{#include ../../../../../graph-storage/tests/guide_walker_steps.rs:dbg_sync}}
```

### 异步：async_debug_results

```rust,noplayground
{{#include ../../../../../graph-storage/tests/guide_walker_steps.rs:dbg_async}}
```

## 常见使用场景

- 定位哪一跳把位置变成了边。
- 检查谓词前后的上下文形状。

## 最佳实践

- 线上结构化观测优先 `probe`。
- 上下文可能包含业务数据，打印前考虑脱敏。
