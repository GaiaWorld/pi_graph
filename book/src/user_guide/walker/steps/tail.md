# 源端点（tail）

## 用途与行为

有向边 `甲 → 乙` 的 tail 是甲。端点步骤保留上下文；已交付边无法读取端点时是错误。

## 图解

![边位置：甲→乙，经过读取源端点，得到节点位置：甲](images/tail.svg)

- 箭头从甲出发。
- 对乙打开入边后接本步骤，就能回溯到甲。

## 句法

```rust,noplayground
q.source()
q.async_source()
```

## 参数

- 无额外参数。
- `q` 必须是边位置查询，视图需能读取端点。

## 返回值

节点位置查询；保持上下文和输入计数。找不到已交付边的端点时终止并报错。

## 示例

从固定边 ID 回溯到甲。 使用[共享示例图与导入](../steps.md#示例约定)。

### 同步：source

```rust,noplayground
{{#include ../../../../../graph-storage/tests/guide_walker_steps.rs:tail_sync}}
```

### 异步：async_source

```rust,noplayground
{{#include ../../../../../graph-storage/tests/guide_walker_steps.rs:tail_async}}
```

## 常见使用场景

- 从项目沿创建入边找作者。
- 从被依赖者回溯到依赖它的模块。

## 最佳实践

- 反向视图中的源端点遵循该视图，不要混用原图端点。
