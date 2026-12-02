# 过滤当前项（filter）

## 用途与行为

`filter_results` 只看位置和上下文；元素过滤加载节点或边，闭包返回 `Result<bool, _>`。过滤当前项不等于剪枝或停止。异步普通谓词不跨 await。

## 图解

![节点流：甲、乙、项目，经过谓词：名字等于乙，得到节点流：乙](images/filter.svg)

- 每项被独立判定。
- 过滤掉甲和项目不会结束上游，也不会修改图。

## 句法

```rust,noplayground
q.filter_results(predicate)
q.filter_node(predicate)
q.filter_edge(predicate)
q.async_filter_results(predicate)
q.async_filter_node(predicate, map_error)
q.async_filter_edge(predicate, map_error)
```

## 参数

- 结果谓词借位置和上下文；元素谓词借节点／边和上下文，返回 `Result<bool, _>`。
- `map_error` 把异步后端执行错误转换为查询链的执行错误类型。

## 返回值

惰性查询，保留通过的原项，保持原顺序及重复；第一个读取或谓词错误终止查询。

## 示例

从 Sparse 节点中只保留乙。 使用[共享示例图与导入](../steps.md#示例约定)。

### 同步：filter_results / filter_node / filter_edge

```rust,noplayground
{{#include ../../../../../graph-storage/tests/guide_walker_steps.rs:filter_sync}}
```

### 异步：async_filter_results / async_filter_node / async_filter_edge

```rust,noplayground
{{#include ../../../../../graph-storage/tests/guide_walker_steps.rs:filter_async}}
```

## 常见使用场景

- 从所有节点中保留某类业务对象。
- 根据已提取的上下文筛选，而不再次读取属性。

## 最佳实践

- 不用元素属性时选 `filter_results`。
- 需停止读流时用 `control_results`，需剪枝时在递归扩展上决定。
