# 按 ID 开始（vertices_by_id）

## 用途与行为

按输入顺序访问现有身份，保留重复并跳过缺失。在后续步骤读取一个已交付但消失的元素，则属于一致性错误。

## 图解

![输入：甲、缺失 ID、甲，经过存在性检查，得到节点流：甲、甲](images/vertices_by_id.svg)

- 第一个甲通过检查；缺失项没有对应输出。
- 第二个甲仍作为独立结果交付。

## 句法

```rust,noplayground
graph.query().nodes_by_id(ids)
graph.query().edges_by_id(edge_ids)
view.query().async_nodes_by_id(ids)
view.query().async_edges_by_id(edge_ids)
```

## 参数

- `ids`／`edge_ids`：按期望顺序提供的身份集合。
- ID 应来自当前图和视图；不要用业务编号替代图身份。

## 返回值

节点或边位置的查询。缺失跳过，重复保留；异步存在性检查的失败会结束查询。

## 示例

重复起步后计数，再从已知边移动到目标。 使用[共享示例图与导入](../steps.md#示例约定)。

### 同步：nodes_by_id / edges_by_id

```rust,noplayground
{{#include ../../../../../graph-storage/tests/guide_walker_steps.rs:vertices_by_id_sync}}
```

### 异步：async_nodes_by_id / async_edges_by_id

```rust,noplayground
{{#include ../../../../../graph-storage/tests/guide_walker_steps.rs:vertices_by_id_async}}
```

## 常见使用场景

- 重放一组用户收藏 ID。
- 把外部检索返回的边 ID 作为下一跳起点。

## 最佳实践

- 想给缺失项占位时应自行保留输入与结果的对应关系。
- 不要假定存在性检查会缓存后续需要的端点。
