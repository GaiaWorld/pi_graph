# 运行子查询并回到父位置（detour）

## 用途与行为

每条子结果交付一次父位置，带回子结果上下文；无匹配则不交付父项。`flat_map` 返回子位置，`where_exists` 只筛父项。可嵌套，异步恢复同一子查询。

## 图解

![父位置：甲，经过子查询：甲→乙；带回乙 ID，得到外层仍在甲；上下文为乙 ID](images/detour.svg)

- 子链走到乙，外层位置仍是甲。
- 子流有两项则输出两个甲；为空时不输出甲。

## 句法

```rust,noplayground
q.detour(|view, parent| build(seed(view, parent)))
q.async_detour(|view, parent| build(async_seed(view, parent)))
```

## 参数

- `q` 是节点位置查询。
- 闭包借同一视图，消费完整父项并构造子查询；子项可以在节点或边位置。

## 返回值

父节点位置查询，每个子结果贡献其上下文；顺序和重复保留，子查询错误终止链。

## 示例

走到乙并携带乙的 ID，断言外层位置仍是甲。 使用[共享示例图与导入](../steps.md#示例约定)。

### 同步：detour

```rust,noplayground
{{#include ../../../../../graph-storage/tests/guide_walker_steps.rs:detour_sync}}
```

### 异步：async_detour

```rust,noplayground
{{#include ../../../../../graph-storage/tests/guide_walker_steps.rs:detour_async}}
```

### 进阶：异步嵌套子查询

外层查询甲认识的人，内层查询这些人创建的项目。内层带回「作者 ID、项目名」并恢复作者位置，外层再恢复到甲。

~~~rust,noplayground
{{#include ../../../../../graph-storage/tests/guide_walker_steps.rs:detour_nested}}
~~~

## 常见使用场景

- 查看关联项目但仍从作者继续遍历。
- 用嵌套子查询依次把项目带回作者和关注者。

## 最佳实践

- 只关心是否有匹配用 `where_exists`。
- 要输出子位置用 `flat_map`；异步构造子查询的闭包仍是同步的。
