# 观察结果（probe）

## 用途与行为

只观察实际拉到的成功结果，随后原样交付；错误或耗尽不触发回调。`async_probe` 使用普通闭包，`await_probe` 可等待业务操作，取消单次推进后不会重调回调。

## 图解

![成功项：甲；后续未读，经过观察甲，不改内容，得到原项：甲](images/probe.svg)

- 回调发生在成功项交付之前。
- 未拉取的项和错误项都不会触发观察回调。

## 句法

```rust,noplayground
q.probe(inspect)
q.async_probe(inspect)
q.await_probe(async_inspect)
```

## 参数

- `inspect`：只读借用位置和上下文。
- `async_inspect` 还借固定视图，构造返回 `Result<(), E>` 的 Future。

## 返回值

保持原类型与原值的查询。await 观察失败会终止；取消单次推进后恢复同一次观察。

## 示例

用 take 控制观察次数，并演示异步节点检查。 使用[共享示例图与导入](../steps.md#示例约定)。

### 同步：probe

```rust,noplayground
{{#include ../../../../../graph-storage/tests/guide_walker_steps.rs:probe_sync}}
```

### 异步：async_probe / await_probe

```rust,noplayground
{{#include ../../../../../graph-storage/tests/guide_walker_steps.rs:probe_async}}
```

## 常见使用场景

- 计量真正处理了多少记录。
- 调试某个步骤的输入，或对成功项做异步验证。

## 最佳实践

- 把有副作用的观察放到最接近希望测量的阶段。
- 限制日志量；不要让一次观察无意重复读取大量属性。
