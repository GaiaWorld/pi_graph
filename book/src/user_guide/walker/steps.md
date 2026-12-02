# Walker 步骤

## 起点与移动

[节点搜索](steps/vertices.md) · [按 ID 开始](steps/vertices_by_id.md) · [沿边移动](steps/edges.md) · [目标端点](steps/head.md) · [源端点](steps/tail.md) · [子查询](steps/detour.md)

## 筛选、限量和控制

[过滤](steps/filter.md) · [提前停止](steps/control_flow.md) · [整流限量](steps/take.md) · [第一项](steps/first.md)

## 上下文与业务值

[值映射](steps/map.md) · [附加快照](steps/push_context.md) · [默认上下文](steps/default_context.md) · [修改上下文](steps/mutate_context.md)

## 消费、观察、写入与类型管理

[折叠](steps/fold.md) · [归约与择优](steps/reduce.md) · [收集](steps/collect.md) · [计数](steps/count.md) · [Iterator 与 Stream](steps/into_iter.md) · [观察](steps/probe.md) · [写入](steps/mutate.md) · [类型擦除](steps/boxed.md) · [调试输出](steps/dbg.md)

## 示例约定

逐页例子使用下面的图。g 是 SparseGraph，v 是借用它的 SparseAsyncRead；a、b 是甲、乙的节点 ID，ab 为甲到乙的边 ID。异步代码在异步函数体内执行。测试中的 `ready` 辅助函数只轮询一次，适用于立即就绪的内存后端，不适用于远程 I/O。用于实际应用时请正常 `.await` 或使用执行器。步骤片段配合下方导入和 `let (g, a, b, ab) = fixture()` 使用；异步片段另外创建 `let v = SparseAsyncRead::new(&g)`。

```rust,noplayground
{{#include ../../../../graph-storage/tests/guide_walker_steps.rs:imports}}

{{#include ../../../../graph-storage/tests/guide_walker_steps.rs:fixture}}
```

示例与 Rust 集成测试共用同一份代码，运行 cargo test -p pi_graph_storage --test guide_walker_steps 可检查全部步骤。
