# 上下文系统

位置说明「当前在哪」，上下文说明「到这里时携带什么」。例如，到达项目时可以同时携带创建者 ID 和项目名，而不必把它们写回图。

1. 起点默认是 ()；用 [map_context](steps/default_context.md) 建立显式业务上下文。
2. 用 [push_context](steps/push_context.md) 把新值与旧值组成元组，或用 [mutate_context](steps/mutate_context.md) 修改可变状态。
3. 单项移动转移上下文；会分叉的步骤可能要求 Clone。如果上下文很大，可放在 Arc 中共享或先提取小快照。
4. 子查询可用 [detour](steps/detour.md) 回到父位置，让外层携带子结果的上下文继续执行。

异步普通元素回调只在读取就绪后执行；真正要在业务处理中 await 时选择 await_node_context、await_control_results、await_values 等拥有型接口。
