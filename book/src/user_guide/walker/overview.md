# Walker 概览

## 两层接口

| 目标 | 接口 |
| --- | --- |
| 按条件起步、沿边移动并组合业务步骤 | graph_query 的 Traversal／AsyncTraversal |
| 从一个根出发按广度或深度访问可达节点 | graph_walk 的 Walker／AsyncWalker |

从 graph.query() 创建构建器（导入 QueryExt），也可直接用 query(&view)。构建器不读取图、更不会自动创建快照。起点可从身份列表、全图枚举、条件搜索或算法 Walker 接入。

## 结果和错误

每项是 Traverser { position, context }。位置区分节点和边，不能直接在边位置打开节点邻接：应先走 source 或 target。首次错误或耗尽后查询结束；执行错误与已交付元素缺失的一致性错误分别报告。

## 异步语义

AsyncTraversal::next 可以挂起，取消一次等待不会丢掉其所持的在途进度。丢弃整个查询会释放本地操作；消费式终结被取消时，不保留部分结果。查询可送到支持 Send 的执行环境，但视图及条件不必拥有静态生命周期。
