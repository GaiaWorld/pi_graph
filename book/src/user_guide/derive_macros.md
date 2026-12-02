# 派生宏

按需添加 graph-derive = { package = "pi_graph_derive", path = "../pi_graph/graph-derive" }。NodeExt／EdgeExt 为枚举生成标签、判断、借用视图与投影能力；它们不创建索引。NodePorts 为端口图声明输入与输出及值类型。

```rust,noplayground
{{#include ../../../graph-derive/tests/guide_intro.rs:derive}}
```

异步查询没有单独的派生宏。同步 filter_node 和异步 async_filter_node 可用同一模型上的变体判断；投影不匹配跳过当前项。生成的可写引用需要后端已经提供相应写权限。
