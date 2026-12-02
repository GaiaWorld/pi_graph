# 定义模型

节点和边分别有独立的权重类型。用一个结构体表示所有同类节点；当图同时有人员、项目等类别时，用枚举表示。不需要把属性改成字符串字典，也不用为普通读取实现 Clone。

```rust,noplayground
{{#include ../../../graph-storage/tests/guide_intro.rs:model}}
```

图返回的节点／边 ID 是后端身份。业务编号可以放进模型，但不等同于图 ID；不要混用不同图的 ID。用读取闭包借用业务数据，或把所需字段复制到拥有型结果中。异步读取也是这个边界：回调结束后临时 Guard 不能随查询项逃逸；需要在回调内保留读取对象跨 await 时，使用 await_node_context 或 await_edge_context。
