# 类型化端口图

普通图只说「A 连到 B」，端口图还说明「A 的哪个输出连到 B 的哪个输入」。同一节点的输入和输出可以使用相同编号；名称供展示，编号才是接线依据。

## 图解：节点之间连接的是指定端口

![数值源 A:0、B:0；按端口类型和容量校验；汇聚节点:0（数组）](images/port_graph.svg)

- **输出端口**允许分发到多个输入。
- **单值输入**最多一条入边；**数组输入**允许多个不同完整端点接入，由调用方读取边并解释数据。
- 从两个数值源到同一个数组输入是合法的；重复使用相同的两个完整端点，或把文本接到数值输入，都会失败。

## 句法

下列片段省略模型、导入和错误处理；可运行写法见后面的示例。

```rust,noplayground
PortGraph::try_from_graph(storage)
graph.connect(source, target, data)
graph.node_ports(node)
graph.in_port_edges(node, port)
graph.replace_node(node, replacement)
graph.disconnect(edge)
```

## 参数

| 参数 | 含义 |
| --- | --- |
| source / target | 两个 PortEndpoint，各自包含节点 ID 和端口编号；源查输出，目标查输入。 |
| data | 连接的业务属性；不会自动通过边传输值。 |
| replacement | 同一节点的新模型；已连接端口的编号、类型和模式须兼容。 |

## 返回值与错误

connect 成功返回边 ID；失败的类型化报告用 current_context() 区分类型不匹配、单值已占用和重复连接。node_ports 返回借用视图，释放后才可独占修改。重命名保持连接；删除正在使用的端口先断线，已经删除的编号不能重用。

## 示例

### 声明三个节点变体
```rust,noplayground
{{#include ../../../graph-derive/tests/guide_intro.rs:port_model}}
```

### 两个数值源接入同一个数组输入
```rust,noplayground
{{#include ../../../graph-derive/tests/guide_intro.rs:port_connect}}
```

### 修改端口名称与删除端口
下例沿用动态端口测试中的 Node、graph、from、to 与 target。它逐步验证重命名、在用端口拒绝删除和编号禁止重用。
```rust,noplayground
{{#include ../../../graph-storage/tests/port_graph_contract.rs:port_replace}}
```

## 异步用法与边界

端口定义、接线和结构编辑为同步接口。计算任务可以由应用异步执行；端口图负责结构，不负责调度和传值。

## 常见使用场景

节点编辑器的连线校验；数据流编辑器的单值／数组输入；在保留连接的情况下修改显示名称。

## 最佳实践

- 把端口编号当持久契约，把名称当展示属性。
- 先读端口再释放借用后编辑。
- 处理类型化错误，不靠匹配错误字符串。
