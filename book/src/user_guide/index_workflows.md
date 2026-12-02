# 属性索引实战

索引与查询分两层：PropertyKey 描述如何从业务模型借出字段，索引后端决定能不能加速该条件。需要更新字段时实现 PropertyReplace，并让 IndexedGraph 的受控写入维护索引，别绕开已有包装直接改权重。

## 图解：从字段键到可维护的查询

![权重字段与候选域；索引条件＋受控更新；命中身份与一致索引](images/index_workflows.svg)

读阶段用条件得到候选身份。写阶段修改某字段后，索引旧键移除该身份、新键加入该身份。若提交中断导致索引标记失效，查询拒绝继续；全量重建后才能恢复。

## 句法

下列片段省略模型、导入和错误处理；可运行写法见后面的示例。

```rust,noplayground
let condition = key.eq(value).and(other.range(lower, upper));
let ordered = condition.ordered(key, SortDirection::Ascending);
NodeSearch::search_nodes(&graph, &ordered)
graph.set_node_property(id, key, new_value)
graph.set_edge_property(edge, edge_key, new_value)
graph.rebuild_indexes()
IndexedAsyncRead::new(&graph)
```

## 参数

| 参数 | 含义 |
| --- | --- |
| key / other / edge_key | 对应节点或边模型的字段键，扩展方法来自 PropertyQueryExt / PredicateExt。 |
| lower / upper | Bound 指定闭、开或无界范围。 |
| id / edge | 完整图身份；平行边不能用端点对代替边 ID。 |

## 返回值与错误

同步搜索返回可失败的匹配迭代器，异步索引视图交付游标。配置、模型和集合实现决定可执行的索引操作。Invalid 不会悄悄退回扫描；普通拓扑读取并不要求索引 Ready。排序时，同键顺序仅以该索引协议及后端契约为准。

## 示例

### 定义可查询、可替换的字段键

这里用 Option<i32> 演示可缺失的分数字段：read 返回 None 时表示该字段不存在；replace 必须原样归还无法写入的值。具体索引集合如何按等值、范围和顺序提供候选，见同一测试的 Scores 实现。

~~~rust,noplayground
{{#include ../../../graph-index/tests/schema_runtime.rs:index_field_key}}
~~~

### 更新节点分数和边分数
以下测试用 Score 表示字段键，Graph 使用 NodeIndexes／EdgeIndexes。更新后可用同一个索引条件启动同步或异步查询。
```rust,noplayground
{{#include ../../../graph-index/tests/schema_runtime.rs:index_update}}
```
```rust,noplayground
{{#include ../../../graph-index/tests/schema_runtime.rs:guide_hash}}
```

### 组合边条件并排序
```rust,noplayground
{{#include ../../../graph-index/tests/schema_runtime.rs:guide_range}}
```

### 单字段哈希：选出所有旧键，再批量更新
```rust,noplayground
{{#include ../../../graph-index/tests/node_hash.rs:guide_hash}}
```

### 索引失效后显式重建
测试用故意中断的字段更新模拟 Invalid，分别检查拒绝搜索和重建后的新键命中；应用通常通过监控或错误报告发现失效。
```rust,noplayground
{{#include ../../../graph-index/tests/node_hash.rs:index_rebuild}}
```

## 异步用法与边界

IndexedAsyncRead 借用现有索引图，提供只读异步接口。它不是后台索引构建、发布或事务系统；是否能支持特定查询取决于底层。

## 常见使用场景

按状态和范围组合筛选；在固定锚点找符合条件的边；批量改名后验证索引仍准确。

## 最佳实践

- 先用 [哈希](property_graphs/hash_index.md) 或 [范围](property_graphs/range_index.md) 章节选对索引。
- 用普通谓词验证结果本身，再用基准验证索引收益。
- 遇到 Invalid 先确认失败写入状态，不把索引重建等同于回滚。
