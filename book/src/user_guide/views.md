# 图视图与组合

视图改变读取角度，不重写底图。Subgraph 只暴露符合节点／边选择且双端点可见的结构；EdgeFiltered 保留节点集合；Reversed 交换方向；MapNodes 和 MapEdges 计算独立权重；MapIds 双向翻译身份。

## 图解：同一底图，不同可见性、方向和身份

![库→应用；隐藏内部测试；筛选 → 反向 → 翻译 ID；应用→库，仅公开元素](images/views.svg)

底图中库和内部测试都指向应用。先隐藏内部测试，再反向后，从应用只会看到库。最后一层 MapIds 让调用者使用新的身份类型。

## 句法

下列片段省略模型、导入和错误处理；可运行写法见后面的示例。

```rust,noplayground
graph.filter_nodes(predicate).reversed().map_ids(node_map, edge_map)
graph.subgraph_with_edges(node_selection, edge_selection)
graph.map_nodes(mapper)
view.async_map_edges(mapper)
```

## 参数

| 参数 | 含义 |
| --- | --- |
| predicate / selection | 应在遍历期间稳定；输入 ID 属于这一层看到的视图。 |
| node_map / edge_map | 在当前可见身份上稳定且可双向往返。 |
| mapper | 借用当前权重并计算独立值；不返回逃逸的临时借用。 |

## 返回值与错误

返回惰性读取适配器；能使用哪些查询方法取决于底层及每层实现。条件转发用 DirectionIndependent、SelectionIndependent、IdentityIndependent 表达相应语义前提，包装条件的外内顺序应和视图一致。映射值可做谓词扫描；不自动继承原属性索引。

## 示例

### 声明最小双向身份映射
示例用带标记的元组表示外部身份；真实应用可用可往返的业务 ID 表。
```rust,noplayground
{{#include ../../../graph-storage/tests/guide_views_and_queries.rs:view_id}}
```

### 同步组合
```rust,noplayground
{{#include ../../../graph-storage/tests/guide_views_and_queries.rs:view_sync}}
```

### 异步组合
```rust,noplayground
{{#include ../../../graph-storage/tests/guide_views_and_queries.rs:view_async}}
```

## 异步用法与边界

同步／异步读取能力按视图逐项提供；异步子图可分类报告候选或端点读取失败。如示例后端本来不可失败，可显式消去这两个不可达错误；真实远程后端应保留或转换原错误。

## 常见使用场景

隐藏内部节点、反向定位依赖、用公开 ID 暴露读取接口。

## 最佳实践

- 按读者的观察顺序组织视图，从内到外构造。
- 不要把筛选规律当存在性证明。
- 不把方向、选择、身份敏感的条件伪装成无关条件。
