# 存储选型、身份与图编辑

SparseGraph 适合经常增删和持有身份的普通有向图；槽位可复用，代际键会区分旧元素。DenseGraph 适合连续布局；删除会交换压紧，移位项目的旧 ID 不再有效。两种后端都支持平行边和自环，删除节点会清理关联边。

## 图解：用身份访问元素，不把槽位当身份

![插入并得到 ID；删除／压紧／重排；按后端规则重新读取](images/storage.svg)

Sparse 复用槽位时返回新身份；Dense 删除中间元素时，把末尾元素移到空出的槽位。出边重排只改变逻辑顺序，不新增连接或改变边的端点。

## 句法

下列片段省略模型、导入和错误处理；可运行写法见后面的示例。

```rust,noplayground
graph.insert_node(value)
graph.remove_node(id)
graph.reorder_out_edges(node, order)
graph.snapshot()
graph.edit_batch(edits)
graph.edit_batch_atomic(edits)
```

## 参数

| 参数 | 含义 |
| --- | --- |
| id / node | 当前图身份；一个数值槽位不等同于某次插入的身份。 |
| order | 实际现有出边的完整排列，边身份不能重复。 |
| edits | 有序拓扑编辑列表；批内身份规则见后端契约。 |

## 返回值与错误

snapshot 返回后端只读视图；GraphSnapshot::DATA_STABLE 决定是否同时承诺业务数据固定，不要从拓扑一致推断属性快照。edit_batch 可报告部分执行；edit_batch_atomic 是独立能力，两者不要混用。

## 示例

### 对照 Sparse 代际与 Dense 压紧
```rust,noplayground
{{#include ../../../graph-storage/tests/storage.rs:storage_identity}}
```

### 检查快照能力和原子批失败
以下片段中的 G 是相应测试的后端类型；a、b 为现有节点。删除 a 后尝试再用 a 新建边会失败，原子路径维持原图。
```rust,noplayground
{{#include ../../../graph-storage/tests/storage.rs:storage_batch}}
```

### 重排一组现有出边

下面的 e0 至 e3 是 a 当前的四条出边，其中含有平行边。传入完整排列；返回 true 表示顺序实际改变。

~~~rust,noplayground
{{#include ../../../graph-storage/tests/ordered_adjacency.rs:storage_reorder}}
~~~

## 异步用法与边界

可用 SparseAsyncRead 借用 SparseGraph 做异步读。上述拓扑修改是同步入口；异步业务写入可使用 [AsyncWriteBatch](walker/steps/mutate.md) 并自行提供写入回调。

## 常见使用场景

频繁编辑的依赖图、读多写少的紧凑图、需要检查批量修改失败的编辑器。

## 最佳实践

- 跨编辑保存业务 ID 到当前图 ID 的映射。
- 需要重复产出固定顺序时，显式指定出边顺序而非依赖偶然插入顺序。
- 先验证后端的原子性契约再选择批量入口。
