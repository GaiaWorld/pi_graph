# 哈希索引

当经常按用户名或编号做等值查找时，索引可以避免重复扫描。PropertyKey 指定如何从模型读取属性；修改索引字段时，让索引包装同时写图和维护索引。

1. 实现字段键的 PropertyKey；要做受控替换时再实现 PropertyReplace。
2. 单字段节点索引可以用 IndexedGraph<_, HashIndex<_, _>, IndexEnd>；多字段用 NodeIndexes／EdgeIndexes 和实现相应检索能力的集合。
3. 用 PropertyQueryExt::eq 构造等值条件；相同属性值可以命中多个身份，等值查询不承诺排序。

## 单字段哈希索引

以下示例中的 `Graph` 使用 `HashIndex<Username, SparseNodeId>`。`rename_matches` 先从索引查出全部目标，再通过 `set_node_property` 执行受控更新。

~~~rust,noplayground
{{#include ../../../../graph-index/tests/node_hash.rs:guide_hash}}
~~~

## 借用式异步等值查询

以下示例改用支持 `IndexedAsyncRead` 的多字段角色包装。它演示等值条件的异步入口；示例字段用有序集合实现，并非哈希表。

```rust,noplayground
{{#include ../../../../graph-index/tests/schema_runtime.rs:guide_hash}}
```

索引失效时条件搜索返回错误，不会无声回退扫描。异步查询并不意味着索引在后台构建或维护。
