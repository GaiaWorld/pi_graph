# 属性图

pi_graph 把业务数据放在节点和边的权重中。查询时先限定候选范围，再使用谓词或索引。在已知一个锚点时，先走邻接再读权重，通常比扫描全图合适。

| 需求 | 对应章节 |
| --- | --- |
| 临时按属性筛选，不维护额外状态 | [无索引查询](property_graphs/no_index.md) |
| 经常按具体值查找 | [哈希索引](property_graphs/hash_index.md) |
| 按区间查找或排序 | [范围索引](property_graphs/range_index.md) |
| 查词、短语或相关度 | [全文检索](property_graphs/full_text_index.md) |

类型化查询条件能否使用索引，取决于后端对该字段实现的能力；IndexedAsyncRead 是现有内存索引图的借用式异步入口。
