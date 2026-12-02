# 扩展查询步骤

需要多跳判断或处理路径结果时，先决定保留什么位置。where_exists 仅按子流是否有结果筛父项；detour 逐子项回到父位置，带回子上下文；flat_map 直接输出子项；dedup_by 用业务键决定哪些记录算重复。

## 图解：同一子查询可以产出不同结果

![关注者 → 作者 → 项目；存在／回父／展开／去重；父记录或独立项目记录](images/query_extensions.svg)

案例中作者有两条平行边指向同一个项目。where_exists 只输出一次关注者，flat_map 输出两条项目记录，按项目 ID 去重后输出一条；detour 则可能输出两条关注者记录并各自带上项目。

## 句法

下列片段省略模型、导入和错误处理；可运行写法见后面的示例。

```rust,noplayground
where_exists(q, check)
where_not_exists(q, check)
flat_map(q, build)
dedup_by(q, key)
expand(q, max_hops, successors, decide)
q.project_node_context::<Projection, _, _, _>(map)
q.await_node_context(map, map_error)
```

## 参数

| 参数 | 含义 |
| --- | --- |
| check | 借固定视图，接收父项副本并打开同视图子查询；有第一项即可判定存在。父位置及上下文需支持 Clone。 |
| build / successors | 消费输入，建立同视图子查询；后继允许和父项拥有同类型的位置与上下文。 |
| key | 借位置与上下文构造可哈希键；第一次出现获保留。 |
| max_hops / decide | 跳数上限与产出／下降策略；从深度 0 开始。 |

## 返回值与错误

where_exists 和 where_not_exists 保留原项；flat_map 返回子位置；expand 先序展开，可独立决定是否交付与下降。投影不匹配会跳过；已交付 ID 读取不到是错误。错误映射只转换指定的执行错误，缺失错误仍是缺失错误。

## 示例

### 准备一张带平行边的小图
```rust,noplayground
{{#include ../../../graph-storage/tests/guide_views_and_queries.rs:branch_fixture}}
```

### 保留父项，或展开并去重子项
```rust,noplayground
{{#include ../../../graph-storage/tests/guide_views_and_queries.rs:branch_sync}}
```

### 异步展开并去重
```rust,noplayground
{{#include ../../../graph-storage/tests/guide_views_and_queries.rs:branch_async}}
```

### 限深展开并保留路径重复

根深度是 0。这里隐藏根的输出，但继续下降；第二层的两条平行边仍产生两条项目记录。

~~~rust,noplayground
{{#include ../../../graph-storage/tests/guide_views_and_queries.rs:branch_expand}}
~~~

## 异步用法与边界

用 async_where_exists、async_where_not_exists、async_flat_map、async_dedup_by、async_expand 组合相同语义。需要回调跨等待持有对象时用 await_node_context／await_edge_context；普通元素回调读取就绪后才执行。

## 常见使用场景

找至少创建过一个项目的人；拉平所有关联项目后只展示唯一项目；在有限深度内递归并剪掉不需要的分支。

## 最佳实践

- 只问是否存在时别收集整个子流。
- 显式设置最大深度；输出去重不等于递归剪枝。
- 要保留父位置同时携带每个子结果，改用 [detour](walker/steps/detour.md)。
