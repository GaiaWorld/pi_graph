# 图算法

BFS 按层扩展，DFS 沿一个分支深入；它们以节点身份避免环和重复访问。拓扑排序处理整个有向图，要求没有环；如果边从依赖指向使用者，结果就是一种可用的构建顺序。

## 图解：按层、按分支或按依赖顺序

![根节点与邻接；BFS／DFS；拓扑排序；可达节点或拓扑顺序](images/algorithms.svg)

同一可达图上，BFS 优先交付邻层，DFS 可能先交付叶子。拓扑顺序不等同于某个起点的访问顺序；多个有效答案时，不依赖唯一排列。

## 句法

下列片段省略模型、导入和错误处理；可运行写法见后面的示例。

```rust,noplayground
bfs(&graph, start)
dfs(&graph, start)
toposort(&graph)
toposort_with_workspace(&graph, &mut workspace)
async_walk(AsyncBfs::new(&view, start))
async_walk(AsyncDfs::new(&view, start))
```

## 参数

| 参数 | 含义 |
| --- | --- |
| graph / view | 实现算法所需的邻接及必要图能力。 |
| start | 遍历根；排序不需要单一根。 |
| workspace | TopoWorkspace 复用临时工作内存，可用于后续其他图。 |

## 返回值与错误

bfs／dfs 返回可达节点列表；使用 Walker 则可逐项推进。toposort 返回节点顺序或 CycleError；remaining 包括因环无法排出的下游节点，不代表每个节点都在环上。

## 示例

### 同一张图的访问顺序
这里的 Storage 是测试中的简易自定义后端，参数是 (源, 目标, 权重) 列表。
```rust,noplayground
{{#include ../../../graph-algo/tests/custom_storage.rs:algo_orders}}
```

### 拓扑排序与环
```rust,noplayground
{{#include ../../../graph-algo/tests/custom_storage.rs:algo_topo}}
```

### 异步 BFS／DFS 接入查询
```rust,noplayground
{{#include ../../../graph-storage/tests/async_sparse_walk.rs:algo_async}}
```

## 异步用法与边界

AsyncBfs 和 AsyncDfs 支持异步出邻接，并可通过 async_walk 接入链式查询。拓扑排序目前是同步接口。

## 常见使用场景

查找可达模块、按深度探索一条关系链、安排构建或执行顺序。

## 最佳实践

- 先统一边方向语义，再用排序结果安排执行。
- 只需要前几项时使用算法 Walker 而非一次性列表。
- 要保留每条路径或平行边产生的重复结果，选择链式查询而不是以节点去重的 BFS／DFS。
