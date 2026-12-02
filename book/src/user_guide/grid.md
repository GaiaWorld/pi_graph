# 规则地图

GridGraph 适用于拓扑已知的规则地图。用 Square4 表示四方向方格，Square8 加入对角邻接，Hex6 使用六边形轴坐标。地形写入格子权重，通行代价可写入边权；路障和穿角策略由业务判断。

## 图解：邻接、边权和业务通行是三件事

![格子坐标 (0,0)；方向与边界决定邻接；邻居／边权／通行规则](images/grid.svg)

同一相邻格之间可往返，但 Bidirectional 允许正反代价不同。Square8 的对角连接有邻接身份但没有存储边权；向地图外走则连邻居也没有。

## 句法

下列片段省略模型、导入和错误处理；可运行写法见后面的示例。

```rust,noplayground
GridGraph::<Tile, Cost, Square8, Bidirectional>::new(width, height)
map.neighbor(coord, direction)
map.outgoing_border(coord, direction)
map.edge_optional(link)
map.search_tiles(&predicate)
map.search_borders(&predicate)
```

## 参数

| 参数 | 含义 |
| --- | --- |
| width / height | 地图坐标范围大小，原点是 (0,0)，不会环绕。 |
| coord / direction | 起点与拓扑类型对应的方向；不能混用不同网格方向枚举。 |
| Shared / Bidirectional | 前者是默认模式，每条实体边共用属性；后者正反方向分别存值。 |

## 返回值与错误

new 返回地图或构建错误。neighbor 返回可用地图内坐标。edge_optional 的外层 None 表示不存在该连接，Some(ref) 的权重 None 表示存在但无属性。search_tiles 和 search_borders 返回惰性扫描匹配；实体边包含外边界，图连接只在地图内。

## 示例

### 方格：地形、方向代价与无权对角线
```rust,noplayground
{{#include ../../../graph-storage/tests/grid_acceptance.rs:grid_costs}}
```

### 共享边权的正反读取
```rust,noplayground
{{#include ../../../graph-storage/tests/grid_acceptance.rs:grid_shared}}
```

## 异步用法与边界

当前 GridGraph 的这些导航、扫描和边属性入口是同步的；SparseAsyncRead 不是通用 GridGraph 异步包装。

## 常见使用场景

战棋地图、地图编辑器、局部邻域查询，以及规则网格上的路径代价建模。

## 最佳实践

- 先按移动规则选拓扑，再选代价是否方向相关。
- 先判断邻接，再解释权重，最后决定能否通行。
- 不要假定地图边界的实体边是可遍历连接。
