# pi_graph

基于能力 trait 的 Rust 图工作区，当前版本 **0.6.0**。

中文用法见 [用户指南](book/src/SUMMARY.md)；运行 `mdbook serve book` 可在浏览器查看。

| 包名 | Rust 库名 | 职责 |
|---|---|---|
| pi_graph_core | graph_core | 身份、访问、邻接、投影、索引和快照协议 |
| pi_graph_storage | graph_storage | SparseGraph、DenseGraph、GridGraph 与 PortGraph |
| pi_graph_query | graph_query | 遍历与查询 |
| pi_graph_algo | graph_algo | 图算法 |
| pi_graph_adaptor | graph_adaptor | 反向、筛选、映射等视图 |
| pi_graph_derive | graph_derive | NodeExt、EdgeExt、NodePorts 派生宏 |
| pi_graph_index | graph_index | 已实现单字段 Hash 索引；多字段协调接口处于设计阶段 |

## 安装

```toml
[dependencies]
graph-core = { package = "pi_graph_core", version = "0.6" }
graph-storage = { package = "pi_graph_storage", version = "0.6" }
graph-query = { package = "pi_graph_query", version = "0.6" }
graph-derive = { package = "pi_graph_derive", version = "0.6" }
```

过程宏是独立可选依赖，graph-core 不默认引入宏编译依赖。

## 规则地图

```rust
use graph_storage::{GridCoord, GridGraph, Square4, SquareDir4};

let mut map = GridGraph::<u8, u32, Square4>::new(5, 3).unwrap();
let tile = GridCoord { a: 0, b: 0 };
*map.tile_mut(tile).unwrap() = 2;
*map.outgoing_border_mut(tile, SquareDir4::Right).unwrap() = 10;
assert_eq!(map.neighbor(tile, SquareDir4::Right), Some(GridCoord { a: 1, b: 0 }));
```

- Square4：四方向方格；Square8：八方向方格；Hex6：六方向轴坐标网格。
- Shared（默认）每条实体边一份属性；Bidirectional 正反方向独立。
- 格子按对齐 2×2 连续存储，方格边按十字分组、六边形边按 Y 型分组。
- 原点 (0,0)，无环绕；奇数尺寸物理补齐但不增加有效格子。
- 实体边 API 包含真实外边界；通用图边只包含地图内有向连接。
- 八方向对角没有属性：OptionalEdgeAccess 外层 None 表示连接不存在；Some(引用) 内的 weight() 为 None 表示连接存在但没有属性。
- 规则拓扑固定；通行代价、阻塞和穿墙角策略由调用方定义。
- search_tiles/search_borders 为扫描，不创建属性索引；缓存性能收益尚未做基准验证。

## 业务枚举派生

```rust
use graph_derive::NodeExt;

#[derive(NodeExt)]
enum Tile {
    Ground { elevation: i16 },
    Water { depth: u16 },
}

let mut tile = Tile::Ground { elevation: 3 };
assert!(tile.is_ground());
*tile.as_ground_mut().unwrap().elevation_mut() = 5;
assert_eq!(*tile.as_ground().unwrap().elevation(), 5);
```

NodeExt/EdgeExt 生成标签、变体判断、借用视图和 Project/ProjectMut 实现；元组和无字段变体、泛型、生命周期均支持。Tile::Ground 对应 TileLabel、TileGround、TileGroundRef、TileGroundMut。

- is_variant 可作为现有属性扫描谓词，不是索引选择器。
- 引用包装支持投影转发；可写投影仅使用已有写权限，不改变变体或图拓扑。
- 支持重命名依赖；可用 #[graph(core = path)] 显式指定运行时路径。
- 普通类型语法中的递归 Self 支持；不透明类型宏 token 含 Self 明确报错，需改写为显式类型。
- 不提供 #[index]、字段查询 DSL 或 Walker 专用扩展。

## 类型化端口图

```rust
use graph_core::{NodePorts, PortAccess, PortConnect, PortEndpoint};
use graph_storage::{PortEdge, PortGraph, SparseGraph};

#[derive(PartialEq, Eq)]
enum DataType { Number }

#[derive(graph_derive::NodePorts)]
#[ports(value_type = DataType)]
enum Node {
    #[output(id = 0, ty = DataType::Number)]
    Source,
    #[input(id = 0, ty = DataType::Number, array, name = "values")]
    Gather,
}

let mut graph = PortGraph::try_from_graph(
    SparseGraph::<Node, PortEdge<(), u32>>::new(),
).unwrap();
let source = graph.insert_node(Node::Source).unwrap();
let target = graph.insert_node(Node::Gather).unwrap();
graph.connect(
    PortEndpoint { node: source, port: 0 },
    PortEndpoint { node: target, port: 0 },
    (),
).unwrap();
let ports = graph.node_ports(target).unwrap();
assert!(ports.input_port(0).is_some());
```

端口编号在节点及方向内稳定，名字可选。单值输入最多一条入边；array 输入将每条边的值收集为一个元素，顺序由后端决定。输出可以分发到多个输入，同一完整端点对不能重复连接。实际传值与执行器不在图存储中实现。

动态修改使用 replace_node：已有连接的端口删除或改类型／形态前须断开；删除过的编号不能重用。非空导入从导入时开始记录编号历史，into_inner 会丢弃历史。连接错误使用 pi_result 的类型化报告，current_context 可匹配 PortConnectError，底层原因保留。

## 0.6.0 版本与迁移

本次新增公开端口协议、NodePorts 宏、PortGraph、有序邻接和属性索引接口，按规则从 0.5.0 升到 0.6.0，七个包同步。所有 pi_graph_* 依赖应统一为 0.6，避免跨版本 trait 不兼容。pi_slotmap／pi_slot_deque 升至 0.6，直接依赖要求统一使用 major.minor，不固定 patch；syn 保留 major 2。

本版本包含当前完整工作区：端口、有序邻接、单字段 Hash 索引可用；异步 Walker／存储异步适配、多字段索引协调、属性查询构建器与 NodeProperties／EdgeProperties 仍包含明确失败桩，不能当作可执行能力使用。相应接口只用于设计预览，不能因为文档构建或空测试目标通过而认定已完成。

## 验证

```text
cargo check --workspace --all-targets
cargo test --workspace
cargo fmt --all -- --check
cargo doc --workspace --no-deps
```

派生宏验收包含真实图扫描、Guard 生命周期、41 个 UI 样本和四种独立路径消费者。端口设计与验收边界见 design/port-graph/design.md；其他模块见各 design 子目录。
