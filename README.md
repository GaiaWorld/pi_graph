# pi_graph

基于能力 trait 的 Rust 图工作区，当前版本 **0.5.0**。

| 包名 | Rust 库名 | 职责 |
|---|---|---|
| pi_graph_core | graph_core | 身份、访问、邻接、投影、索引和快照协议 |
| pi_graph_storage | graph_storage | SparseGraph、DenseGraph、GridGraph 存储 |
| pi_graph_query | graph_query | 遍历与查询 |
| pi_graph_algo | graph_algo | 图算法 |
| pi_graph_adaptor | graph_adaptor | 反向、筛选、映射等视图 |
| pi_graph_derive | graph_derive | NodeExt、EdgeExt 业务枚举派生宏 |

## 安装

```toml
[dependencies]
graph-core = { package = "pi_graph_core", version = "0.5" }
graph-storage = { package = "pi_graph_storage", version = "0.5" }
graph-query = { package = "pi_graph_query", version = "0.5" }
graph-derive = { package = "pi_graph_derive", version = "0.5" }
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

## 0.5.0 版本变化

本次增加公开接口，按中版本升级：0.4.0 → 0.5.0。六个工作区包同步版本与内部依赖。

新增 GridGraph、可缺省边访问协议、ProjectMut 与引用投影转发，以及独立 graph-derive 包。原 0.4 用户升级时应统一内部包的 0.5 依赖，避免将不同版本的 trait 类型混用。

## 验证

```text
cargo check --workspace --all-targets
cargo test --workspace
cargo fmt --all -- --check
cargo doc --workspace --no-deps
```

派生宏验收包含真实图扫描、Guard 生命周期、3 个 compile-pass、25 个 compile-fail 和四种独立路径消费者。设计与验收边界见 design/grid-graph/design.md、design/graph-derive/design.md。
