# GridGraph：规则网格图

实现根：graph-storage；壳：graph-storage/src/grid.rs；芯：graph-storage/src/grid_inner.rs；导出：graph-storage/src/lib.rs。
当前状态：77 个设计桩已实现，独立实现审查通过；0.5.0 发布范围包含该完整实现。缓存性能尚未基准验证。

## 目标与已确认模型

面向游戏大型规则地图，以固定方向计算、连续分组存储降低空间开销并改善局部查询性能；性能目标尚无基准证据。

- 名称 GridGraph；编译期选择 Square4、Square8、Hex6 拓扑，以及 Shared、Bidirectional 实体边属性模式。
- 格子始终独立；对齐 2×2 连续块仅决定物理位置。块内排列、块间顺序及索引以源码 GridGraph::tile_blocks 注释为单一来源。
- 方格四方向实体边按棋盘交错角点的十字四边块存储；六边形采用轴坐标 (q,r)，实体边按一类几何顶点的 Y 型三边块存储。完整锚点范围及槽位排列见 GridGraph::edge_blocks。
- 六边形 Y 型锚点采用三格 A=(u,v)、B=(u+1,v)、C=(u,v+1) 的交点作为唯一编码；三对格子都互为六方向邻居，跨格连接唯一落入 AB、AC、BC 之一。边缘允许部分乃至全部冗余槽位，仍完整分配。
- 八方向仅增加按坐标计算的对角连接，不保存对角属性或邻接表。
- 原点固定为 (0,0)，有效范围为两轴非负且分别小于 width/height；方格第一轴向右、第二轴向下，六边形轴坐标矩形几何上为平行四边形。无环绕、负坐标不属于地图。
- 奇数尺寸向上补齐至偶数，逻辑范围不变；真实边界不随补齐移动。例如 5×3 使用 6×4 格子槽位。冗余不参与有效访问、邻接、枚举、搜索或计数。
- 实体外边界保留属性；边缘块完整分配，冗余槽位保留属性空间但不可作为有效实体访问。
- 双向独立属性的数组以两侧坐标字典序定义方向；边界外侧采用虚拟格坐标。完整契约在 BorderId、border 和 outgoing_border 中，不随调用侧翻转规范数组。

## 构造与初始化

new 使用 Default，from_fn 分别通过格子和实体边闭包初始化所有物理槽位；有效实体传 Some 描述，冗余传 None。先完成尺寸、坐标、容量预检及全部内存预留，再依存储顺序初始化格子和边。详细错误及 panic 契约见 GridBuildError 和 GridGraph::from_fn。

两维非零，且不超过 i32::MAX，使负侧 -1 及正侧虚拟格坐标可表示。容量计算须覆盖物理数组、有效计数、连接计数及索引中间值；使用检查算术，不以实际分配是否成功代替溢出验证。零大小属性也必须验证元素数量。

## 枚举、搜索与通用图

- tiles、borders、links 分别枚举有效格子、规范实体边、地图内有向连接。身份与核心迭代状态实际声明在壳中；不分配结果集合。
- search_tiles/search_borders 按底层存储枚举顺序惰性扫描，谓词分别读取 N 和 M::Value<E>，跳过冗余，不建立属性索引。
- GridGraph 直接适配 GraphBase、NodeAccess、NodeMut、NodeIds、EdgeIds、EdgeEndpoints、OutNeighbors、InNeighbors、OutEdges、InEdges、NodeIndexable、DenseNodeIndex、Visitable、GraphVersion、GraphSnapshot 及 NodeSearch。
- 通用图节点为 GridCoord，边为 GridLink<Direction>，双端点均须有效；反向连接拥有独立身份，即使共享一份实体边属性。外边界不作为通用图连接。
- Square4 和 Hex6 额外适配 EdgeAccess、EdgeMut、EdgeSearch，通用边数据类型为单方向 E。具体契约见 grid.rs 中两个拓扑的适配声明：仅地图内连接，规范端点与 EdgeEndpoints 一致；共享模式正反身份访问同一属性，搜索可返回两个身份，双向模式各访问自身方向。由此自动满足 graph_core::ReadGraph。
- graph-core 新增 OptionalEdgeRef、OptionalEdgeRefMut、OptionalEdgeAccess、OptionalEdgeMut，声明位于 reference.rs/access.rs；OptionalEdgeReference 包装可缺省借用，返回 Option<&E>/Option<&mut E>，不暴露 &mut Option<E>。共享引用转发位于 borrowed.rs。
- 所有三种拓扑适配可缺省边访问和修改；不存在连接为外层 None，存在无属性对角为 Some(引用) 且 weight 为 None；四/六方向和八方向直向属性为 Some。不为对角分配属性存储，禁止通过修改接口改变属性存在性。
- Square8 复用 EdgeSearch，谓词接收 Option<&E>，直向 Some、对角 None，按 links 顺序返回匹配有向身份；不声明普通 EdgeAccess/EdgeMut，因此仍不满足普通 ReadGraph。四/六方向保留普通边访问和 Fn(&E) 搜索。所有真实外边界属性均经实体边 API 访问。规则拓扑固定，不提供逐格增删协议。
- 物理索引包含补齐空洞，稠密索引按有效格子枚举顺序压紧。Visitable 提供独立 HashSet；需要位图时复用 graph_core::IndexedVisitMap，无需为坐标新增全局索引映射。
- 快照只保证固定拓扑，DATA_STABLE=false；属性内部可变性与查询谓词外部状态由调用方保持稳定。
- 通行代价、阻塞、穿墙角策略由调用方处理，不改变规则拓扑连接。以上接口只表达几何与属性，不内建游戏通行决策。

## 验收与检查边界

后续实现应经公开构造及访问入口验证三种拓扑乘两种属性模式；至少覆盖 1×1、奇数和混合奇偶尺寸、双侧共享身份、双向槽位、真实外边界与冗余区分、八方向无属性对角、六边形 Y 型边唯一覆盖、迭代计数/顺序、扫描与修改一致性、物理/稠密索引互逆。构造风险还包括预检前闭包不执行、初始化及 panic 清理、容量溢出和预留失败。纯索引计算可补芯单测；不能用私有函数测试代替跨入口行为验收。

泛型表示操作由壳中的 GridTopology 和 EdgeMode 单源声明：拓扑布局标识、方向序列/偏移/反向/实体边判断、边块构造/索引，以及规范方向属性借用。具体拓扑和模式入口委托配对芯实现，不依赖关联类型在泛型实现中自动展开。

独立轻审已通过（design 模式，同一会话复审）。范围包含本设计、网格壳芯与导出，以及 graph-core 的访问、引用、共享借用转发与能力导出。首轮泛型表示操作声明缺口已修复；复审无阻塞和非阻塞问题。设计放行后已完成全部实现并通过独立实现审查；性能收益仍未做基准验证。

本次变更接口：GridTopology 新增布局标识、槽位数量、方向枚举/偏移/反向/实体边判断及块构造/访问方法；EdgeMode 新增规范方向属性选择方法，位置均为 graph-storage/src/grid.rs。无新增壳结构体。实现后的编译、测试和格式检查通过，五项设计桩警告已消除。

## 设计阶段验证（历史）

- 仓库根 cargo check --workspace --all-targets 成功，零编译错误；设计桩带来五项 dead_code 警告（原基线两项），涉及尚未使用的存储和迭代状态，未抑制诊断。
- 仓库根 rustfmt --check --edition 2021 graph-storage/src/grid.rs graph-storage/src/grid_inner.rs 成功。
- 补齐 Square4/Hex6 的边读写与边搜索后，重新执行上述编译与格式检查成功，仍为五项设计桩警告，无新增编译错误。
- 本轮自查了构造失败顺序、规范边身份、六边形三对邻居覆盖、枚举/搜索域、两类索引及 trait 关联类型；确认四方向与六方向搜索按有向连接去重而非按共享属性去重。局部 @to_design 和占位已清除。方法仍为显式失败桩，未运行会触发桩的业务测试；尚无独立轻审结论。
- 可缺省属性能力落壳后再次 cargo check --workspace --all-targets 成功，仍为五项设计桩警告；graph-core 借用包装沿用通用原语实现，网格业务方法仍为失败桩。
- 对全部本轮修改的 Rust 文件执行 rustfmt --check 成功。
- zcode checkRound 导入此前因依赖解析不可用而失败，本轮采用直接命令，无该 API 的文件指纹报告。
