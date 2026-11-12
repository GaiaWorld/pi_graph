//! 规则网格设计壳：格子与实体边分块连续存储，邻接由坐标计算。
//! 实体边包含外边界；通用图边仅表示地图内有向连接，含无属性对角。
use graph_core::*;
use std::marker::PhantomData;
impl<N, E, T: GridTopology, M: EdgeMode> OptionalEdgeAccess for GridGraph<N, E, T, M> {
    type Edge = E;
    type EdgeRef<'a>
        = OptionalEdgeReference<GridCoord, Self::EdgeId, &'a E>
    where
        Self: 'a;
    /// # 用途
    /// id 为地图内连接；存在返回 Some，端点与 endpoints 相同；越界连接为 None。
    /// 四/六方向及八方向直向返回 Some 属性，对角返回无属性对象；不修改图、不分配 E。
    fn edge_optional(&self, id: Self::EdgeId) -> Option<Self::EdgeRef<'_>> {
        Self::edge_optional_inner(self, id)
    }
}
impl<N, E, T: GridTopology, M: EdgeMode> OptionalEdgeMut for GridGraph<N, E, T, M> {
    type EdgeRefMut<'a>
        = OptionalEdgeReference<GridCoord, Self::EdgeId, &'a mut E>
    where
        Self: 'a;
    /// # 用途
    /// id 条件同 edge_optional；仅修改既有 E，共享/双向语义同 outgoing_border_mut。
    /// 对角对象的 weight_mut 为 None；不能增加对角属性，不改变拓扑或属性存在性。
    fn edge_optional_mut(&mut self, id: Self::EdgeId) -> Option<Self::EdgeRefMut<'_>> {
        Self::edge_optional_mut_inner(self, id)
    }
}
impl<N, E, M: EdgeMode, Q: Fn(Option<&E>) -> bool + ?Sized> graph_query::EdgeSearch<Q>
    for GridGraph<N, E, Square8, M>
{
    type Error = std::convert::Infallible;
    type Iter<'a>
        = GridMatches<'a, N, E, Square8, M, Q, GridLink<SquareDir8>>
    where
        Self: 'a,
        Q: 'a;
    /// # 用途
    /// query 对直向收到 Some(当前方向 E)，对角收到 None；按 links 顺序惰性扫描。
    /// 每个有向身份至多一次，不含外边界/冗余，不分配属性、不建索引；无业务错误。
    /// 谓词 panic 传播，调用方保持相关内部可变状态稳定，不修改图。
    fn search_edges<'a>(&'a self, query: &'a Q) -> Result<Self::Iter<'a>, Self::Error> {
        Self::search_optional_edges_inner(self, query)
    }
}
impl<N, E, M: EdgeMode, Q: Fn(Option<&E>) -> bool + ?Sized> Iterator
    for GridMatches<'_, N, E, Square8, M, Q, GridLink<SquareDir8>>
{
    type Item = GridLink<SquareDir8>;
    /// # 用途
    /// 返回下一匹配连接，结束为 None；对角以缺省属性参与谓词，只推进状态。
    fn next(&mut self) -> Option<Self::Item> {
        Self::optional_link_match_next_inner(self)
    }
}
impl<N, E, M: EdgeMode> EdgeAccess for GridGraph<N, E, Square4, M> {
    type Edge = E;
    type EdgeRef<'a>
        = EdgeReference<GridCoord, Self::EdgeId, &'a E>
    where
        Self: 'a;
    /// # 用途
    /// id 为地图内有向连接；有效时返回源、目标和对应方向 E，越界为 None，不修改图。
    /// 共享模式下正反连接读取同一 E；端点与 endpoints 一致，不包含真实外边界。
    fn edge(&self, id: Self::EdgeId) -> Option<Self::EdgeRef<'_>> {
        Self::edge_inner(self, id)
    }
}
impl<N, E, M: EdgeMode> EdgeMut for GridGraph<N, E, Square4, M> {
    type EdgeRefMut<'a>
        = EdgeReference<GridCoord, Self::EdgeId, &'a mut E>
    where
        Self: 'a;
    /// # 用途
    /// id 条件与 edge 相同；返回对应方向 E 的独占引用，不改变身份、端点或拓扑。
    /// 共享模式下修改对反向连接可见；双向模式只修改当前方向，不维护属性索引。
    fn edge_mut(&mut self, id: Self::EdgeId) -> Option<Self::EdgeRefMut<'_>> {
        Self::edge_mut_inner(self, id)
    }
}
impl<N, E, M: EdgeMode, Q: Fn(&E) -> bool + ?Sized> graph_query::EdgeSearch<Q>
    for GridGraph<N, E, Square4, M>
{
    type Error = std::convert::Infallible;
    type Iter<'a>
        = GridMatches<'a, N, E, Square4, M, Q, GridLink<<Square4 as GridTopology>::Direction>>
    where
        Self: 'a,
        Q: 'a;
    /// # 用途
    /// query 读取单份方向属性 E；按 links 顺序惰性扫描地图内有向连接，不建索引。
    /// 每个连接身份至多一次；共享属性匹配时正反两个身份都返回，不含外边界或冗余。
    /// 无匹配为空、无业务错误；谓词 panic 传播，查询相关内部可变状态由调用方保持稳定。
    fn search_edges<'a>(&'a self, query: &'a Q) -> Result<Self::Iter<'a>, Self::Error> {
        Self::search_edges_inner(self, query)
    }
}
impl<N, E, M: EdgeMode, Q: Fn(&E) -> bool + ?Sized> Iterator
    for GridMatches<'_, N, E, Square4, M, Q, GridLink<<Square4 as GridTopology>::Direction>>
{
    type Item = GridLink<<Square4 as GridTopology>::Direction>;
    /// # 用途
    /// 返回下一匹配有向连接，无匹配为 None；只推进扫描，不修改图。
    fn next(&mut self) -> Option<Self::Item> {
        Self::link_match_next_inner(self)
    }
}

impl<N, E, M: EdgeMode> EdgeAccess for GridGraph<N, E, Hex6, M> {
    type Edge = E;
    type EdgeRef<'a>
        = EdgeReference<GridCoord, Self::EdgeId, &'a E>
    where
        Self: 'a;
    /// # 用途
    /// id 为地图内有向连接；有效时返回源、目标和对应方向 E，越界为 None，不修改图。
    /// 共享模式下正反连接读取同一 E；端点与 endpoints 一致，不包含真实外边界。
    fn edge(&self, id: Self::EdgeId) -> Option<Self::EdgeRef<'_>> {
        Self::edge_inner(self, id)
    }
}
impl<N, E, M: EdgeMode> EdgeMut for GridGraph<N, E, Hex6, M> {
    type EdgeRefMut<'a>
        = EdgeReference<GridCoord, Self::EdgeId, &'a mut E>
    where
        Self: 'a;
    /// # 用途
    /// id 条件与 edge 相同；返回对应方向 E 的独占引用，不改变身份、端点或拓扑。
    /// 共享模式下修改对反向连接可见；双向模式只修改当前方向，不维护属性索引。
    fn edge_mut(&mut self, id: Self::EdgeId) -> Option<Self::EdgeRefMut<'_>> {
        Self::edge_mut_inner(self, id)
    }
}
impl<N, E, M: EdgeMode, Q: Fn(&E) -> bool + ?Sized> graph_query::EdgeSearch<Q>
    for GridGraph<N, E, Hex6, M>
{
    type Error = std::convert::Infallible;
    type Iter<'a>
        = GridMatches<'a, N, E, Hex6, M, Q, GridLink<<Hex6 as GridTopology>::Direction>>
    where
        Self: 'a,
        Q: 'a;
    /// # 用途
    /// query 读取单份方向属性 E；按 links 顺序惰性扫描地图内有向连接，不建索引。
    /// 每个连接身份至多一次；共享属性匹配时正反两个身份都返回，不含外边界或冗余。
    /// 无匹配为空、无业务错误；谓词 panic 传播，查询相关内部可变状态由调用方保持稳定。
    fn search_edges<'a>(&'a self, query: &'a Q) -> Result<Self::Iter<'a>, Self::Error> {
        Self::search_edges_inner(self, query)
    }
}
impl<N, E, M: EdgeMode, Q: Fn(&E) -> bool + ?Sized> Iterator
    for GridMatches<'_, N, E, Hex6, M, Q, GridLink<<Hex6 as GridTopology>::Direction>>
{
    type Item = GridLink<<Hex6 as GridTopology>::Direction>;
    /// # 用途
    /// 返回下一匹配有向连接，无匹配为 None；只推进扫描，不修改图。
    fn next(&mut self) -> Option<Self::Item> {
        Self::link_match_next_inner(self)
    }
}

impl<N, E, T: GridTopology, M: EdgeMode> GraphBase for GridGraph<N, E, T, M> {
    type NodeId = GridCoord;
    type EdgeId = GridLink<T::Direction>;
}
impl<N, E, T: GridTopology, M: EdgeMode> NodeAccess for GridGraph<N, E, T, M> {
    type Node = N;
    type NodeRef<'a>
        = NodeReference<GridCoord, &'a N>
    where
        Self: 'a;
    /// # 用途
    /// id 为有效格子坐标；返回带身份属性引用，越界为 None，不修改图。
    fn node(&self, id: GridCoord) -> Option<Self::NodeRef<'_>> {
        Self::node_inner(self, id)
    }
}
impl<N, E, T: GridTopology, M: EdgeMode> NodeMut for GridGraph<N, E, T, M> {
    type NodeRefMut<'a>
        = NodeReference<GridCoord, &'a mut N>
    where
        Self: 'a;
    /// # 用途
    /// id 为有效格子坐标；返回独占属性引用，越界为 None，修改不改变拓扑。
    fn node_mut(&mut self, id: GridCoord) -> Option<Self::NodeRefMut<'_>> {
        Self::node_mut_inner(self, id)
    }
}
impl<N, E, T: GridTopology, M: EdgeMode> EdgeEndpoints for GridGraph<N, E, T, M> {
    /// # 用途
    /// edge 为起点加方向；仅两端有效才返回 (源,目标)，否则 None；不检查通行、不修改图。
    fn endpoints(&self, edge: Self::EdgeId) -> Option<(GridCoord, GridCoord)> {
        Self::endpoints_inner(self, edge)
    }
}

impl<N, E, T: GridTopology, M: EdgeMode> NodeIds for GridGraph<N, E, T, M> {
    type NodeIds<'a>
        = GridIter<'a, N, E, T, M, GridCoord>
    where
        Self: 'a;
    /// # 用途
    /// 按 tiles 顺序返回全部有效格子，每格一次；无副作用。
    fn node_ids(&self) -> Self::NodeIds<'_> {
        Self::node_ids_inner(self)
    }
}

impl<N, E, T: GridTopology, M: EdgeMode> EdgeIds for GridGraph<N, E, T, M> {
    type EdgeIds<'a>
        = GridIter<'a, N, E, T, M, GridLink<T::Direction>>
    where
        Self: 'a;
    /// # 用途
    /// 按 links 顺序返回全部地图内有向连接；不含外边界，无副作用。
    fn edge_ids(&self) -> Self::EdgeIds<'_> {
        Self::edge_ids_inner(self)
    }
}

impl<N, E, T: GridTopology, M: EdgeMode> OutNeighbors for GridGraph<N, E, T, M> {
    type OutNeighbors<'a>
        = GridIter<'a, N, E, T, M, GridCoord>
    where
        Self: 'a;
    /// # 用途
    /// node 为锚点；按方向声明顺序返回出邻居，无效锚点为空，不检查通行。
    fn out_neighbors(&self, node: GridCoord) -> Self::OutNeighbors<'_> {
        Self::out_neighbors_inner(self, node)
    }
}

impl<N, E, T: GridTopology, M: EdgeMode> InNeighbors for GridGraph<N, E, T, M> {
    type InNeighbors<'a>
        = GridIter<'a, N, E, T, M, GridCoord>
    where
        Self: 'a;
    /// # 用途
    /// node 为锚点；按指向外侧的方向声明顺序返回入邻居，无效锚点为空；无副作用。
    fn in_neighbors(&self, node: GridCoord) -> Self::InNeighbors<'_> {
        Self::in_neighbors_inner(self, node)
    }
}

impl<N, E, T: GridTopology, M: EdgeMode> OutEdges for GridGraph<N, E, T, M> {
    type OutEdges<'a>
        = GridIter<'a, N, E, T, M, GridLink<T::Direction>>
    where
        Self: 'a;
    /// # 用途
    /// node 为锚点；按方向声明顺序返回出连接，无效锚点为空，不修改图。
    fn out_edges(&self, node: GridCoord) -> Self::OutEdges<'_> {
        Self::out_edges_inner(self, node)
    }
}

impl<N, E, T: GridTopology, M: EdgeMode> InEdges for GridGraph<N, E, T, M> {
    type InEdges<'a>
        = GridIter<'a, N, E, T, M, GridLink<T::Direction>>
    where
        Self: 'a;
    /// # 用途
    /// node 为目标锚点；按从锚点向源的方向声明顺序返回入连接，身份保留真实起点，无效为空。
    fn in_edges(&self, node: GridCoord) -> Self::InEdges<'_> {
        Self::in_edges_inner(self, node)
    }
}

impl<N, E, T: GridTopology, M: EdgeMode> NodeIndexable for GridGraph<N, E, T, M> {
    /// # 用途
    /// 返回物理格子槽位数，含补齐空洞，不修改图。
    fn node_bound(&self) -> usize {
        Self::node_bound_inner(self)
    }
    /// # 用途
    /// node 必须有效；返回物理块槽位索引，无效 panic；不修改图。
    fn to_index(&self, node: GridCoord) -> usize {
        Self::to_index_inner(self, node)
    }
    /// # 用途
    /// index 为物理槽位；冗余或越界为 None，不修改图。
    fn node_at_index(&self, index: usize) -> Option<GridCoord> {
        Self::node_at_index_inner(self, index)
    }
}
impl<N, E, T: GridTopology, M: EdgeMode> DenseNodeIndex for GridGraph<N, E, T, M> {
    /// # 用途
    /// 返回有效格子数，不含补齐；无副作用。
    fn node_count(&self) -> usize {
        Self::tile_count_inner(self)
    }
    /// # 用途
    /// id 为格子坐标；有效时返回 tiles 顺序中的稠密序号，无效为 None；无副作用。
    fn to_dense(&self, id: GridCoord) -> Option<usize> {
        Self::to_dense_inner(self, id)
    }
    /// # 用途
    /// index 为有效格子枚举序号；越界为 None，无副作用。
    fn node_at_dense(&self, index: usize) -> Option<GridCoord> {
        Self::node_at_dense_inner(self, index)
    }
}
impl<N, E, T: GridTopology, M: EdgeMode> Visitable for GridGraph<N, E, T, M> {
    type Map = std::collections::HashSet<GridCoord>;
    /// # 用途
    /// 返回独立空访问集合，不修改图；位图需求也可使用 IndexedVisitMap::new。
    fn visit_map(&self) -> Self::Map {
        Self::visit_map_inner(self)
    }
}
impl<N, E, T: GridTopology, M: EdgeMode> GraphVersion for GridGraph<N, E, T, M> {
    type Version = ();
    /// # 用途
    /// 当前实例拓扑固定，返回同一版本；不得跨图比较，不修改图。
    fn version(&self) {
        Self::version_inner(self)
    }
}
impl<N, E, T: GridTopology, M: EdgeMode> GraphSnapshot for GridGraph<N, E, T, M> {
    type Error = std::convert::Infallible;
    type View<'a>
        = &'a Self
    where
        Self: 'a;
    const DATA_STABLE: bool = false;
    /// # 用途
    /// 返回借用自身的固定拓扑视图，不失败、不分配；属性内部可变性不被快照固定。
    fn snapshot(&self) -> Result<Self::View<'_>, Self::Error> {
        Self::snapshot_inner(self)
    }
}
impl<N, E, T: GridTopology, M: EdgeMode, Q: Fn(&N) -> bool + ?Sized> graph_query::NodeSearch<Q>
    for GridGraph<N, E, T, M>
{
    type Error = std::convert::Infallible;
    type Iter<'a>
        = GridMatches<'a, N, E, T, M, Q, GridCoord>
    where
        Self: 'a,
        Q: 'a;
    /// # 用途
    /// query 为格子属性谓词；行为与 search_tiles 相同，按存储顺序扫描，无业务错误。
    /// 谓词 panic 传播，查询相关内部可变状态由调用方保持稳定，不修改图。
    fn search_nodes<'a>(&'a self, query: &'a Q) -> Result<Self::Iter<'a>, Self::Error> {
        Self::search_nodes_inner(self, query)
    }
}

impl<N, E, T: GridTopology, M: EdgeMode> GridGraph<N, E, T, M> {
    /// # 用途
    /// width/height 为非零逻辑尺寸；使用 Default 初始化有效及冗余槽位，不要求 Clone。
    /// 错误、容量预检和分配顺序同 from_fn；Default panic 原样传播，不返回部分图。
    pub fn new(width: usize, height: usize) -> Result<Self, GridBuildError>
    where
        N: Default,
        M::Value<E>: Default,
    {
        Self::new_inner(width, height)
    }

    /// # 用途
    /// width/height 为逻辑尺寸；tile_init 收到 Some(有效坐标) 或 None(冗余)。
    /// border_init 收到 Some(规范实体边) 或 None(冗余)，返回完整共享/双向属性单元。
    /// 每个物理槽位调用一次：先按存储顺序初始化全部格子，再初始化全部实体边槽位。
    /// 零尺寸、坐标超限、容量溢出或预留失败返回 GridBuildError；在任何闭包调用前完成预检和全部预留。
    /// width/height 不得超过 i32::MAX，以同时表达有效坐标、-1 外侧和正向外侧坐标；
    /// 容量和锚点中间运算使用检查算术，不因虚拟坐标或补齐产生整数溢出。
    /// 闭包 panic 传播，已初始化值正常释放；不回滚闭包外部副作用，不返回部分图。
    pub fn from_fn<F, B>(
        width: usize,
        height: usize,
        tile_init: F,
        border_init: B,
    ) -> Result<Self, GridBuildError>
    where
        F: FnMut(Option<GridCoord>) -> N,
        B: FnMut(Option<BorderId>) -> M::Value<E>,
    {
        // 设计已确认：检查非零/坐标/容量；预留两数组，失败即释放并返回错误。
        // 按物理顺序初始化全部槽位，冗余传 None；完整成功才发布固定范围的地图。
        Self::from_fn_inner(width, height, tile_init, border_init)
    }

    /// # 用途
    /// 返回第一轴逻辑格子数，不含补齐；无副作用。
    pub fn width(&self) -> usize {
        Self::width_inner(self)
    }
    /// # 用途
    /// 返回第二轴逻辑格子数，不含补齐；无副作用。
    pub fn height(&self) -> usize {
        Self::height_inner(self)
    }
    /// # 用途
    /// 返回有效格子数 width*height，不含冗余；无副作用。
    pub fn tile_count(&self) -> usize {
        Self::tile_count_inner(self)
    }
    /// # 用途
    /// 返回实体边数量，共享与双向模式都按每条几何边计一次，包含真实外边界；无副作用。
    pub fn border_count(&self) -> usize {
        Self::border_count_inner(self)
    }
    /// # 用途
    /// 返回地图内有向连接数量，包含对角，不含外边界及冗余；无副作用。
    pub fn link_count(&self) -> usize {
        Self::link_count_inner(self)
    }

    /// # 用途
    /// 按格子物理块顺序返回有效坐标，每格一次；不分配结果集合、不修改图。
    pub fn tiles(&self) -> GridIter<'_, N, E, T, M, GridCoord> {
        Self::tiles_inner(self)
    }
    /// # 用途
    /// 按实体边物理块顺序返回规范身份，每边一次，含外边界、不含对角/冗余；无副作用。
    pub fn borders(&self) -> GridIter<'_, N, E, T, M, BorderId> {
        Self::borders_inner(self)
    }
    /// # 用途
    /// 按有效格子枚举顺序及方向声明顺序返回地图内有向连接；不检查通行、不修改图。
    pub fn links(&self) -> GridIter<'_, N, E, T, M, GridLink<T::Direction>> {
        Self::links_inner(self)
    }
    /// # 用途
    /// id 为规范实体边；无效、非规范或不属于当前范围时返回 None，无副作用。
    pub fn border_by_id(&self, id: BorderId) -> Option<&M::Value<E>> {
        Self::border_by_id_inner(self, id)
    }
    /// # 用途
    /// id 条件同 border_by_id；返回完整属性单元独占引用，修改不改变身份或拓扑。
    pub fn border_by_id_mut(&mut self, id: BorderId) -> Option<&mut M::Value<E>> {
        Self::border_by_id_mut_inner(self, id)
    }
    /// # 用途
    /// coord/direction 指定起点及实体边方向；返回从当前格子向另一侧的单份属性。
    /// 共享模式返回同一 E，双向模式按规范侧选槽；真实外边界同样可读；无效/对角为 None。
    pub fn outgoing_border(&self, coord: GridCoord, direction: T::Direction) -> Option<&E> {
        Self::outgoing_border_inner(self, coord, direction)
    }
    /// # 用途
    /// coord/direction 条件同 outgoing_border；只允许修改选中的 E，不改变拓扑。
    pub fn outgoing_border_mut(
        &mut self,
        coord: GridCoord,
        direction: T::Direction,
    ) -> Option<&mut E> {
        Self::outgoing_border_mut_inner(self, coord, direction)
    }
    /// # 用途
    /// query 读取格子属性；按 tiles 顺序惰性扫描，不建索引，谓词 panic 传播，无副作用。
    pub fn search_tiles<'a, Q: Fn(&N) -> bool + ?Sized>(
        &'a self,
        query: &'a Q,
    ) -> GridMatches<'a, N, E, T, M, Q, GridCoord> {
        Self::search_tiles_inner(self, query)
    }
    /// # 用途
    /// query 读取完整实体边属性单元；按 borders 顺序惰性扫描，含外边界。
    /// 不建索引，不扫描对角/冗余，谓词 panic 传播，不修改图。
    pub fn search_borders<'a, Q: Fn(&M::Value<E>) -> bool + ?Sized>(
        &'a self,
        query: &'a Q,
    ) -> GridMatches<'a, N, E, T, M, Q, BorderId> {
        Self::search_borders_inner(self, query)
    }
}

#[path = "grid_inner.rs"]
mod grid_inner;

/// # 用途
/// 构造失败；返回错误时不发布地图，不调用初始化闭包。
#[derive(Debug)]
pub enum GridBuildError {
    /// # 用途
    /// width 或 height 为零。
    EmptyExtent,
    /// # 用途
    /// 逻辑尺寸超过 i32::MAX，无法统一表示有效格子及边界虚拟格坐标。
    CoordinateOverflow,
    /// # 用途
    /// 补齐、元素个数或字节容量无法由目标平台表示。
    CapacityOverflow,
    /// # 用途
    /// 预留全部格子块或边块内存失败；携带容器原始错误。
    AllocationFailed(
        /// # 用途
        /// 失败的容器预留错误；此前成功预留的临时缓冲正常释放。
        std::collections::TryReserveError,
    ),
}

/// # 用途
/// 实体边的规范身份，两侧包含真实格子或用于外边界排序的虚拟格坐标。
/// 两侧按 (a,b) 字典序递增，至少一侧为有效格子；身份仅在创建它的图中使用。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct BorderId {
    /// # 用途
    /// 较小侧格子坐标，不保证位于地图内。
    pub first: GridCoord,
    /// # 用途
    /// 较大侧格子坐标，不保证位于地图内。
    pub second: GridCoord,
}

/// # 用途
/// 通用图中的有向连接身份；只接受起点和目标都在地图内的连接。
/// 不含边界外侧连接；反向连接具有不同身份；没有额外属性或邻接存储。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct GridLink<D> {
    /// # 用途
    /// 起点格子坐标。
    pub source: GridCoord,
    /// # 用途
    /// 从起点指向目标的拓扑方向。
    pub direction: D,
}

/// # 用途
/// 迭代来源；区分实体边、连接与邻居，避免混用数量和身份。
enum GridIteration {
    /// # 用途
    /// 按格子块顺序扫描有效格子。
    Tiles,
    /// # 用途
    /// 按边块顺序扫描有效实体边。
    Borders,
    /// # 用途
    /// 按起点枚举顺序及方向枚举声明顺序扫描地图内连接。
    Links,
    /// # 用途
    /// 按方向声明顺序扫描锚定格子的邻接。
    Adjacent {
        /// # 用途
        /// 起点或目标锚点；无效锚点对应空迭代。
        coord: GridCoord,
        /// # 用途
        /// true 表示入边；返回的连接仍以实际源节点为 source。
        incoming: bool,
    },
}

/// # 用途
/// 借用图的无分配身份迭代器；跳过冗余和无效端点，不复制属性。
/// I 由返回入口限定为 GridCoord、BorderId 或 GridLink，不暴露自行构造入口。
pub struct GridIter<'a, N, E, T: GridTopology, M: EdgeMode, I> {
    /// # 用途
    /// 借用固定拓扑的原图；读取一致性不覆盖属性内部可变性。
    graph: &'a GridGraph<N, E, T, M>,
    /// # 用途
    /// 该迭代器的身份来源及邻接范围。
    kind: GridIteration,
    /// # 用途
    /// 当前物理槽位或格子槽位游标；只随迭代推进。
    cursor: usize,
    /// # 用途
    /// 当前格子方向游标，按方向枚举声明顺序推进。
    direction: usize,
    /// # 用途
    /// 返回身份类型标记，不存储属性或已收集结果。
    item: PhantomData<I>,
}
impl<N, E, T: GridTopology, M: EdgeMode> Iterator for GridIter<'_, N, E, T, M, GridCoord> {
    type Item = GridCoord;
    /// # 用途
    /// 返回下一有效格子或邻居，结束为 None；只推进状态，不修改图。
    fn next(&mut self) -> Option<GridCoord> {
        Self::coord_next_inner(self)
    }
}
impl<N, E, T: GridTopology, M: EdgeMode> Iterator for GridIter<'_, N, E, T, M, BorderId> {
    type Item = BorderId;
    /// # 用途
    /// 返回下一规范实体边，结束为 None；跳过冗余，不修改图。
    fn next(&mut self) -> Option<BorderId> {
        Self::border_next_inner(self)
    }
}
impl<N, E, T: GridTopology, M: EdgeMode> Iterator
    for GridIter<'_, N, E, T, M, GridLink<T::Direction>>
{
    type Item = GridLink<T::Direction>;
    /// # 用途
    /// 返回下一地图内有向连接，结束为 None；只推进状态，不修改图。
    fn next(&mut self) -> Option<Self::Item> {
        Self::link_next_inner(self)
    }
}

/// # 用途
/// 按属性谓词惰性扫描的借用迭代器，无索引、无结果缓存。
/// 谓词 panic 原样传播；调用方须保证查询相关内部可变状态稳定。
pub struct GridMatches<'a, N, E, T: GridTopology, M: EdgeMode, Q: ?Sized, I> {
    /// # 用途
    /// 按底层枚举顺序推进的身份迭代器。
    ids: GridIter<'a, N, E, T, M, I>,
    /// # 用途
    /// 借用调用方的属性谓词，生命周期覆盖迭代使用期。
    query: &'a Q,
}
impl<N, E, T: GridTopology, M: EdgeMode, Q: Fn(&N) -> bool + ?Sized> Iterator
    for GridMatches<'_, N, E, T, M, Q, GridCoord>
{
    type Item = GridCoord;
    /// # 用途
    /// 返回下一匹配格子，每个身份至多一次；仅推进扫描，不修改图。
    fn next(&mut self) -> Option<GridCoord> {
        Self::tile_match_next_inner(self)
    }
}
impl<N, E, T: GridTopology, M: EdgeMode, Q: Fn(&M::Value<E>) -> bool + ?Sized> Iterator
    for GridMatches<'_, N, E, T, M, Q, BorderId>
{
    type Item = BorderId;
    /// # 用途
    /// 返回下一匹配实体边，含真实外边界、不含对角或冗余；只推进扫描。
    fn next(&mut self) -> Option<BorderId> {
        Self::border_match_next_inner(self)
    }
}

mod sealed {
    /// # 用途
    /// 封闭网格拓扑实现，保持方向与块布局一致。
    pub trait Topology {}
    /// # 用途
    /// 封闭属性模式实现，保持属性单元布局一致。
    pub trait Mode {}
}

/// # 用途
/// 格子逻辑坐标；方格解释为 x/y，六边形解释为轴坐标 q/r。
/// 原点固定为 (0, 0)，有效范围为 0 <= a < width、0 <= b < height。
/// 负坐标可用于表达越界查询，但不属于地图；无环绕，世界坐标平移由调用方处理。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct GridCoord {
    /// # 用途
    /// 第一轴坐标：方格 x 或六边形 q。
    pub a: i32,
    /// # 用途
    /// 第二轴坐标：方格 y 或六边形 r。
    pub b: i32,
}

/// # 用途
/// 方格四方向；名称按屏幕上、右、下、左解释。
/// 第一轴向右、第二轴向下；上/右/下/左偏移分别为 (0,-1)/(1,0)/(0,1)/(-1,0)。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SquareDir4 {
    /// # 用途
    /// 上方。
    Up,
    /// # 用途
    /// 右方。
    Right,
    /// # 用途
    /// 下方。
    Down,
    /// # 用途
    /// 左方。
    Left,
}

/// # 用途
/// 方格八方向；第一轴向右、第二轴向下，组合方向同时改变两轴。
/// 四个对角方向不携带实体边属性。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SquareDir8 {
    /// # 用途
    /// 上方。
    Up,
    /// # 用途
    /// 右上方，仅拓扑连接。
    UpRight,
    /// # 用途
    /// 右方。
    Right,
    /// # 用途
    /// 右下方，仅拓扑连接。
    DownRight,
    /// # 用途
    /// 下方。
    Down,
    /// # 用途
    /// 左下方，仅拓扑连接。
    DownLeft,
    /// # 用途
    /// 左方。
    Left,
    /// # 用途
    /// 左上方，仅拓扑连接。
    UpLeft,
}

/// # 用途
/// 六边形轴坐标方向；变体直接表达偏移，不依赖屏幕旋转约定。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum HexDir6 {
    /// # 用途
    /// q 增一、r 不变。
    QPositive,
    /// # 用途
    /// q 增一、r 减一。
    QPositiveRNegative,
    /// # 用途
    /// q 不变、r 减一。
    RNegative,
    /// # 用途
    /// q 减一、r 不变。
    QNegative,
    /// # 用途
    /// q 减一、r 增一。
    QNegativeRPositive,
    /// # 用途
    /// q 不变、r 增一。
    RPositive,
}

/// # 用途
/// 编译期网格拓扑；封闭实现，保持方向类型和实体边块容量一致。
pub trait GridTopology: sealed::Topology {
    /// # 用途
    /// 该拓扑允许的邻接方向。
    type Direction: Copy + Eq + std::hash::Hash + 'static;
    /// # 用途
    /// 一个完整实体边块；方格为四条边，六边形为三条边。
    type EdgeBlock<V>;
    /// # 用途
    /// 是否使用六边形 Y 型布局；false 使用方格棋盘十字布局。
    const HEXAGONAL: bool;
    /// # 用途
    /// 完整实体边块的槽位数；方格为 4，六边形为 3。
    const EDGE_SLOTS: usize;
    /// # 用途
    /// 按方向枚举声明顺序返回全部方向；静态切片，无分配、无副作用。
    fn directions() -> &'static [Self::Direction];
    /// # 用途
    /// direction 为合法拓扑方向；返回逻辑坐标增量，无副作用。
    fn offset(direction: Self::Direction) -> (i32, i32);
    /// # 用途
    /// direction 为合法方向；返回反方向，无副作用。
    fn opposite(direction: Self::Direction) -> Self::Direction;
    /// # 用途
    /// direction 为合法方向；返回是否对应实体边；只有八方向对角返回 false。
    fn has_border(direction: Self::Direction) -> bool;
    /// # 用途
    /// init 按 0..EDGE_SLOTS 顺序各调用一次，创建完整边块；不分配堆内存。
    /// 闭包 panic 传播，已生成值正常释放，无图状态副作用。
    fn block_from_fn<V, F: FnMut(usize) -> V>(init: F) -> Self::EdgeBlock<V>;
    /// # 用途
    /// block 为完整块，slot 为槽位；越界返回 None，无副作用。
    fn block_get<V>(block: &Self::EdgeBlock<V>, slot: usize) -> Option<&V>;
    /// # 用途
    /// block 为完整块，slot 为槽位；越界返回 None，只允许修改该槽位值。
    fn block_get_mut<V>(block: &mut Self::EdgeBlock<V>, slot: usize) -> Option<&mut V>;
}

/// # 用途
/// 四方向方格拓扑；实体边按棋盘交错角点形成十字块。
pub struct Square4;
/// # 用途
/// 八方向方格拓扑；实体边与 Square4 相同，对角无需属性存储。
pub struct Square8;
/// # 用途
/// 六方向六边形拓扑；实体边按一类几何顶点形成 Y 型块。
pub struct Hex6;

impl sealed::Topology for Square4 {}
impl sealed::Topology for Square8 {}
impl sealed::Topology for Hex6 {}
impl GridTopology for Square4 {
    const HEXAGONAL: bool = false;
    const EDGE_SLOTS: usize = 4;
    /// # 用途
    /// 返回方向声明顺序的静态切片；无分配、无副作用。
    fn directions() -> &'static [Self::Direction] {
        Self::square4_directions_inner()
    }
    /// # 用途
    /// direction 为拓扑方向；返回坐标增量，无副作用。
    fn offset(direction: Self::Direction) -> (i32, i32) {
        Self::square4_offset_inner(direction)
    }
    /// # 用途
    /// direction 为拓扑方向；返回反方向，无副作用。
    fn opposite(direction: Self::Direction) -> Self::Direction {
        Self::square4_opposite_inner(direction)
    }
    /// # 用途
    /// direction 为拓扑方向；判断是否具有实体边，无副作用。
    fn has_border(direction: Self::Direction) -> bool {
        Self::square4_has_border_inner(direction)
    }
    /// # 用途
    /// init 按槽位递增各调用一次；返回完整块，不分配堆内存，panic 传播并释放已生成值。
    fn block_from_fn<V, F: FnMut(usize) -> V>(init: F) -> Self::EdgeBlock<V> {
        Self::square4_block_from_fn_inner(init)
    }
    /// # 用途
    /// block 为完整块，slot 为槽位；返回借用，越界为 None，无副作用。
    fn block_get<V>(block: &Self::EdgeBlock<V>, slot: usize) -> Option<&V> {
        Self::square4_block_get_inner(block, slot)
    }
    /// # 用途
    /// block 为完整块，slot 为槽位；越界为 None，仅借出该槽位独占引用。
    fn block_get_mut<V>(block: &mut Self::EdgeBlock<V>, slot: usize) -> Option<&mut V> {
        Self::square4_block_get_mut_inner(block, slot)
    }

    type Direction = SquareDir4;
    type EdgeBlock<V> = [V; 4];
}
impl GridTopology for Square8 {
    const HEXAGONAL: bool = false;
    const EDGE_SLOTS: usize = 4;
    /// # 用途
    /// 返回方向声明顺序的静态切片；无分配、无副作用。
    fn directions() -> &'static [Self::Direction] {
        Self::square8_directions_inner()
    }
    /// # 用途
    /// direction 为拓扑方向；返回坐标增量，无副作用。
    fn offset(direction: Self::Direction) -> (i32, i32) {
        Self::square8_offset_inner(direction)
    }
    /// # 用途
    /// direction 为拓扑方向；返回反方向，无副作用。
    fn opposite(direction: Self::Direction) -> Self::Direction {
        Self::square8_opposite_inner(direction)
    }
    /// # 用途
    /// direction 为拓扑方向；判断是否具有实体边，无副作用。
    fn has_border(direction: Self::Direction) -> bool {
        Self::square8_has_border_inner(direction)
    }
    /// # 用途
    /// init 按槽位递增各调用一次；返回完整块，不分配堆内存，panic 传播并释放已生成值。
    fn block_from_fn<V, F: FnMut(usize) -> V>(init: F) -> Self::EdgeBlock<V> {
        Self::square8_block_from_fn_inner(init)
    }
    /// # 用途
    /// block 为完整块，slot 为槽位；返回借用，越界为 None，无副作用。
    fn block_get<V>(block: &Self::EdgeBlock<V>, slot: usize) -> Option<&V> {
        Self::square8_block_get_inner(block, slot)
    }
    /// # 用途
    /// block 为完整块，slot 为槽位；越界为 None，仅借出该槽位独占引用。
    fn block_get_mut<V>(block: &mut Self::EdgeBlock<V>, slot: usize) -> Option<&mut V> {
        Self::square8_block_get_mut_inner(block, slot)
    }

    type Direction = SquareDir8;
    type EdgeBlock<V> = [V; 4];
}
impl GridTopology for Hex6 {
    const HEXAGONAL: bool = true;
    const EDGE_SLOTS: usize = 3;
    /// # 用途
    /// 返回方向声明顺序的静态切片；无分配、无副作用。
    fn directions() -> &'static [Self::Direction] {
        Self::hex6_directions_inner()
    }
    /// # 用途
    /// direction 为拓扑方向；返回坐标增量，无副作用。
    fn offset(direction: Self::Direction) -> (i32, i32) {
        Self::hex6_offset_inner(direction)
    }
    /// # 用途
    /// direction 为拓扑方向；返回反方向，无副作用。
    fn opposite(direction: Self::Direction) -> Self::Direction {
        Self::hex6_opposite_inner(direction)
    }
    /// # 用途
    /// direction 为拓扑方向；判断是否具有实体边，无副作用。
    fn has_border(direction: Self::Direction) -> bool {
        Self::hex6_has_border_inner(direction)
    }
    /// # 用途
    /// init 按槽位递增各调用一次；返回完整块，不分配堆内存，panic 传播并释放已生成值。
    fn block_from_fn<V, F: FnMut(usize) -> V>(init: F) -> Self::EdgeBlock<V> {
        Self::hex6_block_from_fn_inner(init)
    }
    /// # 用途
    /// block 为完整块，slot 为槽位；返回借用，越界为 None，无副作用。
    fn block_get<V>(block: &Self::EdgeBlock<V>, slot: usize) -> Option<&V> {
        Self::hex6_block_get_inner(block, slot)
    }
    /// # 用途
    /// block 为完整块，slot 为槽位；越界为 None，仅借出该槽位独占引用。
    fn block_get_mut<V>(block: &mut Self::EdgeBlock<V>, slot: usize) -> Option<&mut V> {
        Self::hex6_block_get_mut_inner(block, slot)
    }

    type Direction = HexDir6;
    type EdgeBlock<V> = [V; 3];
}

/// # 用途
/// 编译期实体边属性模式；不为共享模式预留反向副本。
pub trait EdgeMode: sealed::Mode {
    /// # 用途
    /// 每条实体边拥有的属性存储单元。
    type Value<E>;
    /// # 用途
    /// value 为完整属性单元，reverse=false 选规范正向，true 选反向。
    /// 共享模式忽略 reverse；返回 E 借用，不修改状态。
    fn value<E>(value: &Self::Value<E>, reverse: bool) -> &E;
    /// # 用途
    /// value/reverse 同 value 方法；只借出既有 E，不改变属性单元结构。
    fn value_mut<E>(value: &mut Self::Value<E>, reverse: bool) -> &mut E;
}

/// # 用途
/// 每条实体边一份共享属性。
pub struct Shared;
/// # 用途
/// 每条实体边两份方向独立属性；不为对角连接分配属性。
pub struct Bidirectional;
impl sealed::Mode for Shared {}
impl sealed::Mode for Bidirectional {}
impl EdgeMode for Shared {
    /// # 用途
    /// value 为完整属性单元，reverse 选择反向；共享模式忽略方向，只借用、不修改状态。
    fn value<E>(value: &Self::Value<E>, reverse: bool) -> &E {
        Self::shared_value_inner(value, reverse)
    }
    /// # 用途
    /// value 为完整属性单元，reverse 选择反向；共享模式忽略方向，仅借出所选既有属性。
    fn value_mut<E>(value: &mut Self::Value<E>, reverse: bool) -> &mut E {
        Self::shared_value_mut_inner(value, reverse)
    }

    type Value<E> = E;
}
impl EdgeMode for Bidirectional {
    /// # 用途
    /// value 为完整双向属性单元；reverse=false 选择规范正向第 0 项，true 选择反向第 1 项。
    /// 只借出所选属性的共享引用，不修改状态。
    fn value<E>(value: &Self::Value<E>, reverse: bool) -> &E {
        Self::bidirectional_value_inner(value, reverse)
    }
    /// # 用途
    /// value 为完整双向属性单元；reverse=false 选择规范正向第 0 项，true 选择反向第 1 项。
    /// 只借出所选属性的独占引用，不改变另一方向属性或属性单元结构。
    fn value_mut<E>(value: &mut Self::Value<E>, reverse: bool) -> &mut E {
        Self::bidirectional_value_mut_inner(value, reverse)
    }

    type Value<E> = [E; 2];
}

/// # 用途
/// 零原点地图的有效范围；方格为矩形，六边形为轴坐标平行四边形。
/// 两维均大于零；所有有效格子坐标必须可由 GridCoord 表示。
/// 构造须检查补齐、槽位数及字节容量计算溢出，失败不产生部分地图。
struct GridExtent {
    /// # 用途
    /// 第一轴有效格子数，不含奇数尺寸补齐列。
    width: usize,
    /// # 用途
    /// 第二轴有效格子数，不含奇数尺寸补齐行。
    height: usize,
}

/// # 用途
/// 大型规则网格；N 为格子属性，E 为实体边单方向属性。
/// T 选择 Square4/Square8/Hex6，M 选择 Shared/Bidirectional。
/// 分块仅影响存储局部性，不产生拓扑上的格子组；实例不持有逐格邻接表。
/// 冗余槽位不属于有效实体；真实外边界有属性但不产生地图外邻居。
/// 奇数尺寸向上补齐到偶数；冗余格子不参与访问、邻接、枚举、搜索和计数。
/// 真实外边界由未补齐尺寸确定，不能随物理补齐向外移动。
/// 所有物理槽位均初始化，冗余槽位同样拥有 N/E 值；不使用未初始化内存。
/// 实体边的双向数组按两侧坐标 (a,b) 字典序排序，第 0 项从较小侧流向较大侧。
/// 边界外侧以虚拟格坐标参与排序，不因此成为有效节点。
pub struct GridGraph<N, E, T: GridTopology, M: EdgeMode = Shared> {
    /// # 用途
    /// 有效格子范围，与物理补齐范围分离。
    extent: GridExtent,
    /// # 用途
    /// 对齐 2×2 格子连续块；块内依次为 (0,0)、(1,0)、(0,1)、(1,1)。
    /// 块间按第二轴逐行、第一轴递增；两轴物理尺寸分别向上补齐到偶数。
    /// 块索引为 (b/2)*ceil(width/2)+(a/2)，槽位为 (b%2)*2+(a%2)。
    tile_blocks: Vec<[N; 4]>,
    /// # 用途
    /// 方格十字四边块或六边形 Y 型三边块；边缘保留完整块的冗余槽位。
    /// 方格锚点 (u,v) 满足 0<=u<=width、0<=v<=height 及偶数和，按 v/u 递增排列；
    /// 块内射线按上、右、下、左排列（射线方向不同于穿越边界的移动方向）。
    /// 六边形锚点 (u,v) 表示三格 A=(u,v)、B=(u+1,v)、C=(u,v+1) 的交点，
    /// u 在 -1..width、v 在 -1..height（右端排除），按 v/u 递增；槽位为 AB、AC、BC。
    /// 三格可包含虚拟外侧格；至少一侧有效才是实体边，否则槽位为冗余。
    edge_blocks: Vec<T::EdgeBlock<M::Value<E>>>,
    /// # 用途
    /// 记录类型级模式，不携带每格拓扑或运行时模式开关。
    marker: PhantomData<(T, M)>,
}

impl<N, E, T: GridTopology, M: EdgeMode> GridGraph<N, E, T, M> {
    /// # 用途
    /// coord 为逻辑格子坐标；有效时返回属性，范围外返回 None；不修改图。
    pub fn tile(&self, coord: GridCoord) -> Option<&N> {
        Self::tile_inner(self, coord)
    }

    /// # 用途
    /// coord 为逻辑格子坐标；有效时返回独占属性引用，范围外为 None。
    /// 属性修改不改变规则邻接关系或存储位置。
    pub fn tile_mut(&mut self, coord: GridCoord) -> Option<&mut N> {
        Self::tile_mut_inner(self, coord)
    }

    /// # 用途
    /// coord 为起点格子，direction 为该拓扑方向；返回范围内邻居。
    /// 起点或目标无效返回 None；不读取通行属性、不执行穿墙角规则、不修改图。
    pub fn neighbor(&self, coord: GridCoord, direction: T::Direction) -> Option<GridCoord> {
        // 设计已确认：校验起点；按拓扑计算目标；仅返回有效范围内的目标。
        Self::neighbor_inner(self, coord, direction)
    }

    /// # 用途
    /// coord 为有效格子，direction 指定其一侧；返回该实体边的完整属性单元。
    /// 真实外边界也返回 Some；无效格子或八方向对角返回 None，不访问冗余槽位。
    /// Shared 返回 E，Bidirectional 返回 [E; 2]；无副作用。
    /// 双向数组 `[0]` 为字典序较小侧到较大侧，`[1]` 反向；两侧访问同一规范数组。
    pub fn border(&self, coord: GridCoord, direction: T::Direction) -> Option<&M::Value<E>> {
        // 设计已确认：排除无效格子/对角；计算唯一锚点和块内槽位；返回同一实体边。
        Self::border_inner(self, coord, direction)
    }

    /// # 用途
    /// coord、direction 和返回条件同 border；返回完整属性单元的独占引用。
    /// 共享模式下两侧访问同一份属性；修改属性不改变拓扑、有效范围或冗余标记。
    pub fn border_mut(
        &mut self,
        coord: GridCoord,
        direction: T::Direction,
    ) -> Option<&mut M::Value<E>> {
        Self::border_mut_inner(self, coord, direction)
    }
}
