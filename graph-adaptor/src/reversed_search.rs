//! 反向视图显式方向无关条件；不自动转换方向敏感查询。
//!
//! 原条件不能绕过显式包装直接传给反向视图：
//! ```compile_fail
//! use graph_adaptor::Reversed;
//! use graph_core::NodeSearch;
//! fn unwrapped<G,Q:?Sized>(view:&Reversed<G>,condition:&Q)
//! where G:NodeSearch<Q> {
//!     let _ = NodeSearch::search_nodes(view,condition);
//! }
//! ```
#[path = "reversed_search_inner.rs"]
mod reversed_search_inner;
use crate::Reversed;
use graph_core::{
    AdjacentEdgeSearch, AsyncAdjacentEdgeSearch, AsyncEdgeSearch, AsyncNodeSearch, EdgeDirection,
    EdgeSearch, NodeSearch,
};
use std::future::Future;
/// # 用途
/// 借用调用方声明方向无关的条件；只依赖反向不变的属性或身份，不依赖源/目标、方向或端口含义。
/// 这是语义前提，不自动验证；错误声明可能产生错误匹配。包装不分配、不复制条件，不提供方向转换。
pub struct DirectionIndependent<'q, Q: ?Sized> {
    /// 原条件借用；须覆盖整个查询使用期，条件及相关属性保持稳定。
    condition: &'q Q,
}
impl<'q, Q: ?Sized> DirectionIndependent<'q, Q> {
    /// # 用途
    /// condition 为反向前后匹配含义不变的条件；构造不执行搜索，不检查语义。
    /// 可用于权重谓词或纯属性排序；含源目标约束的条件不满足前提。
    pub fn new(condition: &'q Q) -> Self {
        Self::new_inner(condition)
    }
}
impl<'q, G, Q: ?Sized> NodeSearch<DirectionIndependent<'q, Q>> for Reversed<G>
where
    G: NodeSearch<Q>,
{
    type Error = G::Error;
    type Iter<'a>
        = G::Iter<'a>
    where
        Self: 'a,
        DirectionIndependent<'q, Q>: 'a;
    /// # 用途
    /// self 为固定反向视图，condition 显式保证条件方向无关；条件匹配范围及身份集合保持不变。
    /// 原条件交给底层搜索，不重新扫描或排序。
    /// 结果顺序和错误沿用对应底层搜索，不读取额外属性；构造查询本身不执行本方法。
    fn search_nodes<'a>(
        &'a self,
        condition: &'a DirectionIndependent<'q, Q>,
    ) -> Result<Self::Iter<'a>, Self::Error> {
        // 设计已确认：用包装内的原条件调用底层 search_nodes；不改写条件或身份。
        self.search_nodes_reversed_inner(condition)
    }
}
impl<'q, G, Q: ?Sized> AsyncNodeSearch<DirectionIndependent<'q, Q>> for Reversed<G>
where
    G: AsyncNodeSearch<Q>,
{
    type Error = G::Error;
    type Cursor<'a>
        = G::Cursor<'a>
    where
        Self: 'a,
        DirectionIndependent<'q, Q>: 'a;
    /// # 用途
    /// self 为固定反向视图，condition 显式保证条件方向无关；条件匹配范围及身份集合保持不变。
    /// 原条件交给底层搜索，不重新扫描或排序。
    /// 结果顺序和错误沿用对应底层搜索，不读取额外属性；取消准备及游标恢复沿用底层契约。
    fn search_nodes<'a>(
        &'a self,
        condition: &'a DirectionIndependent<'q, Q>,
    ) -> impl Future<Output = Result<Self::Cursor<'a>, Self::Error>> + Send + 'a {
        // 设计已确认：用包装内的原条件调用底层 search_nodes；不改写条件或身份。
        self.async_search_nodes_reversed_inner(condition)
    }
}
impl<'q, G, Q: ?Sized> EdgeSearch<DirectionIndependent<'q, Q>> for Reversed<G>
where
    G: EdgeSearch<Q>,
{
    type Error = G::Error;
    type Iter<'a>
        = G::Iter<'a>
    where
        Self: 'a,
        DirectionIndependent<'q, Q>: 'a;
    /// # 用途
    /// self 为固定反向视图，condition 显式保证条件方向无关；条件匹配范围及身份集合保持不变。
    /// 原条件交给底层搜索，不重新扫描或排序。
    /// 结果顺序和错误沿用对应底层搜索，不读取额外属性；构造查询本身不执行本方法。
    fn search_edges<'a>(
        &'a self,
        condition: &'a DirectionIndependent<'q, Q>,
    ) -> Result<Self::Iter<'a>, Self::Error> {
        // 设计已确认：用包装内的原条件调用底层 search_edges；不改写条件或身份。
        self.search_edges_reversed_inner(condition)
    }
}
impl<'q, G, Q: ?Sized> AsyncEdgeSearch<DirectionIndependent<'q, Q>> for Reversed<G>
where
    G: AsyncEdgeSearch<Q>,
{
    type Error = G::Error;
    type Cursor<'a>
        = G::Cursor<'a>
    where
        Self: 'a,
        DirectionIndependent<'q, Q>: 'a;
    /// # 用途
    /// self 为固定反向视图，condition 显式保证条件方向无关；条件匹配范围及身份集合保持不变。
    /// 原条件交给底层搜索，不重新扫描或排序。
    /// 结果顺序和错误沿用对应底层搜索，不读取额外属性；取消准备及游标恢复沿用底层契约。
    fn search_edges<'a>(
        &'a self,
        condition: &'a DirectionIndependent<'q, Q>,
    ) -> impl Future<Output = Result<Self::Cursor<'a>, Self::Error>> + Send + 'a {
        // 设计已确认：用包装内的原条件调用底层 search_edges；不改写条件或身份。
        self.async_search_edges_reversed_inner(condition)
    }
}
impl<'q, G, Q: ?Sized> AdjacentEdgeSearch<DirectionIndependent<'q, Q>> for Reversed<G>
where
    G: AdjacentEdgeSearch<Q>,
{
    type Error = G::Error;
    type Iter<'a>
        = G::Iter<'a>
    where
        Self: 'a,
        DirectionIndependent<'q, Q>: 'a;
    /// # 用途
    /// self 为固定反向视图，condition 显式保证条件方向无关；anchor 为原节点身份，direction 按反向视图解释。
    /// Outgoing 转底层 Incoming，Incoming 转 Outgoing，Both 保持，自环去重沿用底层。
    /// 结果顺序和错误沿用对应底层搜索，不读取额外属性；构造查询本身不执行本方法。
    fn search_adjacent_edges<'a>(
        &'a self,
        anchor: Self::NodeId,
        direction: EdgeDirection,
        condition: &'a DirectionIndependent<'q, Q>,
    ) -> Result<Self::Iter<'a>, Self::Error> {
        // 设计已确认：先转换邻接方向，再用包装内的原条件调用底层 search_adjacent_edges；不改写条件或身份。
        self.search_adjacent_edges_reversed_inner(anchor, direction, condition)
    }
}
impl<'q, G, Q: ?Sized> AsyncAdjacentEdgeSearch<DirectionIndependent<'q, Q>> for Reversed<G>
where
    G: AsyncAdjacentEdgeSearch<Q>,
{
    type Error = G::Error;
    type Cursor<'a>
        = G::Cursor<'a>
    where
        Self: 'a,
        DirectionIndependent<'q, Q>: 'a;
    /// # 用途
    /// self 为固定反向视图，condition 显式保证条件方向无关；anchor 为原节点身份，direction 按反向视图解释。
    /// Outgoing 转底层 Incoming，Incoming 转 Outgoing，Both 保持，自环去重沿用底层。
    /// 结果顺序和错误沿用对应底层搜索，不读取额外属性；取消准备及游标恢复沿用底层契约。
    fn search_adjacent_edges<'a>(
        &'a self,
        anchor: Self::NodeId,
        direction: EdgeDirection,
        condition: &'a DirectionIndependent<'q, Q>,
    ) -> impl Future<Output = Result<Self::Cursor<'a>, Self::Error>> + Send + 'a {
        // 设计已确认：先转换邻接方向，再用包装内的原条件调用底层 search_adjacent_edges；不改写条件或身份。
        self.async_search_adjacent_edges_reversed_inner(anchor, direction, condition)
    }
}
