//! 全图可见身份起点，复用后端枚举，不扫描业务属性。
#[path = "all_inner.rs"]
mod traversal_all_inner;
use crate::{EdgePosition, NodePosition, Traversal, TraversalError, TraversalView, Traverser};
use graph_core::{EdgeIds, NodeIds};
use std::convert::Infallible;
/// # 用途
/// 枚举固定视图的全部可见节点，包含孤立节点；每个身份恰好一次。
pub struct AllNodes<'g, G: NodeIds + ?Sized + 'g> {
    /// 所有结果属于的同一外部视图。
    view: &'g G,
    /// 尚未打开枚举；首次推进后置 false，结束后不再打开。
    unopened: bool,
    /// 正在读取的后端枚举；耗尽时释放，不缓存全部结果。
    ids: Option<G::NodeIds<'g>>,
}
/// # 用途
/// view 为稳定拓扑读取视图；构造只保存借用，首次 next 才打开枚举。
/// 按后端顺序逐项输出，每个可见身份一次，不另读属性或重新检查存在性。
/// 空图直接耗尽，首次耗尽释放迭代器并永久结束；不修改图，无新增执行错误。
pub fn all_nodes<G: NodeIds + ?Sized>(view: &G) -> AllNodes<'_, G> {
    traversal_all_inner::all_nodes(view)
}
impl<'g, G: NodeIds + ?Sized + 'g> TraversalView<'g> for AllNodes<'g, G> {
    type Graph = G;
    /// # 用途
    /// 返回 self 固定视图，不打开枚举或推进。
    fn view(&self) -> &'g G {
        self.view
    }
}
impl<'g, G: NodeIds + ?Sized + 'g> Traversal for AllNodes<'g, G> {
    type Position = NodePosition<G::NodeId>;
    type Context = ();
    type Error = TraversalError<Infallible>;
    /// # 用途
    /// self 惰性打开身份枚举并交付下一身份及单位上下文；耗尽后不再访问后端。
    fn next(&mut self) -> Result<Option<Traverser<Self::Position>>, Self::Error> {
        // 设计已确认：unopened 时在外部 view 打开枚举并保存 ids，unopened 置 false。
        // ids 有下一身份则包装位置和单位上下文交付；None 释放 ids，之后持续耗尽，不重查身份。
        self.next_inner()
    }
}
/// # 用途
/// 枚举固定视图的全部可见边，保留不同身份平行边；每个身份恰好一次。
pub struct AllEdges<'g, G: EdgeIds + ?Sized + 'g> {
    /// 所有结果属于的同一外部视图。
    view: &'g G,
    /// 尚未打开枚举；首次推进后置 false，结束后不再打开。
    unopened: bool,
    /// 正在读取的后端枚举；耗尽时释放，不缓存全部结果。
    ids: Option<G::EdgeIds<'g>>,
}
/// # 用途
/// view 为稳定拓扑读取视图；构造只保存借用，首次 next 才打开枚举。
/// 按后端顺序逐项输出，每个可见身份一次，不另读属性或重新检查存在性。
/// 空图直接耗尽，首次耗尽释放迭代器并永久结束；不修改图，无新增执行错误。
pub fn all_edges<G: EdgeIds + ?Sized>(view: &G) -> AllEdges<'_, G> {
    traversal_all_inner::all_edges(view)
}
impl<'g, G: EdgeIds + ?Sized + 'g> TraversalView<'g> for AllEdges<'g, G> {
    type Graph = G;
    /// # 用途
    /// 返回 self 固定视图，不打开枚举或推进。
    fn view(&self) -> &'g G {
        self.view
    }
}
impl<'g, G: EdgeIds + ?Sized + 'g> Traversal for AllEdges<'g, G> {
    type Position = EdgePosition<G::EdgeId>;
    type Context = ();
    type Error = TraversalError<Infallible>;
    /// # 用途
    /// self 惰性打开身份枚举并交付下一身份及单位上下文；耗尽后不再访问后端。
    fn next(&mut self) -> Result<Option<Traverser<Self::Position>>, Self::Error> {
        // 设计已确认：unopened 时在外部 view 打开枚举并保存 ids，unopened 置 false。
        // ids 有下一身份则包装位置和单位上下文交付；None 释放 ids，之后持续耗尽，不重查身份。
        self.next_inner()
    }
}
