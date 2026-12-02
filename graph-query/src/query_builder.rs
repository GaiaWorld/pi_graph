//! 图级只读查询入口；方法分别要求所需后端能力。
#[path = "query_builder_inner.rs"]
mod query_builder_inner;
use crate::*;
use graph_core::{AsyncNodePresence, GraphBase, NodePresence};
/// # 用途
/// 借用固定视图的查询起点集合，不拥有图、不提供写能力、不启动读取。
pub struct QueryBuilder<'g, G: GraphBase + ?Sized> {
    /// 所有派生查询使用的同一外部视图，不借 builder 自身。
    view: &'g G,
}
/// # 用途
/// view 为调用方保证稳定的读取视图；只保存借用，创建不访问后端。
/// 返回入口可反复构造独立查询；构造多个查询不保证后端额外快照一致性。
pub fn query<G: GraphBase + ?Sized>(view: &G) -> QueryBuilder<'_, G> {
    query_builder_inner::query(view)
}

/// # 用途
/// 为图及适配视图提供点调用查询入口；同步和异步起点共用同一个 builder。
pub trait QueryExt: GraphBase {
    /// # 用途
    /// self 为稳定读取视图；返回只借用它的查询 builder，不启动读取或建立快照。
    /// 派生查询只借原视图，可在临时 builder 销毁后继续使用。
    fn query(&self) -> QueryBuilder<'_, Self> {
        query(self)
    }
}

impl<G: GraphBase + ?Sized> QueryExt for G {}
impl<'g, G: GraphBase + ?Sized + 'g> QueryBuilder<'g, G> {
    /// # 用途
    /// self 提供固定视图，返回全图nodes流，首次推进才创建游标，不借 self。
    /// 每身份一次，顺序沿用后端；取消保存操作，首错终止，不读取属性。
    pub fn async_all_nodes(&self) -> crate::AsyncAllNodes<'g, G>
    where
        G: graph_core::AsyncNodeIds,
        G::NodeId: Send,
    {
        self.async_all_nodes_inner()
    }
    /// # 用途
    /// self 提供固定视图，返回全图edges流，首次推进才创建游标，不借 self。
    /// 每身份一次，顺序沿用后端；取消保存操作，首错终止，不读取属性。
    pub fn async_all_edges(&self) -> crate::AsyncAllEdges<'g, G>
    where
        G: graph_core::AsyncEdgeIds,
        G::EdgeId: Send,
    {
        self.async_all_edges_inner()
    }

    /// # 用途
    /// self 提供固定视图，ids 为有序边身份；端点检查存在性，缺失跳过、重复保留。
    /// 创建不读取，返回查询不借 self；耗尽后永久停止。
    pub fn edges_by_id<I>(&self, ids: I) -> crate::EdgesById<'g, G, I::IntoIter>
    where
        G: graph_core::EdgeEndpoints,
        I: IntoIterator<Item = G::EdgeId>,
    {
        self.edges_by_id_inner(ids)
    }
    /// # 用途
    /// self 提供固定视图，ids 为有序边身份；端点检查存在性，缺失跳过、重复保留。
    /// 创建不读取，返回查询不借 self；取消推进保留检查，首错停止。
    pub fn async_edges_by_id<I>(&self, ids: I) -> crate::AsyncEdgesById<'g, G, I::IntoIter>
    where
        G: graph_core::AsyncEdgeEndpoints,
        I: IntoIterator<Item = G::EdgeId>,
        I::IntoIter: Send,
        G::EdgeId: Send,
    {
        self.async_edges_by_id_inner(ids)
    }

    /// # 用途
    /// self 提供固定视图；返回全部可见nodes，每身份一次，派生查询不借 self。
    /// 首次推进才枚举，顺序沿用后端；耗尽后释放枚举且不重开，不读取属性。
    pub fn all_nodes(&self) -> crate::AllNodes<'g, G>
    where
        G: graph_core::NodeIds,
    {
        self.all_nodes_inner()
    }
    /// # 用途
    /// self 提供固定视图；返回全部可见edges，每身份一次，派生查询不借 self。
    /// 首次推进才枚举，顺序沿用后端；耗尽后释放枚举且不重开，不读取属性。
    pub fn all_edges(&self) -> crate::AllEdges<'g, G>
    where
        G: graph_core::EdgeIds,
    {
        self.all_edges_inner()
    }

    /// # 用途
    /// self 只提供固定视图，ids 为有序身份输入；返回节点流，不借 self。
    /// 保留重复，缺失跳过，首次读取失败后终止，创建不读取。
    pub fn nodes_by_id<I>(&self, ids: I) -> NodesById<'g, G, I::IntoIter>
    where
        G: NodePresence,
        I: IntoIterator<Item = G::NodeId>,
    {
        self.nodes_by_id_inner(ids)
    }
    /// # 用途
    /// self 提供固定视图，ids 为有序身份输入；异步读取规则同 nodes_by_id。
    /// 返回查询独立于 self 借用，取消推进保留读取；不要求模型 Clone/static。
    pub fn async_nodes_by_id<I>(&self, ids: I) -> AsyncNodesById<'g, G, I::IntoIter>
    where
        G: AsyncNodePresence,
        G::NodeId: Send,
        I: IntoIterator<Item = G::NodeId>,
        I::IntoIter: Send,
    {
        self.async_nodes_by_id_inner(ids)
    }
    /// # 用途
    /// self 提供固定视图，condition 为执行期间保持稳定的条件；只要求 NodeSearch。
    /// 返回查询不借 self，首次推进才准备搜索，首错终止；顺序及身份唯一性沿用后端。
    pub fn nodes_by_query<Q>(&self, condition: &'g Q) -> NodeSearchSource<'g, G, Q>
    where
        G: NodeSearch<Q>,
        Q: ?Sized + 'g,
    {
        self.nodes_by_query_inner(condition)
    }
    /// # 用途
    /// self 提供固定视图，condition 为执行期间保持稳定的条件；只要求 AsyncNodeSearch。
    /// 返回查询不借 self，首次推进才准备搜索，首错终止；顺序及身份唯一性沿用后端。
    pub fn async_nodes_by_query<Q>(&self, condition: &'g Q) -> AsyncNodeSearchSource<'g, G, Q>
    where
        G: AsyncNodeSearch<Q>,
        Q: ?Sized + Sync + 'g,
    {
        self.async_nodes_by_query_inner(condition)
    }
    /// # 用途
    /// self 提供固定视图，condition 为执行期间保持稳定的条件；只要求 EdgeSearch。
    /// 返回查询不借 self，首次推进才准备搜索，首错终止；顺序及身份唯一性沿用后端。
    pub fn edges_by_query<Q>(&self, condition: &'g Q) -> EdgeSearchSource<'g, G, Q>
    where
        G: EdgeSearch<Q>,
        Q: ?Sized + 'g,
    {
        self.edges_by_query_inner(condition)
    }
    /// # 用途
    /// self 提供固定视图，condition 为执行期间保持稳定的条件；只要求 AsyncEdgeSearch。
    /// 返回查询不借 self，首次推进才准备搜索，首错终止；顺序及身份唯一性沿用后端。
    pub fn async_edges_by_query<Q>(&self, condition: &'g Q) -> AsyncEdgeSearchSource<'g, G, Q>
    where
        G: AsyncEdgeSearch<Q>,
        Q: ?Sized + Sync + 'g,
    {
        self.async_edges_by_query_inner(condition)
    }
}
