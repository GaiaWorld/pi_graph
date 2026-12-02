//! 锚点范围内的类型化边搜索，不等同于全图边搜索。
use crate::{AsyncCursor, GraphBase};
use std::future::Future;

/// # 用途
/// 限定相对于锚点节点的边方向，不改变边自身的源目标含义。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EdgeDirection {
    /// 只搜索锚点的出边。
    Outgoing,
    /// 只搜索锚点的入边。
    Incoming,
    /// 入出边并集，同一边身份只交付一次，自环不会因双向交付两次。
    Both,
}

/// # 用途
/// 在锚点邻接范围执行 Q，允许扫描或索引策略；不强制邻接枚举顺序。
/// 后端须说明顺序和一致性，索引与扫描的匹配集合相同；平行边按独立身份保留。
pub trait AdjacentEdgeSearch<Q: ?Sized>: GraphBase {
    /// 条件验证、视图一致性或执行准备错误，不以空结果掩盖失败。
    type Error;
    /// 借用视图与条件的身份流；每次搜索中每个匹配边身份至多一次。
    type Iter<'a>: Iterator<Item = Self::EdgeId>
    where
        Self: 'a,
        Q: 'a;
    /// # 用途
    /// self 为固定读取视图；anchor 为本图锚点；direction 限定入出范围；query 为借用条件。
    /// 仅交付可见且相邻并匹配的边，失效或不可见锚点为空，不额外读取业务模型验证身份。
    /// 所有正常执行错误在返回迭代器前报告；Both 自环一次，输出顺序由后端定义。
    /// 图、条件及相关属性须在使用期稳定；不修改图，谓词 panic 原样传播。
    fn search_adjacent_edges<'a>(
        &'a self,
        anchor: Self::NodeId,
        direction: EdgeDirection,
        query: &'a Q,
    ) -> Result<Self::Iter<'a>, Self::Error>;
}

/// # 用途
/// 与同步邻接搜索匹配语义相同，允许准备及逐项读取失败的异步后端。
/// 不要求跨后端或不同执行策略的顺序相同；同一视图支持多活动游标的限制由后端声明。
pub trait AsyncAdjacentEdgeSearch<Q: ?Sized>: GraphBase + Sync {
    /// 准备、读取或版本错误，不以无匹配替代。
    type Error;
    /// 保留逐项错误及取消恢复进度的身份游标；同次搜索按边身份唯一。
    type Cursor<'a>: AsyncCursor<Item = Self::EdgeId, Error = Self::Error>
    where
        Self: 'a,
        Q: 'a;
    /// # 用途
    /// self 为固定视图；anchor、direction、query 的匹配范围同 AdjacentEdgeSearch::search_adjacent_edges。
    /// 准备失败返回 Err，之后逐项错误由游标交付；缺失锚点为空游标，Both 自环一次。
    /// 不修改图；取消准备不交付游标，临时资源由后端有界回收。
    /// 查询组合器必须持有准备 Future，取消其 next 后恢复同一次准备，不重新启动。
    fn search_adjacent_edges<'a>(
        &'a self,
        anchor: Self::NodeId,
        direction: EdgeDirection,
        query: &'a Q,
    ) -> impl Future<Output = Result<Self::Cursor<'a>, Self::Error>> + Send + 'a;
}
