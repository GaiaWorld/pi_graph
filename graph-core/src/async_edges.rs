//! 不读取业务属性的异步边邻接及端点能力。
use crate::{AsyncCursor, GraphBase};
use std::future::Future;

/// # 用途
/// 按当前视图方向枚举可见出边，允许多个节点的游标同时存活。
/// 后端负责稳定拓扑或在一致性失效时返回错误，不自动固定属性快照。
pub trait AsyncOutEdges: GraphBase + Sync {
    /// 创建游标和推进游标的同一种错误。
    type Error;
    /// 每条可见出边身份恰好一次；平行边保留不同身份。
    type Cursor<'a>: AsyncCursor<Item = Self::EdgeId, Error = Self::Error>
    where
        Self: 'a;

    /// # 用途
    /// self 为固定读取视图；node 为待展开节点，缺失或不可见则返回空游标。
    /// 按后端出边顺序交付当前视图中的身份，不修改图，不强制全量缓存。
    /// 创建失败返回 Err；取消创建不交付游标，临时资源由后端有界回收。
    fn out_edges(
        &self,
        node: Self::NodeId,
    ) -> impl Future<Output = Result<Self::Cursor<'_>, Self::Error>> + Send;
}

/// # 用途
/// 按当前视图方向枚举可见入边；资源及一致性要求与 AsyncOutEdges 相同。
pub trait AsyncInEdges: GraphBase + Sync {
    /// 创建游标和推进游标的同一种错误。
    type Error;
    /// 每条可见入边身份恰好一次；平行边保留不同身份。
    type Cursor<'a>: AsyncCursor<Item = Self::EdgeId, Error = Self::Error>
    where
        Self: 'a;

    /// # 用途
    /// self 为固定读取视图；node 为待展开节点，缺失或不可见则返回空游标。
    /// 按后端入边顺序返回身份，不因沿入边访问而交换边端点，不修改图。
    /// 创建失败返回 Err；取消创建不交付游标，临时资源由后端有界回收。
    fn in_edges(
        &self,
        node: Self::NodeId,
    ) -> impl Future<Output = Result<Self::Cursor<'_>, Self::Error>> + Send;
}

/// # 用途
/// 异步读取边的源与目标身份，不要求加载边业务属性。
/// 与其他边访问能力同时实现时，存在性和当前视图端点必须一致。
pub trait AsyncEdgeEndpoints: GraphBase + Sync {
    /// 读取、版本或租约错误；边缺失用 Ok(None) 表达。
    type Error;

    /// # 用途
    /// self 为固定读取视图；edge 为待查边身份。
    /// 存在且可见返回 Ok(Some((源, 目标)))，端点须属于当前视图。
    /// 缺失、不可见或代际失效返回 Ok(None)，读取失败为 Err，不修改图。
    /// 源与目标遵循视图方向，不随调用方进入边的方向变化。
    /// 取消不交付端点，临时资源由后端有界回收。
    fn endpoints(
        &self,
        edge: Self::EdgeId,
    ) -> impl Future<Output = Result<Option<(Self::NodeId, Self::NodeId)>, Self::Error>> + Send;
}
