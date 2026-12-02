//! 全图异步身份枚举，不绑定执行器或属性访问。
use crate::{AsyncCursor, GraphBase};
use std::future::Future;
/// # 用途
/// 枚举当前视图全部可见nodes，每身份一次，包含孤立节点，顺序由后端决定。
/// 调用方保持视图稳定或由后端报告一致性失效，不隐含属性快照。
pub trait AsyncNodeIds: GraphBase + Sync {
    /// 创建及推进统一错误，不把读取失败当成空图。
    type Error;
    /// 借当前视图的可失败身份游标，无需全量加载。
    type Cursor<'a>: AsyncCursor<Item = Self::NodeId, Error = Self::Error>
    where
        Self: 'a;
    /// # 用途
    /// self 为稳定视图，返回全部可见身份游标；不修改图，不读取业务属性。
    /// 空图返回空游标；创建失败返回 Err；取消创建不交付游标，远端资源按后端租约有界回收。
    fn node_ids(&self) -> impl Future<Output = Result<Self::Cursor<'_>, Self::Error>> + Send;
}
/// # 用途
/// 枚举当前视图全部可见edges，每身份一次，平行边保留不同身份，顺序由后端决定。
/// 调用方保持视图稳定或由后端报告一致性失效，不隐含属性快照。
pub trait AsyncEdgeIds: GraphBase + Sync {
    /// 创建及推进统一错误，不把读取失败当成空图。
    type Error;
    /// 借当前视图的可失败身份游标，无需全量加载。
    type Cursor<'a>: AsyncCursor<Item = Self::EdgeId, Error = Self::Error>
    where
        Self: 'a;
    /// # 用途
    /// self 为稳定视图，返回全部可见身份游标；不修改图，不读取业务属性。
    /// 空图返回空游标；创建失败返回 Err；取消创建不交付游标，远端资源按后端租约有界回收。
    fn edge_ids(&self) -> impl Future<Output = Result<Self::Cursor<'_>, Self::Error>> + Send;
}
