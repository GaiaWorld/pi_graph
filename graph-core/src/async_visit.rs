//! 面向磁盘与远端读取的异步身份游标，不绑定执行器。
use crate::GraphBase;
use std::future::Future;

/// 可失败的拉取式游标；分页、待交付项及在途读取状态由实现持有。
/// 取消尚未完成的 next 后继续推进不得跳过未交付项；不要求撤销远端请求。
/// 首次 Err 后以及首次 None 后持续返回 Ok(None)，不隐式重试。
/// Drop 释放本地资源，远端资源回收由后端租约等机制保证。
pub trait AsyncCursor: Send {
    /// 单次交付的拥有型值；图能力使用身份，不借出存储 Guard。
    type Item;
    /// 准备完成之后仍可能发生的读取、版本或租约错误。
    type Error;
    /// # 用途
    /// self 为当前游标；一次只允许一个推进操作。
    /// 返回下一项、耗尽或终止错误；取消 Pending 保留可继续状态。
    /// 允许有界预取，不因创建游标而强制全量加载结果。
    fn next(&mut self) -> impl Future<Output = Result<Option<Self::Item>, Self::Error>> + Send;
}

/// 同一稳定读取视图上的异步出邻接；允许多个游标同时存活。
/// 调用方保证拓扑稳定，或后端在版本失效时返回错误；共享借用本身不构成快照。
pub trait AsyncOutNeighbors: GraphBase + Sync {
    /// 游标创建及推进使用的同一种读取错误。
    type Error;
    /// 借用读取视图的邻居游标；平行边允许产生重复邻居。
    type Cursor<'a>: AsyncCursor<Item = Self::NodeId, Error = Self::Error>
    where
        Self: 'a;
    /// # 用途
    /// self 是遍历始终使用的读取视图；node 为待展开节点。
    /// 不存在的节点返回空游标；创建失败返回 Err，不改变图。
    /// 返回身份均属于当前视图，顺序由后端定义；不要求全量缓存邻接。
    /// 取消创建不交付游标，本地资源释放、远端资源有界回收由后端保证。
    fn out_neighbors(
        &self,
        node: Self::NodeId,
    ) -> impl Future<Output = Result<Self::Cursor<'_>, Self::Error>> + Send;
}
