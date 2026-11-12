//! 查询条件与同步 Search 共享，异步执行通过可失败游标交付身份。
use graph_core::{AsyncCursor, GraphBase};
use std::future::Future;

/// 异步节点查询；不自动为同步闭包扫描或过滤视图转发。
/// 后端须固定查询相关数据与索引，或通过版本校验避免静默混读。
pub trait AsyncNodeSearch<Q: ?Sized>: GraphBase + Sync {
    /// 查询验证、游标准备及逐项读取的错误；无匹配不是错误。
    type Error;
    /// 同时借用图与查询的结果游标；每个匹配且可见的身份至多交付一次。
    type Cursor<'a>: AsyncCursor<Item = Self::NodeId, Error = Self::Error>
    where
        Self: 'a,
        Q: 'a;
    /// # 用途
    /// self 为一致读取视图；query 为类型化条件，借用覆盖结果使用期。
    /// 准备失败返回 Err；成功后仍可能通过游标报告读取或版本失效错误。
    /// 不修改业务数据或拓扑，不承诺排序；索引与扫描匹配语义一致。
    /// 取消准备不得修改图，远端临时资源由后端负责有界回收。
    fn search_nodes<'a>(
        &'a self,
        query: &'a Q,
    ) -> impl Future<Output = Result<Self::Cursor<'a>, Self::Error>> + Send + 'a;
}

/// 异步边查询；可见性、方向及范围由 Q 和后端契约共同定义。
/// 后端须固定查询相关数据与索引，或通过版本校验避免静默混读。
pub trait AsyncEdgeSearch<Q: ?Sized>: GraphBase + Sync {
    /// 查询验证、游标准备及逐项读取的错误。
    type Error;
    /// 借用图与查询的边身份游标；每个匹配且可见的身份至多一次。
    type Cursor<'a>: AsyncCursor<Item = Self::EdgeId, Error = Self::Error>
    where
        Self: 'a,
        Q: 'a;
    /// # 用途
    /// self 为一致读取视图；query 借用覆盖结果使用期。
    /// 准备失败返回 Err，无匹配为空游标；逐项错误遵循 AsyncCursor。
    /// 不修改业务数据或拓扑，不承诺排序；索引与扫描匹配语义一致。
    /// 取消准备不得修改图，远端临时资源由后端负责有界回收。
    fn search_edges<'a>(
        &'a self,
        query: &'a Q,
    ) -> impl Future<Output = Result<Self::Cursor<'a>, Self::Error>> + Send + 'a;
}
