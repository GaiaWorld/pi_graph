//! 异步取得节点访问对象；取得后复用同步 NodeRef 读取已就绪数据。
use crate::{EdgeRef, GraphBase, NodeRef};

/// # 用途
/// 在固定读取视图异步取得边及其业务属性，取得后复用同步 EdgeRef 与 Project。
/// 不自动为同步 EdgeAccess 提供实现，不单凭共享借用保证快照或可重入访问。
pub trait AsyncEdgeAccess: GraphBase + Sync {
    /// 已就绪边业务模型，允许动态大小类型，不要求 Clone。
    type Edge: ?Sized;
    /// 传输、解码、版本或租约错误；边不存在不是读取错误。
    type Error;
    /// 绑定当前视图的只读访问对象，允许拥有解码数据或持有 Send Guard。
    /// 属性在取得时已就绪，weight 不隐式执行阻塞 I/O；端点遵循视图方向。
    type EdgeRef<'a>: EdgeRef<NodeId = Self::NodeId, EdgeId = Self::EdgeId, Weight = Self::Edge>
        + Send
    where
        Self: 'a;

    /// # 用途
    /// self 是持续使用的读取视图；id 为待访问边身份。
    /// 存在且可见返回 Ok(Some)，缺失、不可见或身份代际失效返回 Ok(None)。
    /// 视图不可读或一致性失效返回 Err，不能伪装成缺失，不修改图或推进其他游标。
    /// 返回对象身份与请求一致；同时实现 AsyncEdgeEndpoints 时端点和存在性必须一致。
    /// 取消不交付对象，临时资源由后端有界回收；Drop 释放本地访问资源。
    /// 后端须说明多游标与访问对象共存限制，不自动承诺任意嵌套读取安全。
    fn edge(
        &self,
        id: Self::EdgeId,
    ) -> impl Future<Output = Result<Option<Self::EdgeRef<'_>>, Self::Error>> + Send;
}
use std::future::Future;

/// 在一个读取视图中异步按身份取得节点，不规定存储、缓存或执行器。
/// 不自动为同步 NodeAccess 提供实现，也不单凭共享借用保证快照稳定。
/// 返回对象可持有普通借用、Send Guard 或拥有型解码数据，不要求模型 Clone。
pub trait AsyncNodeAccess: GraphBase + Sync {
    /// 读取成功后可同步借用的完整业务模型，允许动态大小类型。
    type Node: ?Sized;
    /// 传输、解码、读取版本或租约失效错误；节点不存在不是读取错误。
    type Error;
    /// 绑定当前视图的访问对象；身份与请求一致，不暴露可写图能力。
    /// 数据在对象存活期间已经就绪，weight 不隐式执行阻塞 I/O。
    type NodeRef<'a>: NodeRef<NodeId = Self::NodeId, Weight = Self::Node> + Send
    where
        Self: 'a;

    /// 按 id 异步取得节点；self 是调用方选定并持续持有的读取视图。
    /// 存在返回 Ok(Some)，不存在或身份代际失效返回 Ok(None)。
    /// 视图本身不可读、版本或租约失效返回 Err，不能伪装成节点缺失。
    /// 成功对象的 id 等于请求 id；weight 借用不超过对象及其资源有效期。
    /// 不修改业务数据或拓扑，不推进其他游标；重复读取不保证对象地址相同。
    /// 取消不交付对象，临时资源由后端有界释放；调用方可重试同一 id，
    /// 但读取是否仍成功取决于同一视图的有效期，不承诺撤销远端只读请求。
    /// 后端须说明资源占用、重入和并行读取限制，不得让同步 weight 等待远端读取。
    fn node(
        &self,
        id: Self::NodeId,
    ) -> impl Future<Output = Result<Option<Self::NodeRef<'_>>, Self::Error>> + Send;
}
