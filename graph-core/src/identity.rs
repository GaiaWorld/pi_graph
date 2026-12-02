//! 不读取业务属性的身份存在性能力，供显式 ID 查询起点使用。
use crate::GraphBase;
use std::future::Future;

impl<G: NodePresence + ?Sized> NodePresence for &G {
    /// # 用途
    /// self 为共享图引用，id 为底层身份；保留底层可见性与代际检查，不读取业务属性。
    fn contains_node(&self, id: Self::NodeId) -> bool {
        G::contains_node(*self, id)
    }
}

/// # 用途
/// 检查节点是否属于当前图或过滤视图，不强制取得业务数据或 Guard。
/// 不自动为图适配器转发；适配器必须考虑自己的可见性与身份代际。
pub trait NodePresence: GraphBase {
    /// # 用途
    /// self 为查询绑定的读取视图；id 为待检查身份。
    /// 存在且可见为 true，不存在、不可见或代际失效为 false。
    /// 不修改业务数据或拓扑，不保证返回后身份永久有效。
    fn contains_node(&self, id: Self::NodeId) -> bool;
}

/// # 用途
/// 在异步读取视图上只检查节点身份，不要求加载节点业务属性。
/// 同一查询的读取一致性由调用方与后端保证，共享借用不自动固定视图。
pub trait AsyncNodePresence: GraphBase + Sync {
    /// 读取、版本或租约错误；不得用 false 掩盖读取失败。
    type Error;

    /// # 用途
    /// self 为固定读取视图；id 为待检查节点身份。
    /// 存在且可见为 Ok(true)，缺失、不可见或代际失效为 Ok(false)。
    /// 视图不可读或一致性失效为 Err，不修改图。
    /// 取消不交付检查结果；临时资源按后端契约有界回收。
    fn contains_node(
        &self,
        id: Self::NodeId,
    ) -> impl Future<Output = Result<bool, Self::Error>> + Send;
}
