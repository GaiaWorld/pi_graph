//! 不可变查询清单的条件发布与结果确认，不执行源图业务写入。
use std::future::Future;

/// 完整查询清单的元数据；具体类型拥有图版本及全部节点/边索引代际描述。
/// 后端须验证来源、配置、角色、完整性及可读资源；本协议不是真实性证明。
pub trait QueryManifest: Sync {
    /// 不重复的清单发布修订；用于 CAS，防止切回相同图版本时发生 ABA。
    type Revision: Eq + Sync;
    /// 包含相关业务属性的源图版本，不是仅拓扑版本。
    type DataVersion: Sync;
    /// # 用途
    /// self 为不可变清单；返回其唯一修订，不修改或执行 I/O。
    fn revision(&self) -> &Self::Revision;
    /// # 用途
    /// 返回清单中图与全部索引必须共同对应的数据版本。
    fn data_version(&self) -> &Self::DataVersion;
}

/// 同一操作的发布确认结果；历史提交成功不代表该清单当前仍是最新。
pub enum PublishStatus<R> {
    /// 已提交，包含该操作发布的清单修订。
    Published {
        /// 已提交清单的稳定修订。
        revision: R,
    },
    /// 操作已终结且未发布，包括 CAS 冲突或校验失败；细分原因由后端诊断提供。
    Rejected,
    /// 操作已识别但尚未形成终态；不得换操作身份盲目重发。
    Pending,
    /// 无法确定，包括尚未登记、确认记录过期或结果暂不可查；不证明未提交。
    Unknown,
}

/// 发布一个已准备的查询清单；None 明确要求当前无活动清单。
pub struct PublishRequest<O, M: QueryManifest> {
    /// 后端范围内稳定操作身份，重试使用同一身份和相同完整内容。
    pub operation: O,
    /// 预期旧清单修订；冲突须拒绝，不自动覆盖并发发布者。
    pub expected: Option<M::Revision>,
    /// 新完整清单，含可读图版本及全部已封存节点/边索引代际描述。
    pub manifest: M,
}

/// 原子切换查询清单的异步能力；不能把独立写多个索引指针实现为本契约。
/// 清单类型与资源校验、操作记录保留期、持久性须由具体后端说明。
pub trait AsyncIndexPublisher: Sync {
    /// 后端可验证的不可变完整查询清单。
    type Manifest: QueryManifest;
    /// 稳定操作身份，后端须检测同身份不同请求内容。
    type Operation: Eq + Sync;
    /// 传输或执行错误；Err 不证明发布未发生。
    type Error;
    /// # 用途
    /// self 为发布协调器；request 借用覆盖本次调用，保留请求供重试。
    /// 先核验全部资源及请求身份，再按 expected 原子发布；冲突为 Rejected。
    /// 同身份相同请求重试不得重复发布，应返回原操作状态，不重新判断 CAS。
    /// Err/取消可能已提交，须用原身份查询/重试；不得撤销已提交清单。
    /// 原子发布的清单不能导致已打开的旧读会话切换版本。
    fn publish<'a>(
        &'a self,
        request: &'a PublishRequest<Self::Operation, Self::Manifest>,
    ) -> impl Future<
        Output = Result<PublishStatus<<Self::Manifest as QueryManifest>::Revision>, Self::Error>,
    > + Send
           + 'a;
    /// # 用途
    /// operation 为原发布身份；读取其状态，不触发新的发布。
    /// Unknown 不代表失败或未执行；Published 不表示仍为当前活动清单。
    /// 网络失败返回 Err；取消查询不影响原发布操作，后端须声明状态保留期限。
    fn publication_status<'a>(
        &'a self,
        operation: &'a Self::Operation,
    ) -> impl Future<
        Output = Result<PublishStatus<<Self::Manifest as QueryManifest>::Revision>, Self::Error>,
    > + Send
           + 'a;
}
