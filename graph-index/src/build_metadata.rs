//! 构建恢复与封存结果的元数据；类型关联不代替后端真实性校验。
use crate::{IndexBuildBase, IndexBuildTarget};

/// 可恢复检查点的只读元数据，不要求令牌 Clone、static 或可序列化。
/// 后端必须验证资源、保留期、所有者与内容；公开字段相等不构成可信证明。
pub trait IndexBuildCheckpoint {
    /// 构建上下文身份，绑定源图实例、历史分支、索引配置修订与节点/边角色。
    type Context: Eq + Sync;
    /// 基础索引代际类型，与恢复会话及封存结果一致。
    type Generation: Sync;
    /// 已确认源位置类型，与会话批次及完成目标一致。
    type Position: Eq + Sync;
    /// # 用途
    /// self 为后端签发的恢复令牌；返回构建上下文，不改变状态或读取远端资源。
    fn context(&self) -> &Self::Context;
    /// # 用途
    /// 返回本构建从空或已有代际开始的信息，不隐式解析为当前最新代际。
    fn base(&self) -> &IndexBuildBase<Self::Generation>;
    /// # 用途
    /// 返回已确认且可恢复的位置，不能越过尚未解决的在途批次。
    fn through(&self) -> &Self::Position;
}

/// 完整封存但尚未发布的索引代际所提供的版本元数据。
/// 不要求已具备查询能力；查询读视图与发布仍由独立协议负责。
/// 只能在完整封存后实现本契约，不能用可任意修改的半成品冒充完整代际。
pub trait PreparedIndex {
    /// 与检查点/会话相同的构建上下文类型，值须绑定源、配置及角色。
    type Context: Eq + Sync;
    /// 本代际和基础代际使用的完整令牌类型。
    type Generation: Sync;
    /// 包括业务属性的完整图数据版本类型，不是仅拓扑版本。
    type DataVersion: Sync;
    /// 封存时验证的输入位置类型。
    type Position: Eq + Sync;
    /// # 用途
    /// self 为完整封存结果；返回所属上下文，不修改代际。
    fn context(&self) -> &Self::Context;
    /// # 用途
    /// 返回本次新建的稳定代际令牌，不代表已经发布或成为最新代际。
    fn generation(&self) -> &Self::Generation;
    /// # 用途
    /// 返回构建基础，供协调层验证增量历史与并发发布前提。
    fn base(&self) -> &IndexBuildBase<Self::Generation>;
    /// # 用途
    /// 返回已完成验证的目标数据版本与输入结束位置，不产生 I/O。
    fn target(&self) -> &IndexBuildTarget<Self::DataVersion, Self::Position>;
}
