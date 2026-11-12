//! 分批与增量构建会话；构建进度不等于已发布索引版本。
use crate::{IndexBuildBatch, IndexBuildCheckpoint, IndexBuildTarget, PreparedIndex};
use std::future::Future;

/// 新构建的起点；版本令牌须由后端校验归属、配置及保留期。
pub enum IndexBuildBase<V> {
    /// 从空索引开始，随后输入稳定源快照的全部记录。
    Empty,
    /// 基于仍可读取的不可变索引代际追加有序变更，不修改原代际。
    Existing {
        /// 后端定义的完整基础代际，不可混用其他索引或配置的令牌。
        generation: V,
    },
}

/// 某个完整元素在变更前后的状态，供后端消除旧索引项并添加新项。
/// 输入必须与当前暂存状态相符，不能把缺失 before 当作任意覆盖。
pub enum IndexChange<I, M> {
    /// 新元素；不与当前暂存状态中的已有身份冲突。
    Insert {
        /// 包含代际的完整元素身份。
        id: I,
        /// 插入后的业务模型，供所有注册字段提取索引键。
        after: M,
    },
    /// 既有元素更新；可包含变体切换，旧字段项必须清理。
    Update {
        /// 保持不变的完整元素身份。
        id: I,
        /// 真实旧模型，不可从覆盖后的记录伪造。
        before: M,
        /// 同一元素的新模型。
        after: M,
    },
    /// 删除既有元素，清理其全部已注册属性索引项。
    Remove {
        /// 待删除的完整元素身份。
        id: I,
        /// 删除前真实模型，用于移除旧属性值。
        before: M,
    },
}

/// 私有暂存代际上的异步构建会话，支持分批建立和既有代际增量维护。
/// 活动会话 -> apply/checkpoint -> finish 成功后封存；任何阶段均不发布索引。
/// 不承诺图数据与索引联合提交；图版本关联与最终发布由协调层负责。
/// @to_design：具体后端须声明批次身份/内容校验、源位置编码及恢复保留期；
/// 当前没有默认批次或持久化格式，不宣称所有会话都可跨进程恢复。
pub trait AsyncIndexBuildSession: Send {
    /// 完整批次，必须携带稳定批次身份、前置/结束源位置及有序变更。
    /// 节点/边角色、模型和字段类型由具体类型约束，不使用统一无类型 Value。
    type Batch: IndexBuildBatch;
    /// 包含业务属性的目标源版本，与批次 Position 一起用于封存校验。
    type DataVersion: Sync;
    /// 后端验证的进度令牌，关联配置、基础代际、源快照/日志位置及暂存资源。
    /// 可包含借用，不强制 static 或序列化；后端声明其是否支持跨进程保存。
    type Checkpoint: IndexBuildCheckpoint<
        Context = Self::Context,
        Generation = Self::Generation,
        Position = <Self::Batch as IndexBuildBatch>::Position,
    >;
    /// 同一构建的来源、历史分支、配置修订及角色身份；恢复时必须验证其值。
    type Context: Eq + Sync;
    /// 基础与准备结果使用的索引代际类型，不允许恢复中切换历史。
    type Generation: Sync;
    /// 完整未发布的新集合/代际，其元数据类型与输入、检查点一致。
    type Prepared: PreparedIndex<
        Context = Self::Context,
        Generation = Self::Generation,
        DataVersion = Self::DataVersion,
        Position = <Self::Batch as IndexBuildBatch>::Position,
    >;
    /// # 用途
    /// self 为当前构建会话；返回校验后的上下文身份，不做 I/O、不修改状态。
    fn context(&self) -> &Self::Context;
    /// 校验、暂存写入、持久化、源位置缺口或会话失效错误。
    type Error;

    /// # 用途
    /// self 为未封存会话；batch 借用覆盖调用，调用方保留批次以处理取消重试。
    /// 成功表示整批在私有构建状态中完成应用；不等于发布或 checkpoint 持久化。
    /// 同一批次身份和内容重试必须幂等；身份冲突、位置缺口或乱序须报错。
    /// Pending 被取消时可能已写入；后续方法须先解决在途批次，不得重复生效或
    /// 跳过变更。可通过同批次重试或 checkpoint 恢复解决，无法确定时明确报错。
    /// Err 不允许直接假定可重试或零写入；未恢复一致状态前不得 finish 发布材料。
    fn apply<'a>(
        &'a mut self,
        batch: &'a Self::Batch,
    ) -> impl Future<Output = Result<(), Self::Error>> + Send + 'a;

    /// # 用途
    /// self 为未封存会话；先确认所有已接受批次，再保存恢复所需暂存状态。
    /// 成功令牌不得越过已确认状态，恢复后不能丢失令牌之前的变更。
    /// Err/取消不交付新令牌；已有有效令牌的保证及保留期遵循后端契约。
    /// 重复调用可产生不同令牌但不重复应用数据，不改变已发布索引。
    fn checkpoint(&mut self) -> impl Future<Output = Result<Self::Checkpoint, Self::Error>> + Send;

    /// # 用途
    /// self 为完成输入的会话；校验完整性及目标源位置后封存完整未发布代际。
    /// 成功后会话封存，后续 apply/checkpoint/finish 须报状态错误，不重新执行。
    /// 取消或确认失败可能留下已封存资源；会话须保存状态，使重试得到同一逻辑
    /// 结果或明确的恢复错误，不能悄悄重建另一代际。Drop 不发布，远端资源须有
    /// 租约/回收机制；本方法不负责把准备结果与图版本原子发布。
    /// target 指定目标数据版本及输入结束位置；须与全部已确认批次一致，
    /// 后端还须验证快照完整/日志事务闭合，位置相等本身不足以证明输入完整。
    fn finish<'a>(
        &'a mut self,
        target: &'a IndexBuildTarget<Self::DataVersion, <Self::Batch as IndexBuildBatch>::Position>,
    ) -> impl Future<Output = Result<Self::Prepared, Self::Error>> + Send + 'a;
}
