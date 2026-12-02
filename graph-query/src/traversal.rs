//! 可组合查询的同步与异步推进协议；结果表示位于 traversal_item。
use crate::traversal_item::Traverser;
use std::future::Future;

/// # 用途
/// 按需推进绑定同一读取视图的同步查询，供多跳与子查询组合器使用。
/// 不替代按节点去重的 Walker；每条查询结果保留自身来源和上下文。
/// 同一执行对象不得切换读取视图，调用方须遵守后端的拓扑与属性一致性要求。
/// 首次错误或正常耗尽后持续耗尽，不自动重试；不承诺用户 panic 后恢复。
pub trait Traversal {
    /// 当前结果位置；节点步骤使用 NodePosition，边步骤使用 EdgePosition。
    type Position;
    /// 每条结果拥有的上下文，不无条件要求 Clone 或 Send。
    type Context;
    /// 准备、读取或回调的执行错误；不会失败的源使用 Infallible。
    type Error;

    /// # 用途
    /// self 是当前查询状态，始终对应创建时的同一读取视图。
    /// 返回 Ok(Some) 交付下一条结果；Ok(None) 表示正常或错误后的耗尽。
    /// 首次失败返回 Err，报告前终止执行并释放在途读取及子查询资源。
    /// 保持输入及后端邻接顺序；子查询先处理完当前输入，再处理下一条。
    /// 不默认并发、不自动去重；单次调用可能消费多条被过滤的上游结果。
    /// 推进本身不授予写入能力，回调副作用不因失败回滚。
    fn next(&mut self) -> Result<Option<Traverser<Self::Position, Self::Context>>, Self::Error>;
}

/// # 用途
/// 与 Traversal 共用结果及错误语义的异步查询协议，不绑定执行器。
/// 执行状态须拥有跨 await 所需的当前输入、子查询、待交付结果及在途读取。
/// 取消 Pending 的 next 后可以继续，不漏交付；取消不要求整步回滚或撤销远端请求。
/// 已就绪结果必须在同一次 poll 中交付或保存在执行状态，不能留在被丢弃的外层 Future。
/// 同一对象一次仅允许一个推进；首次 Err 或 None 后持续耗尽，不自动重试。
/// 外层推进被取消后，已启动的异步回调不得因恢复而重新调用；回调操作须被状态持有。
/// Drop 释放本地资源，远端请求与租约的有界回收遵循后端契约。
pub trait AsyncTraversal: Send {
    /// 当前结果位置；与同步查询使用相同类型化位置表示。
    type Position: Send;
    /// 随结果传播的上下文；异步执行要求 Send，分叉时才额外要求 Clone。
    type Context: Send;
    /// 准备、读取或异步回调错误；不会失败的源使用 Infallible。
    type Error;

    /// # 用途
    /// self 始终绑定创建时的同一读取视图，不接收可替换的图参数。
    /// 返回语义、顺序和错误后状态与 Traversal::next 相同。
    /// 首次 Err 报告前终止并释放活动子查询及本地读取资源，不把错误当作无匹配。
    /// 取消 Pending 时保留已消费的输入和未交付结果；恢复时从已有进度继续。
    /// 读取可有后端约定的有界预取，但不默认并发处理不同输入。
    /// 回调产生的外部副作用不承诺回滚或恰好一次远端提交。
    fn next(
        &mut self,
    ) -> impl Future<Output = Result<Option<Traverser<Self::Position, Self::Context>>, Self::Error>> + Send;
}
