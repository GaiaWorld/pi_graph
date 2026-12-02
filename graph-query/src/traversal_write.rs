//! 两步式批量写入的执行及失败报告；输入须在读取阶段完整选取后提供。
#[path = "traversal_write_inner.rs"]
mod traversal_write_inner;
use std::collections::VecDeque;
use std::future::Future;
use std::pin::Pin;

/// # 用途
/// graph 是选取和写入共用的图；select 在临时共享借用下完整返回目标或选取错误。
/// T 不得借用本次读图引用，但可借外部数据。选取返回 Err 时不调用 apply。
/// 共享借用结束后，apply 按选取顺序借用同一可变图及当前目标，写入结果使用原 WriteReport。
/// 保留重复目标；首错停止，不重试或回滚。select 必须是读取操作；panic 不提供报告。
pub fn select_and_write<G, T, S, A, SE, WE>(
    graph: &mut G,
    select: S,
    apply: A,
) -> Result<WriteReport<T, WE>, SE>
where
    G: ?Sized,
    S: FnOnce(&G) -> Result<Vec<T>, SE>,
    A: FnMut(&mut G, &T) -> Result<(), WE>,
{
    // 设计已确认：共享借用完成全部选取；失败直接返回；成功后独占借用原图，委托批量写入。
    traversal_write_inner::select_and_write(graph, select, apply)
}

/// # 用途
/// 一次写入失败及其目标；失败目标可能已经部分生效，不自动重试。
#[derive(Debug)]
pub struct WriteFailure<T, E> {
    /// 与提交时相同的目标身份及业务上下文，由异步写入回调归还。
    pub target: T,
    /// 后端错误，负责说明失败目标的生效或不确定状态。
    pub error: E,
}

/// # 用途
/// 整批写入的完成或首错报告，保留未启动目标的原顺序。
#[derive(Debug)]
pub struct WriteReport<T, E> {
    /// 已明确返回成功的写入次数，不包含失败目标；重复身份分别计数。
    pub completed: usize,
    /// 首个失败；None 表示全部成功，此时 remaining 必须为空。
    pub failure: Option<WriteFailure<T, E>>,
    /// 尚未启动的目标，不包含失败目标；不能据此判断失败目标是否生效。
    pub remaining: VecDeque<T>,
}

/// 在途写入唯一拥有目标；Future 只在执行对象被丢弃或操作完成时释放。
enum WriteStep<U: Future> {
    /// 可启动下一个目标。
    Ready,
    /// 当前写入已创建，不因取消等待而重建。
    Pending {
        /// 写入成功消费目标，失败必须通过 WriteFailure 归还目标。
        operation: Pin<Box<U>>,
    },
    /// 报告已经交付，后续 run 返回 None，不重新执行。
    Finished,
}

/// # 用途
/// 按序执行已完整选取的目标，允许取消 run 的等待后恢复同一在途写入。
/// 不持有查询或读取视图；后端写入句柄可由 callback 捕获。
pub struct AsyncWriteBatch<T, F, U: Future> {
    /// 未启动目标及回调，报告交付时转移目标并释放回调。
    active: Option<(VecDeque<T>, F)>,
    /// 已返回成功的写入次数，启动时不增加。
    completed: usize,
    /// 在途写入与报告交付终止状态。
    step: WriteStep<U>,
}

/// # 用途
/// targets 为已经选好的拥有型目标，apply 为按序执行的同步写入闭包。
/// apply 借用当前目标，成功返回 Ok，失败返回 E；必须使用后端公开能力维护索引。
/// 目标失效应由 apply 返回错误；不静默跳过、不隐式去重、不保证回滚。
/// 首错返回报告及未启动目标，空输入返回零成功且无失败；panic 后不提供报告。
/// targets 若仍借用原图，将不能同时通过 apply 独占借用该图，调用方须先释放读取借用。
pub fn write_batch<T, F, E>(targets: Vec<T>, apply: F) -> WriteReport<T, E>
where
    F: FnMut(&T) -> Result<(), E>,
{
    // 设计已确认：依序取目标调用 apply；Ok 增加成功数。
    // 首个 Err 保存当前目标与错误，将未启动目标按原顺序交付；全成功返回空剩余。
    traversal_write_inner::write_batch(targets, apply)
}

/// # 用途
/// targets 为已完整选取的拥有型目标；apply 消费目标，构造拥有该目标的 Send Future。
/// 成功返回 Ok(())；失败返回 WriteFailure 并归还原目标，无需目标或上下文 Clone。
/// Future 不得借用 apply 自身或局部输入参数，应通过 async move 持有目标及可共享写入句柄。
/// 创建只保存输入，不执行写入；目标失效与索引维护责任同 write_batch。
/// 需要独占可变句柄跨 await 的后端应由调用方使用其会话/事务接口，不强造自引用借用。
pub fn async_write_batch<T, F, U, E>(targets: Vec<T>, apply: F) -> AsyncWriteBatch<T, F, U>
where
    T: Send,
    F: FnMut(T) -> U + Send,
    U: Future<Output = Result<(), WriteFailure<T, E>>> + Send,
{
    traversal_write_inner::async_write_batch(targets, apply)
}

impl<T, F, U, E> AsyncWriteBatch<T, F, U>
where
    T: Send,
    F: FnMut(T) -> U + Send,
    U: Future<Output = Result<(), WriteFailure<T, E>>> + Send,
{
    /// # 用途
    /// self 持有整批执行状态；首次完成或失败返回 Some(报告)，之后持续返回 None。
    /// 取消 Pending 等待不丢在途写入和成功计数，重调 run 继续同一 Future。
    /// Drop 整个对象放弃剩余目标，远端在途写入可能仍生效；不自动重试或回滚。
    /// 首错报告后不自动执行剩余目标；由调用方依据错误的生效语义决定后续操作。
    pub fn run(
        &mut self,
    ) -> impl Future<Output = Option<WriteReport<T, E>>> + Send + use<'_, T, F, U, E> {
        // 设计已确认：Ready 从剩余队列取目标，同步构造 Future 并保存 Pending 再等待。
        // Pending 成功只增加 completed 一次并转 Ready；失败组装报告并转 Finished。
        // 队列空组装全成功报告；交付前释放 callback，剩余队列移入报告。
        // 报告就绪和交付在同一次 poll 完成；Finished 持续 None。
        self.run_inner()
    }
}
