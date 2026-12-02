//! 可失败业务转换；异步回调接收拥有型输入，避免借用执行对象的自引用 Future。
#[path = "traversal_callback_inner.rs"]
mod traversal_callback_inner;
use crate::{AsyncTraversal, Traversal, TraversalError, TraversalView, Traverser};
use graph_core::GraphBase;
use std::future::Future;
use std::pin::Pin;

/// # 用途
/// 保持位置类型的可失败同步过滤转换，可改变上下文类型，不隐式克隆输入。
pub struct TryFilterMap<'g, G: GraphBase + ?Sized, T, F> {
    /// 从上游继承的同一读取视图。
    view: &'g G,
    /// 尚未终止的上游与回调；终止时整体释放。
    active: Option<(T, F)>,
}

/// 异步业务处理阶段；Future 自己拥有当前输入，不借用回调对象或执行对象。
enum CallbackStep<U: Future> {
    /// 可以从上游取得下一条输入。
    Ready,
    /// 已调用回调；取消外层 next 后继续轮询同一 Future。
    Pending {
        /// 固定地址的回调 Future，拥有输入及其资源，允许借用外部视图。
        operation: Pin<Box<U>>,
    },
    /// 正常耗尽或已报告错误，不再执行回调。
    Finished,
}

/// # 用途
/// 可 await 的串行过滤转换，回调完成前不消费下一条输入。
/// 保持位置类型但允许返回同一视图中的另一身份；业务读取 Guard 不由查询自动保存。
pub struct AwaitFilterMap<'g, G: GraphBase + ?Sized, T, F, U: Future> {
    /// 从上游继承的同一外部读取视图。
    view: &'g G,
    /// 尚未终止的上游及回调构造器。
    active: Option<(T, F)>,
    /// 取消安全的业务处理阶段，Future 拥有已消费输入。
    step: CallbackStep<U>,
}

/// # 用途
/// upstream 为链级 E 查询；callback 消费当前结果，可读取 view 并返回转换后的结果。
/// Ok(Some) 交付，Ok(None) 仅跳过当前结果，Err(E) 包装为 Execution 后终止。
/// 返回位置必须属于同一 view；不自动验证回调生成的身份，不要求上下文 Clone。
/// 创建不读取；回调失败不回滚已发生的外部副作用，panic 后不保证恢复。
pub fn try_filter_map<'g, G, T, F, D, E>(upstream: T, callback: F) -> TryFilterMap<'g, G, T, F>
where
    G: GraphBase + ?Sized + 'g,
    T: Traversal<Error = TraversalError<E>> + TraversalView<'g, Graph = G>,
    F: FnMut(
        &'g G,
        Traverser<T::Position, T::Context>,
    ) -> Result<Option<Traverser<T::Position, D>>, E>,
{
    traversal_callback_inner::try_filter_map(upstream, callback)
}

/// # 用途
/// upstream 为异步查询；callback 接收固定 view 及拥有型结果，返回可 await 的 Send Future。
/// Future 可借用外部 view，但不能借用传入局部参数或 callback 自身；可用 async move 转移输入。
/// Ok(Some) 交付，Ok(None) 跳过但不剪枝；Err(E) 包装成 Execution 并终止。
/// 返回身份必须属于同一视图，属性读取错误由回调显式映射到链级 E。
/// 创建不读取；每个输入只构造一次操作，Pending 取消后恢复同一 Future。
/// 不并发处理输入，不保证副作用回滚或远端提交恰好一次。
pub fn await_filter_map<'g, G, T, F, U, D, E>(
    upstream: T,
    callback: F,
) -> AwaitFilterMap<'g, G, T, F, U>
where
    G: GraphBase + Sync + ?Sized + 'g,
    T: AsyncTraversal<Error = TraversalError<E>> + TraversalView<'g, Graph = G>,
    F: FnMut(&'g G, Traverser<T::Position, T::Context>) -> U + Send,
    U: Future<Output = Result<Option<Traverser<T::Position, D>>, E>> + Send,
    D: Send,
{
    traversal_callback_inner::await_filter_map(upstream, callback)
}

impl<'g, G, T, F, D, E> Traversal for TryFilterMap<'g, G, T, F>
where
    G: GraphBase + ?Sized + 'g,
    T: Traversal<Error = TraversalError<E>> + TraversalView<'g, Graph = G>,
    F: FnMut(
        &'g G,
        Traverser<T::Position, T::Context>,
    ) -> Result<Option<Traverser<T::Position, D>>, E>,
{
    type Position = T::Position;
    type Context = D;
    type Error = TraversalError<E>;
    /// # 用途
    /// self 按序执行回调直至交付结果、耗尽或首次错误；终止时释放上游及回调。
    fn next(&mut self) -> Result<Option<Traverser<Self::Position, D>>, Self::Error> {
        // 设计已确认：读取输入并转移至回调；Some 交付，None 继续。
        // 上游错误原样传播，回调错误包装 Execution；终止先清理 active。
        self.next_inner()
    }
}

impl<'g, G, T, F, U, D, E> AsyncTraversal for AwaitFilterMap<'g, G, T, F, U>
where
    G: GraphBase + Sync + ?Sized + 'g,
    T: AsyncTraversal<Error = TraversalError<E>> + TraversalView<'g, Graph = G>,
    F: FnMut(&'g G, Traverser<T::Position, T::Context>) -> U + Send,
    U: Future<Output = Result<Option<Traverser<T::Position, D>>, E>> + Send,
    D: Send,
{
    type Position = T::Position;
    type Context = D;
    type Error = TraversalError<E>;
    /// # 用途
    /// self 保留回调 Future；外层取消不丢输入、不重新调用回调；首次错误后耗尽。
    fn next(
        &mut self,
    ) -> impl Future<Output = Result<Option<Traverser<Self::Position, D>>, Self::Error>> + Send
    {
        // 设计已确认：Ready 拉取上游；结果就绪后同步调用 callback 并立即保存 Pending。
        // Pending 轮询同一 operation；Some 清理操作、转 Ready 并同次 poll 交付。
        // None 清理操作、转 Ready 继续；Err 先释放操作、上游、回调，再报告 Execution。
        // 上游 None 或 Err 同样先转 Finished 并释放资源；Finished 持续耗尽。
        self.next_inner()
    }
}

impl<'g, G: GraphBase + ?Sized + 'g, T, F> TraversalView<'g> for TryFilterMap<'g, G, T, F> {
    type Graph = G;
    /// # 用途
    /// 返回固定视图，不调用业务回调。
    fn view(&self) -> &'g G {
        self.view
    }
}
impl<'g, G: GraphBase + ?Sized + 'g, T, F, U: Future> TraversalView<'g>
    for AwaitFilterMap<'g, G, T, F, U>
{
    type Graph = G;
    /// # 用途
    /// 返回固定视图，不推进业务 Future。
    fn view(&self) -> &'g G {
        self.view
    }
}
