//! 结果流控制；停止仅限本操作，不跨子查询作用域。
#[path = "traversal_control_inner.rs"]
mod traversal_control_inner;
use crate::{AsyncTraversal, Traversal, TraversalView, Traverser};
use graph_core::GraphBase;
use std::future::Future;

/// # 用途
/// 保存可恢复的异步判定；一次只处理一个输入，位置与在途操作由步骤拥有。
pub struct AwaitControlled<'g, G: GraphBase + ?Sized, T: AsyncTraversal, F, U> {
    /// 整段查询绑定的原读取视图。
    view: &'g G,
    /// 上游和回调构造器；终止时释放，None 表示永久耗尽。
    active: Option<(T, F)>,
    /// 当前原位置及固定的业务 Future；None 表示没有在途判定。
    pending: Option<(T::Position, std::pin::Pin<Box<U>>)>,
}

impl<'g, G: GraphBase + ?Sized + 'g, T: AsyncTraversal, F, U> TraversalView<'g>
    for AwaitControlled<'g, G, T, F, U>
{
    type Graph = G;
    /// # 用途
    /// 返回绑定的固定视图，不推进上游或判定。
    fn view(&self) -> &'g G {
        self.view
    }
}

/// # 用途
/// upstream 是固定视图查询；decide 借该视图和当前项的位置、消费上下文。
/// 位置借用只用于构造 Future；异步体可带走复制的 ID 并借外部视图或会话。
/// 回调自行读取对象及处理缺失，返回动作和上下文；Err 使用链级错误并终止。
/// 创建不推进；取消 next 保留同一在途操作，不重调 decide；Drop 不回滚外部副作用。
pub(crate) fn await_control_results<'g, G, T, F, U>(
    upstream: T,
    decide: F,
) -> AwaitControlled<'g, G, T, F, U>
where
    G: GraphBase + Sync + ?Sized + 'g,
    T: AsyncTraversal + TraversalView<'g, Graph = G>,
    F: FnMut(&'g G, &T::Position, T::Context) -> U + Send,
    U: Future<Output = Result<(ResultControl, T::Context), T::Error>> + Send,
{
    traversal_control_inner::await_control_results(upstream, decide)
}

impl<'g, G, T, F, U> AsyncTraversal for AwaitControlled<'g, G, T, F, U>
where
    G: GraphBase + Sync + ?Sized + 'g,
    T: AsyncTraversal + TraversalView<'g, Graph = G>,
    F: FnMut(&'g G, &T::Position, T::Context) -> U + Send,
    U: Future<Output = Result<(ResultControl, T::Context), T::Error>> + Send,
{
    type Position = T::Position;
    type Context = T::Context;
    type Error = T::Error;
    /// # 用途
    /// self 串行推进上游及当前判定；输出保留原位置和回调返回的上下文。
    /// 停止只作用于本段；首错原样报告一次并永久耗尽。取消等待保留同一 Future。
    fn next(
        &mut self,
    ) -> impl Future<Output = Result<Option<Traverser<T::Position, T::Context>>, T::Error>> + Send
    {
        // 设计已确认：优先等待 pending；无 pending 才拉上游，得到输入后立即保存位置及 decide Future。
        // Pending 不重调；Keep 交付，Skip 继续，Stop 释放并耗尽，KeepAndStop 释放后交付一次。
        // 上游 Err/None 或判定 Err 清空状态，按原结果终止，不预取或重试。
        self.await_next_inner()
    }
}

/// # 用途
/// 控制普通结果流的交付及终止，不控制上游内部的邻接展开。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ResultControl {
    /// 交付当前结果并继续。
    Keep,
    /// 不交付当前结果，继续拉取下一条；不代表剪枝。
    Skip,
    /// 释放本操作上游并结束，不交付当前结果。
    Stop,
    /// 释放本操作上游，交付当前结果一次，之后持续耗尽。
    KeepAndStop,
}

/// # 用途
/// 控制递归候选的输出、后继展开及本次递归操作的终止。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExpandControl {
    /// 独立指定当前结果输出和后继展开。
    Continue {
        /// true 交付当前结果，false 只影响输出不影响是否继续展开。
        emit: bool,
        /// true 且未达最大跳数时创建后继子查询；false 剪掉当前分支。
        descend: bool,
    },
    /// 结束整个当前递归操作，清空其全部栈与上游，不跨外层子查询传播。
    Stop {
        /// true 交付当前结果作为最后一条，false 不交付。
        emit: bool,
    },
}

/// # 用途
/// 保持原位置并允许修改当前项上下文的结果流控制，终止时释放上游与判定闭包。
pub struct Controlled<'g, G: GraphBase + ?Sized, T, F> {
    /// 从上游继承的固定读取视图。
    view: &'g G,
    /// 上游与同步判定闭包；None 表示永久耗尽。
    active: Option<(T, F)>,
}
impl<'g, G: GraphBase + ?Sized + 'g, T, F> TraversalView<'g> for Controlled<'g, G, T, F> {
    type Graph = G;
    /// # 用途
    /// 返回绑定视图，不推进或执行判定。
    fn view(&self) -> &'g G {
        self.view
    }
}
/// # 用途
/// upstream 为结果流，decide 借用原位置和当前项的可变上下文并返回控制动作。
/// 创建不读取；Stop 或 KeepAndStop 在返回前释放上游，不再向上游请求结果。
/// 不能撤销上游已经读取的邻接；嵌套在子查询时仅终止该子查询的本段流。
/// 判定为同步闭包，不 await；错误原样传播一次后永久耗尽。
pub fn control_results<'g, G, T, F>(upstream: T, decide: F) -> Controlled<'g, G, T, F>
where
    G: GraphBase + ?Sized + 'g,
    T: Traversal + TraversalView<'g, Graph = G>,
    F: FnMut(&T::Position, &mut T::Context) -> ResultControl,
{
    traversal_control_inner::control_results(upstream, decide)
}
impl<'g, G, T, F> Traversal for Controlled<'g, G, T, F>
where
    G: GraphBase + ?Sized + 'g,
    T: Traversal + TraversalView<'g, Graph = G>,
    F: FnMut(&T::Position, &mut T::Context) -> ResultControl,
{
    type Position = T::Position;
    type Context = T::Context;
    type Error = T::Error;
    /// # 用途
    /// self 依次判定上游结果；终止或错误时先释放 active，再交付最终状态。
    /// 异步 Pending 沿用上游取消安全状态，同步判定不新增挂起点。
    fn next(&mut self) -> Result<Option<Traverser<T::Position, T::Context>>, T::Error> {
        // 设计已确认：取到当前项后仅调用一次 decide；Keep 交付修改后的项，Skip 丢弃；Stop 清理并结束，KeepAndStop 清理后交付修改后的项一次。
        // 上游 None 或 Err 清理后返回；后续持续耗尽，不重新调用判定。
        self.next_inner()
    }
}
/// # 用途
/// upstream 为结果流，decide 借用原位置和当前项的可变上下文并返回控制动作。
/// 创建不读取；Stop 或 KeepAndStop 在返回前释放上游，不再向上游请求结果。
/// 不能撤销上游已经读取的邻接；嵌套在子查询时仅终止该子查询的本段流。
/// 判定为同步闭包，不 await；错误原样传播一次后永久耗尽。
pub fn async_control_results<'g, G, T, F>(upstream: T, decide: F) -> Controlled<'g, G, T, F>
where
    G: GraphBase + Sync + ?Sized + 'g,
    T: AsyncTraversal + TraversalView<'g, Graph = G>,
    F: FnMut(&T::Position, &mut T::Context) -> ResultControl + Send,
{
    traversal_control_inner::async_control_results(upstream, decide)
}
impl<'g, G, T, F> AsyncTraversal for Controlled<'g, G, T, F>
where
    G: GraphBase + Sync + ?Sized + 'g,
    T: AsyncTraversal + TraversalView<'g, Graph = G>,
    F: FnMut(&T::Position, &mut T::Context) -> ResultControl + Send,
{
    type Position = T::Position;
    type Context = T::Context;
    type Error = T::Error;
    /// # 用途
    /// self 依次判定上游结果；终止或错误时先释放 active，再交付最终状态。
    /// 异步 Pending 沿用上游取消安全状态，同步判定不新增挂起点。
    fn next(
        &mut self,
    ) -> impl Future<Output = Result<Option<Traverser<T::Position, T::Context>>, T::Error>> + Send
    {
        // 设计已确认：取到当前项后仅调用一次 decide；Keep 交付修改后的项，Skip 丢弃；Stop 清理并结束，KeepAndStop 清理后交付修改后的项一次。
        // 上游 None 或 Err 清理后返回；后续持续耗尽，不重新调用判定。
        self.async_next_inner()
    }
}
