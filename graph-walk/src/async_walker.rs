//! 持有固定读取视图的异步遍历壳；设计声明已落地，配对芯尚未实现。
#[path = "async_walker_inner.rs"]
mod async_walker_inner;

use graph_core::AsyncOutNeighbors;
use std::collections::{HashSet, VecDeque};
use std::future::Future;
use std::pin::Pin;

impl<'g, G: AsyncOutNeighbors + ?Sized + 'g> AsyncBfs<'g, G> {
    /// # 用途
    /// self 为绑定稳定视图的 BFS；只返回原视图，不推进或读取邻接。
    pub fn view(&self) -> &'g G {
        self.view
    }
}
impl<'g, G: AsyncOutNeighbors + ?Sized + 'g> AsyncDfs<'g, G> {
    /// # 用途
    /// self 为绑定稳定视图的 DFS；只返回原视图，不推进或改变顺序。
    pub fn view(&self) -> &'g G {
        self.view
    }
}

/// 遍历对象自行保存读取视图；推进不接受可被替换的图参数。
/// 丢弃 Pending 的推进 Future 后可继续且不漏交付；首次 Err 后持续耗尽。
/// 不修改图；拓扑须固定，版本或租约失效返回终止错误。
pub trait AsyncWalker: Send {
    /// 当前固定视图的节点身份。
    type NodeId;
    /// 邻接创建、推进或一致性校验失败。
    type Error;
    /// # 用途
    /// self 为当前遍历状态；返回下一身份、耗尽或首次终止错误。
    /// 每个可达节点最多交付一次，不自动重试；取消保留进度而非整步回滚。
    fn next(&mut self) -> impl Future<Output = Result<Option<Self::NodeId>, Self::Error>> + Send;
}

/// 尚未完成的邻接创建由 Walker 持有，避免取消外层 next 后丢失操作。
type Opening<'g, G> = Pin<
    Box<
        dyn Future<
                Output = Result<
                    <G as AsyncOutNeighbors>::Cursor<'g>,
                    <G as AsyncOutNeighbors>::Error,
                >,
            > + Send
            + 'g,
    >,
>;

/// BFS 当前展开状态；队列中的当前节点移入本状态直至交付。
enum BfsStep<'g, G: AsyncOutNeighbors + ?Sized + 'g> {
    /// 尚未取下一个队首。
    Idle,
    /// 等待创建游标；Future 不借用 Walker 自身。
    Opening {
        /// 该步尚未向调用方交付的节点。
        node: G::NodeId,
        /// 借用外部读取视图的创建操作。
        pending: Opening<'g, G>,
    },
    /// 按页消费当前节点的邻接。
    Reading {
        /// 展开完成后才交付的节点。
        node: G::NodeId,
        /// 保留分页位置和取消安全状态的游标。
        cursor: G::Cursor<'g>,
    },
    /// 正常耗尽或已经报告一次错误，不再读取。
    Finished,
}

/// 正向广度优先；发现时标记入队，邻接全部展开后交付当前节点。
/// 队列与 visited 可随图增长；读取视图须保持拓扑稳定。
/// 仅返回身份，不读取节点业务数据；调用方可在同一 view 上使用 AsyncNodeAccess。
/// 节点读取失败不修改本遍历状态，重试或停止由调用方决定。
pub struct AsyncBfs<'g, G: AsyncOutNeighbors + ?Sized + 'g> {
    /// 调用方持有的稳定读取视图，不拥有该视图。
    view: &'g G,
    /// 已发现且等待展开的身份，按先进先出处理。
    queue: VecDeque<G::NodeId>,
    /// 已发现身份，避免环与平行边重复入队。
    visited: HashSet<G::NodeId>,
    /// 当前展开及终止状态；包含取消后恢复所需资源。
    step: BfsStep<'g, G>,
}

impl<'g, G> AsyncBfs<'g, G>
where
    G: AsyncOutNeighbors + ?Sized,
    G::NodeId: Send,
{
    /// # 用途
    /// view 为整次遍历的稳定读取视图；start 必须是其有效节点。
    /// 仅初始化状态，不读取邻接、不验证起点、不修改图。
    pub fn new(view: &'g G, start: G::NodeId) -> Self {
        Self::bfs_new_inner(view, start)
    }
}

impl<G> AsyncWalker for AsyncBfs<'_, G>
where
    G: AsyncOutNeighbors + ?Sized,
    G::NodeId: Send,
{
    type NodeId = G::NodeId;
    type Error = G::Error;

    /// # 用途
    /// self 须始终保留同一稳定 view；按正向邻接保持 BFS 层序。
    /// 邻接失败报告一次 Err 后终止；取消不得丢弃当前节点或跳过邻居。
    fn next(&mut self) -> impl Future<Output = Result<Option<Self::NodeId>, Self::Error>> + Send {
        // 设计已确认：Idle 取队首 -> 保存 Opening -> 保存 Reading。
        // 逐项读取邻接，首次发现则标记入队；所有跨 await 进度保存在 self。
        // 邻接耗尽后恢复 Idle 并返回当前节点；队列空则 Finished。
        // 任一读取 Err 先进入 Finished、释放在途资源，再报告错误一次。
        self.bfs_next_inner()
    }
}

/// DFS 的一层祖先状态，子树结束后继续消费本层游标。
struct DfsFrame<'g, G: AsyncOutNeighbors + ?Sized + 'g> {
    /// 已交付的祖先节点，标识该邻接所属节点。
    node: G::NodeId,
    /// 下一条未处理的邻接位置；每层可能持有分页缓存。
    cursor: G::Cursor<'g>,
}

/// DFS 下一次推进所处阶段，不以暂存 Future 借用自身。
enum DfsStep<'g, G: AsyncOutNeighbors + ?Sized + 'g> {
    /// 已发现但尚未创建邻接游标的节点；未向调用方交付。
    Discovered {
        /// 下一个按前序交付的节点。
        node: G::NodeId,
    },
    /// 为新发现节点创建邻接游标，完成后压入帧并交付节点。
    Opening {
        /// 尚未交付的节点身份。
        node: G::NodeId,
        /// 取消后继续的创建操作。
        pending: Opening<'g, G>,
    },
    /// 从最深帧读取下一个邻居，耗尽则回退父层。
    Descending,
    /// 已耗尽或已报告一次读取错误。
    Finished,
}

/// 正向深度优先前序遍历；首次发现时标记，按邻接顺序立即下降。
/// 与现有同步 Dfs 的逆序兄弟遍历不同；每层保留一个邻接游标。
/// 活跃游标数为 O(深度)，visited 与各层分页缓存额外占用内存。
pub struct AsyncDfs<'g, G: AsyncOutNeighbors + ?Sized + 'g> {
    /// 支持多个存活游标的同一稳定读取视图。
    view: &'g G,
    /// 已交付且子树尚未处理完的祖先帧，末项最深。
    frames: Vec<DfsFrame<'g, G>>,
    /// 已发现身份，防止环和平行边造成重复下降。
    visited: HashSet<G::NodeId>,
    /// 待交付节点、游标创建及终止状态。
    step: DfsStep<'g, G>,
}

impl<'g, G> AsyncDfs<'g, G>
where
    G: AsyncOutNeighbors + ?Sized,
    G::NodeId: Send,
{
    /// # 用途
    /// view 为支持多游标的稳定读取视图；start 必须是其有效节点。
    /// 仅初始化已发现起点，不读取邻接、不验证存在性、不修改图。
    pub fn new(view: &'g G, start: G::NodeId) -> Self {
        Self::dfs_new_inner(view, start)
    }
}

impl<G> AsyncWalker for AsyncDfs<'_, G>
where
    G: AsyncOutNeighbors + ?Sized,
    G::NodeId: Send,
{
    type NodeId = G::NodeId;
    type Error = G::Error;

    /// # 用途
    /// self 在同一稳定 view 上按正向邻接作前序 DFS。
    /// 创建邻接成功并保存帧后交付节点；创建失败时不交付该节点。
    /// 取消保留父层游标及未交付身份；读取失败报告一次后终止。
    fn next(&mut self) -> impl Future<Output = Result<Option<Self::NodeId>, Self::Error>> + Send {
        // 设计已确认：Discovered 保存 Opening；完成后压帧、转 Descending 并交付。
        // Descending 从栈顶游标读邻居；新身份先标记，再转 Discovered。
        // 重复邻居跳过；游标耗尽弹帧并回退；帧全空则 Finished。
        // 任一创建或推进 Err 先释放所有帧并 Finished，再报告错误一次。
        self.dfs_next_inner()
    }
}
