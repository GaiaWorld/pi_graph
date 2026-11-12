//! 索引后端的异步检索与离线构建能力；不依赖图必须驻留内存。
use crate::{AsyncIndexBuildSession, IndexBuildBase, IndexBuildBatch, PreparedIndex};
use graph_core::{AsyncCursor, GraphBase};
use std::future::Future;
use std::hash::Hash;

/// 类型化索引检索能力；Q 可使用 graph-query 的 Equal/Range 等条件描述。
/// 实现只需支持其实际可执行的 Q，不因本协议就支持完整组合查询。
/// self 必须代表与图读取兼容的固定索引视图；索引发布代际、数据版本或租约
/// 不兼容时必须报错，不能把缺失索引、落后索引或损坏索引当作空匹配。
/// 这是候选检索而非最终图查询：可包含待复核项，但不能漏掉该条件的真实匹配。
/// 索引不决定过滤图的可见性；查询执行层负责可见性、属性复核与组合条件。
pub trait AsyncIndexLookup<Q: ?Sized>: Sync {
    /// 完整元素身份；节点/边角色由具体索引类型约束，不能以槽位代替代际 ID。
    type Id: Copy + Eq + Hash + Send;
    /// 准备、读取、能力不支持或索引版本不可用的错误。
    type Error;
    /// 借用索引视图与查询的候选 ID 游标；同一身份至多交付一次，不承诺顺序。
    type Cursor<'a>: AsyncCursor<Item = Self::Id, Error = Self::Error>
    where
        Self: 'a,
        Q: 'a;
    /// # 用途
    /// self 为当前索引读视图；query 借用持续到返回游标结束。
    /// 成功返回完整候选流，无匹配为空流；索引不可用/不支持须返回 Err，
    /// 由查询执行层决定是否能在同一读取状态下退回扫描，索引层不静默回退。
    /// 准备与逐项推进均可等待 I/O，不强制全量加载；逐项错误/取消遵循 AsyncCursor。
    /// 不修改图或已发布索引；允许有界缓存及预取，不自动 spawn 或绑定运行时。
    /// 取消准备不交付游标，后端负责临时资源释放及远端资源的有界回收。
    fn lookup<'a>(
        &'a self,
        query: &'a Q,
    ) -> impl Future<Output = Result<Self::Cursor<'a>, Self::Error>> + Send + 'a;
}

/// 可等待数据读取和索引写入的离线构建能力，与同步 IndexCollection 并存。
/// 构建结果尚未发布；此协议不是图写入与远端索引之间的分布式事务。
/// @to_design：异步数据枚举、集合角色绑定及联合发布接口仍待设计，
/// 当前没有具体后端实现，也不用于同步 IndexedGraph 的构造或重建。
pub trait AsyncIndexCollection<G: GraphBase + Sync>: PreparedIndex + Sized {
    /// 异步构建失败，包括数据读取、索引写入或版本失效。
    type Error;
    /// 可共享借用的完整构建配置，不保存指向运行索引内容的自引用。
    type Config: Sync;
    // 构建上下文、代际、位置及数据版本统一继承 PreparedIndex，避免重复声明。
    /// 关联构建会话；Prepared 是本集合，源图/配置借用不得超过会话生命周期。
    type Session<'a>: AsyncIndexBuildSession<
        Prepared = Self,
        Error = Self::Error,
        Context = Self::Context,
        Generation = Self::Generation,
        DataVersion = Self::DataVersion,
        Batch: IndexBuildBatch<Position = Self::Position>,
    >
    where
        Self: 'a,
        G: 'a;
    /// # 用途
    /// graph 是稳定的构建源/变更上下文；config 是完整配置；base 指定从空或
    /// 已有代际开始。成功建立私有暂存会话，不能修改原有已发布代际。
    /// 后端校验 base 与 graph/配置/源位置兼容，失败返回 Err，不返回半建会话。
    /// 取消准备不发布；临时与远端资源由后端有界回收。
    fn begin_build<'a>(
        graph: &'a G,
        config: &'a Self::Config,
        base: IndexBuildBase<Self::Generation>,
    ) -> impl Future<Output = Result<Self::Session<'a>, Self::Error>> + Send + 'a
    where
        Self: 'a;
    /// # 用途
    /// graph/config 必须与 checkpoint 的源、基础代际及配置匹配。
    /// 成功恢复确认位置处的私有会话；过期、资源缺失或不兼容必须报错，不能
    /// 默默从空重建。返回 Err/取消不发布；检查点是否可重复恢复由后端声明，
    /// 但必须防止两个恢复会话冲突写入同一暂存资源。
    fn resume_build<'a>(
        graph: &'a G,
        config: &'a Self::Config,
        checkpoint: <Self::Session<'a> as AsyncIndexBuildSession>::Checkpoint,
    ) -> impl Future<Output = Result<Self::Session<'a>, Self::Error>> + Send + 'a
    where
        Self: 'a;
    /// # 用途
    /// 全量构建便捷入口，语义等同从 Empty 会话分批读取全部输入后 finish。
    /// graph 为构建期间稳定的读视图；config 为类型化配置。
    /// 成功只返回完整未发布的新集合，不修改原图或原有已发布索引。
    /// Err 或取消不发布部分索引；后端负责暂存文件/远端资源的有界回收。
    /// 创建数据版本与索引代际的原子发布由上层协调，不能在此隐式替换现有索引。
    fn build<'a>(
        graph: &'a G,
        config: &'a Self::Config,
    ) -> impl Future<Output = Result<Self, Self::Error>> + Send + 'a
    where
        Self: 'a;
}
