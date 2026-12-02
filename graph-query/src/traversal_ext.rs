//! 链式语法入口；仅委托现有公开组合器，行为契约以对应操作为单一来源。
use crate::{AsyncTraversal, Traversal, TraversalView};
use graph_core::{
    AsyncEdgeEndpoints, AsyncInEdges, AsyncOutEdges, EdgeEndpoints, GraphBase, InEdges, OutEdges,
};
use std::future::Future;

/// # 用途
/// 同步查询的链式入口；不增加状态，不改变底层组合器的错误、顺序及取消契约。
/// 'g 是固定视图生命周期，G 是原视图类型；仅满足对应能力时才可调用移动方法。
pub trait TraversalExt<'g, G>: Traversal + TraversalView<'g, Graph = G> + Sized
where
    G: GraphBase + ?Sized + 'g,
{
    /// # 用途
    /// 消费有限查询 self；compare(candidate, best) 返回 Greater 才换入候选，同分保留先到项。
    /// 上游成功耗尽才交付至多一条原项，保留其位置和上下文；空流无项，首错不交付暂定项。
    /// 构造不推进，不克隆结果、不自动读取元素。
    fn select_by<F>(
        self,
        compare: F,
    ) -> crate::Selected<'g, G, Self, F, Self::Position, Self::Context>
    where
        F: FnMut(
            &crate::Traverser<Self::Position, Self::Context>,
            &crate::Traverser<Self::Position, Self::Context>,
        ) -> std::cmp::Ordering,
    {
        crate::traversal_select::select_by(self, compare)
    }
    /// # 用途
    /// 消费 self；取得首项；空流返回 None，首错原样传播。
    fn first(self) -> Result<Option<crate::Traverser<Self::Position, Self::Context>>, Self::Error> {
        crate::first(self)
    }

    /// # 用途
    /// 消费 self；按交付顺序累积；initial 是初值，fold 是同步累积闭包；首错不交付部分结果。
    fn fold<A, F>(self, initial: A, fold: F) -> Result<A, Self::Error>
    where
        F: FnMut(A, crate::Traverser<Self::Position, Self::Context>) -> A,
    {
        crate::fold(self, initial, fold)
    }

    /// # 用途
    /// 消费 self；用同步 reduce 闭包按序合并完整项；空流返回 None，首错不交付部分结果。
    fn reduce<F>(
        self,
        reduce: F,
    ) -> Result<Option<crate::Traverser<Self::Position, Self::Context>>, Self::Error>
    where
        F: FnMut(
            crate::Traverser<Self::Position, Self::Context>,
            crate::Traverser<Self::Position, Self::Context>,
        ) -> crate::Traverser<Self::Position, Self::Context>,
    {
        crate::reduce(self, reduce)
    }

    /// # 用途
    /// 消费 self 转成标准可失败迭代器；构造不推进，首错仅交付一次。
    fn into_iter(self) -> crate::TraversalIter<Self> {
        crate::traversal_iter(self)
    }

    /// # 用途
    /// 消费 self；inspect 同步观察每个成功项的位置及上下文，原样交付。构造不推进。
    fn probe<F>(self, inspect: F) -> crate::Probe<'g, G, Self, F>
    where
        F: FnMut(&Self::Position, &Self::Context),
    {
        crate::probe(self, inspect)
    }

    /// # 用途
    /// 消费 self；推进时记录成功项的位置及上下文，并原样交付；构造不输出。
    fn debug_results(self) -> crate::Probe<'g, G, Self, fn(&Self::Position, &Self::Context)>
    where
        Self::Position: std::fmt::Debug,
        Self::Context: std::fmt::Debug,
    {
        crate::debug_results(self)
    }
    /// # 用途
    /// 消费 self；decide 借原位置与当前项的可变上下文，决定交付、跳过或停止。
    /// 保留当前视图；停止只作用于本段查询，不再拉取上游。构造不推进。
    fn control_results<F>(self, decide: F) -> crate::Controlled<'g, G, Self, F>
    where
        F: FnMut(&Self::Position, &mut Self::Context) -> crate::ResultControl,
    {
        crate::control_results(self, decide)
    }
    /// # 用途
    /// 消费当前节点流；callback 借当前对象和原上下文，成功后输出 (原上下文, 新值)。
    /// 不克隆上下文或对象；不隐式保存对象，输出不能借用临时对象。不筛选，构造不推进。
    /// 对象缺失报告 MissingNode，回调错误包装为 Execution 并终止。
    fn push_node_context<F, D, E>(
        self,
        callback: F,
    ) -> crate::NodeReadContext<
        'g,
        G,
        Self,
        impl FnMut(
            &<G as graph_core::NodeAccess>::NodeRef<'g>,
            Self::Context,
        ) -> Result<Option<(Self::Context, D)>, E>,
    >
    where
        G: graph_core::NodeAccess,
        Self:
            Traversal<Position = crate::NodePosition<G::NodeId>, Error = crate::TraversalError<E>>,
        F: FnMut(&<G as graph_core::NodeAccess>::NodeRef<'g>, &Self::Context) -> Result<D, E>,
    {
        crate::elements::push_node_context(self, callback)
    }

    /// # 用途
    /// 消费当前节点流；callback 借当前对象和可变上下文，成功后原样交付位置及修改后的上下文。
    /// 不克隆上下文或对象；不隐式保存对象，输出不能借用临时对象。不筛选，构造不推进。
    /// 对象缺失报告 MissingNode，回调错误包装为 Execution 并终止。
    fn mutate_node_context<F, E>(
        self,
        callback: F,
    ) -> crate::NodeReadContext<
        'g,
        G,
        Self,
        impl FnMut(
            &<G as graph_core::NodeAccess>::NodeRef<'g>,
            Self::Context,
        ) -> Result<Option<Self::Context>, E>,
    >
    where
        G: graph_core::NodeAccess,
        Self:
            Traversal<Position = crate::NodePosition<G::NodeId>, Error = crate::TraversalError<E>>,
        F: FnMut(&<G as graph_core::NodeAccess>::NodeRef<'g>, &mut Self::Context) -> Result<(), E>,
    {
        crate::elements::mutate_node_context(self, callback)
    }

    /// # 用途
    /// 消费当前边流；callback 借当前对象和原上下文，成功后输出 (原上下文, 新值)。
    /// 不克隆上下文或对象；不隐式保存对象，输出不能借用临时对象。不筛选，构造不推进。
    /// 对象缺失报告 MissingEdge，回调错误包装为 Execution 并终止。
    fn push_edge_context<F, D, E>(
        self,
        callback: F,
    ) -> crate::EdgeReadContext<
        'g,
        G,
        Self,
        impl FnMut(
            &<G as graph_core::EdgeAccess>::EdgeRef<'g>,
            Self::Context,
        ) -> Result<Option<(Self::Context, D)>, E>,
    >
    where
        G: graph_core::EdgeAccess,
        Self:
            Traversal<Position = crate::EdgePosition<G::EdgeId>, Error = crate::TraversalError<E>>,
        F: FnMut(&<G as graph_core::EdgeAccess>::EdgeRef<'g>, &Self::Context) -> Result<D, E>,
    {
        crate::elements::push_edge_context(self, callback)
    }

    /// # 用途
    /// 消费当前边流；callback 借当前对象和可变上下文，成功后原样交付位置及修改后的上下文。
    /// 不克隆上下文或对象；不隐式保存对象，输出不能借用临时对象。不筛选，构造不推进。
    /// 对象缺失报告 MissingEdge，回调错误包装为 Execution 并终止。
    fn mutate_edge_context<F, E>(
        self,
        callback: F,
    ) -> crate::EdgeReadContext<
        'g,
        G,
        Self,
        impl FnMut(
            &<G as graph_core::EdgeAccess>::EdgeRef<'g>,
            Self::Context,
        ) -> Result<Option<Self::Context>, E>,
    >
    where
        G: graph_core::EdgeAccess,
        Self:
            Traversal<Position = crate::EdgePosition<G::EdgeId>, Error = crate::TraversalError<E>>,
        F: FnMut(&<G as graph_core::EdgeAccess>::EdgeRef<'g>, &mut Self::Context) -> Result<(), E>,
    {
        crate::elements::mutate_edge_context(self, callback)
    }
    /// # 用途
    /// self 为父节点流；build 每条父记录调用一次，消费原项并构造同一视图的子查询。
    /// 每个子结果保留父位置、转移子上下文；空子流不输出，不克隆上下文。
    /// 创建不推进；父或子首错原样报告并释放状态，之后永久耗尽。
    fn detour<F, S>(self, build: F) -> crate::Detour<'g, G, Self, F, S>
    where
        Self: Traversal<Position = crate::NodePosition<G::NodeId>>,
        S: Traversal<Error = Self::Error> + TraversalView<'g, Graph = G>,
        F: FnMut(&'g G, crate::Traverser<crate::NodePosition<G::NodeId>, Self::Context>) -> S,
    {
        crate::detour(self, build)
    }
    /// # 用途
    /// 消费节点查询；map 借当前对象并消费其上下文，返回一个业务值或执行错误。
    /// 构造不推进；保留上游顺序和重复，首错后耗尽；缺失报告 MissingNode，值不得借用临时对象。
    /// 输出不再支持图移动。返回标准可失败迭代器。
    fn map_node<F, V, E>(self, map: F) -> impl Iterator<Item = Result<V, crate::TraversalError<E>>>
    where
        G: graph_core::NodeAccess,
        Self:
            Traversal<Position = crate::NodePosition<G::NodeId>, Error = crate::TraversalError<E>>,
        F: FnMut(&<G as graph_core::NodeAccess>::NodeRef<'g>, Self::Context) -> Result<V, E>,
    {
        crate::output::map_node(self, map)
    }
    /// # 用途
    /// 消费边查询；map 借当前对象并消费其上下文，返回一个业务值或执行错误。
    /// 构造不推进；保留上游顺序和重复，首错后耗尽；缺失报告 MissingEdge，值不得借用临时对象。
    /// 输出不再支持图移动。返回标准可失败迭代器。
    fn map_edge<F, V, E>(self, map: F) -> impl Iterator<Item = Result<V, crate::TraversalError<E>>>
    where
        G: graph_core::EdgeAccess,
        Self:
            Traversal<Position = crate::EdgePosition<G::EdgeId>, Error = crate::TraversalError<E>>,
        F: FnMut(&<G as graph_core::EdgeAccess>::EdgeRef<'g>, Self::Context) -> Result<V, E>,
    {
        crate::output::map_edge(self, map)
    }
    /// # 用途
    /// self 为被消费查询；map 同步消费原项返回业务值或同一链级错误，不嵌套错误。
    /// 首错后耗尽，构造不推进，不克隆结果；映射后不再提供图移动。
    fn try_values<F, V>(self, map: F) -> crate::TryValues<Self, F>
    where
        F: FnMut(crate::Traverser<Self::Position, Self::Context>) -> Result<V, Self::Error>,
    {
        crate::try_values(self, map)
    }

    /// # 用途
    /// self 为被消费查询；map 消费完整结果产生任意 V，返回标准 Result 值迭代器。
    /// 不克隆或去重，首错后耗尽；构造不推进，映射后不再提供图移动。
    fn values<F, V>(self, map: F) -> crate::Values<Self, F>
    where
        F: FnMut(crate::Traverser<Self::Position, Self::Context>) -> V,
    {
        crate::values(self, map)
    }
    /// # 用途
    /// self 为被消费查询；B 指定 Default + Extend 集合，首错释放部分集合并返回原错误。
    /// 按交付顺序扩展，集合自身可重排或去重，不额外缓存 Vec，不要求结果 Clone。
    fn collect_into<B>(self) -> Result<B, Self::Error>
    where
        B: Default + Extend<crate::Traverser<Self::Position, Self::Context>>,
    {
        crate::collect_into(self)
    }
    /// # 用途
    /// self 为node流，P 指定投影类别；callback 消费 ProjectionRef 句柄及旧上下文，get 取得限时投影，None 过滤，Some 更新上下文。
    /// 投影不匹配跳过，访问缺失报 MissingNode；不借出临时 Guard，不克隆上下文，构造不推进。
    fn project_node_context<P, F, D, E>(
        self,
        callback: F,
    ) -> crate::NodeProjectContext<'g, G, Self, P, F>
    where
        G: graph_core::NodeAccess,
        Self:
            Traversal<Position = crate::NodePosition<G::NodeId>, Error = crate::TraversalError<E>>,
        <G as graph_core::NodeAccess>::NodeRef<'g>: graph_core::Project<P>,
        F: for<'r> FnMut(
            crate::ProjectionRef<'r, <G as graph_core::NodeAccess>::NodeRef<'g>, P>,
            Self::Context,
        ) -> Result<Option<D>, E>,
    {
        crate::project_node_context(self, callback)
    }
    /// # 用途
    /// self 为edge流，P 指定投影类别；callback 消费 ProjectionRef 句柄及旧上下文，get 取得限时投影，None 过滤，Some 更新上下文。
    /// 投影不匹配跳过，访问缺失报 MissingEdge；不借出临时 Guard，不克隆上下文，构造不推进。
    fn project_edge_context<P, F, D, E>(
        self,
        callback: F,
    ) -> crate::EdgeProjectContext<'g, G, Self, P, F>
    where
        G: graph_core::EdgeAccess,
        Self:
            Traversal<Position = crate::EdgePosition<G::EdgeId>, Error = crate::TraversalError<E>>,
        <G as graph_core::EdgeAccess>::EdgeRef<'g>: graph_core::Project<P>,
        F: for<'r> FnMut(
            crate::ProjectionRef<'r, <G as graph_core::EdgeAccess>::EdgeRef<'g>, P>,
            Self::Context,
        ) -> Result<Option<D>, E>,
    {
        crate::project_edge_context(self, callback)
    }

    /// # 用途
    /// self 为node流；predicate 借元素与原上下文，true 保留原项，false 过滤，不要求 Clone。
    /// 缺失报 MissingNode；首错终止，构造不推进。
    fn filter_node<F, E>(self, predicate: F) -> crate::NodeReadFilter<'g, G, Self, F>
    where
        G: graph_core::NodeAccess,
        Self:
            Traversal<Position = crate::NodePosition<G::NodeId>, Error = crate::TraversalError<E>>,
        F: FnMut(&<G as graph_core::NodeAccess>::NodeRef<'g>, &Self::Context) -> Result<bool, E>,
    {
        crate::filter_node(self, predicate)
    }
    /// # 用途
    /// self 为edge流；predicate 借元素与原上下文，true 保留原项，false 过滤，不要求 Clone。
    /// 缺失报 MissingEdge；首错终止，构造不推进。
    fn filter_edge<F, E>(self, predicate: F) -> crate::EdgeReadFilter<'g, G, Self, F>
    where
        G: graph_core::EdgeAccess,
        Self:
            Traversal<Position = crate::EdgePosition<G::EdgeId>, Error = crate::TraversalError<E>>,
        F: FnMut(&<G as graph_core::EdgeAccess>::EdgeRef<'g>, &Self::Context) -> Result<bool, E>,
    {
        crate::filter_edge(self, predicate)
    }

    /// # 用途
    /// self 为node流；callback 借元素并消费旧上下文，Some 交付新上下文，None 过滤。
    /// 缺失报 MissingNode；回调错误包装 Execution，输出不能借临时对象；构造不推进。
    fn read_node_context<F, D, E>(self, callback: F) -> crate::NodeReadContext<'g, G, Self, F>
    where
        G: graph_core::NodeAccess,
        Self:
            Traversal<Position = crate::NodePosition<G::NodeId>, Error = crate::TraversalError<E>>,
        F: FnMut(
            &<G as graph_core::NodeAccess>::NodeRef<'g>,
            Self::Context,
        ) -> Result<Option<D>, E>,
    {
        crate::read_node_context(self, callback)
    }
    /// # 用途
    /// self 为edge流；callback 借元素并消费旧上下文，Some 交付新上下文，None 过滤。
    /// 缺失报 MissingEdge；回调错误包装 Execution，输出不能借临时对象；构造不推进。
    fn read_edge_context<F, D, E>(self, callback: F) -> crate::EdgeReadContext<'g, G, Self, F>
    where
        G: graph_core::EdgeAccess,
        Self:
            Traversal<Position = crate::EdgePosition<G::EdgeId>, Error = crate::TraversalError<E>>,
        F: FnMut(
            &<G as graph_core::EdgeAccess>::EdgeRef<'g>,
            Self::Context,
        ) -> Result<Option<D>, E>,
    {
        crate::read_edge_context(self, callback)
    }

    /// # 用途
    /// self 为节点流，direction 限定锚点范围，query 为借用条件；惰性搜索，同次锚点内边身份唯一。
    /// 本步错误类型与链级 E 相同；后端决定顺序，分叉克隆上下文，错误或耗尽释放搜索资源。
    fn edges<Q: ?Sized + 'g, E>(
        self,
        direction: crate::EdgeDirection,
        query: &'g Q,
    ) -> crate::AdjacentEdges<'g, G, Q, Self, fn(E) -> E>
    where
        G: crate::AdjacentEdgeSearch<Q, Error = E>,
        Self:
            Traversal<Position = crate::NodePosition<G::NodeId>, Error = crate::TraversalError<E>>,
        Self::Context: Clone,
    {
        crate::edges(self, direction, query)
    }
    /// # 用途
    /// self、direction、query 的范围同 edges；map_error 只转换本步后端准备错误。
    /// 上游错误原样传播，不隐式嵌套错误；构造不推进。
    fn edges_with_error<Q: ?Sized + 'g, F, E>(
        self,
        direction: crate::EdgeDirection,
        query: &'g Q,
        map_error: F,
    ) -> crate::AdjacentEdges<'g, G, Q, Self, F>
    where
        G: crate::AdjacentEdgeSearch<Q>,
        Self:
            Traversal<Position = crate::NodePosition<G::NodeId>, Error = crate::TraversalError<E>>,
        Self::Context: Clone,
        F: FnMut(<G as crate::AdjacentEdgeSearch<Q>>::Error) -> E,
    {
        crate::edges_with_error(self, direction, query, map_error)
    }
    /// # 用途
    /// self 为当前节点流；按绑定视图邻接顺序分叉，每条边克隆上下文；创建不推进，保留重复。
    fn out_edges<E>(self) -> crate::Edges<'g, G, Self, <G as OutEdges>::OutEdges<'g>>
    where
        G: OutEdges,
        Self:
            Traversal<Position = crate::NodePosition<G::NodeId>, Error = crate::TraversalError<E>>,
        Self::Context: Clone,
    {
        crate::out_edges(self)
    }
    /// # 用途
    /// self 为当前节点流；按绑定视图邻接顺序分叉，每条边克隆上下文；创建不推进，保留重复。
    fn in_edges<E>(self) -> crate::Edges<'g, G, Self, <G as InEdges>::InEdges<'g>>
    where
        G: InEdges,
        Self:
            Traversal<Position = crate::NodePosition<G::NodeId>, Error = crate::TraversalError<E>>,
        Self::Context: Clone,
    {
        crate::in_edges(self)
    }
    /// # 用途
    /// self 为边流；按视图方向读取端点，一对一转移上下文，缺失端点终止并报告一致性错误。
    fn source<E>(self) -> crate::Endpoint<'g, G, Self>
    where
        G: EdgeEndpoints,
        Self:
            Traversal<Position = crate::EdgePosition<G::EdgeId>, Error = crate::TraversalError<E>>,
    {
        crate::source(self)
    }
    /// # 用途
    /// self 为边流；按视图方向读取端点，一对一转移上下文，缺失端点终止并报告一致性错误。
    fn target<E>(self) -> crate::Endpoint<'g, G, Self>
    where
        G: EdgeEndpoints,
        Self:
            Traversal<Position = crate::EdgePosition<G::EdgeId>, Error = crate::TraversalError<E>>,
    {
        crate::target(self)
    }
    /// # 用途
    /// self 为当前查询；callback 同步消费旧上下文生成新值，位置不变，不隐式克隆；创建不推进。
    fn map_context<F, D>(self, callback: F) -> crate::ContextMap<'g, G, Self, F>
    where
        F: FnMut(&Self::Position, Self::Context) -> D,
    {
        crate::map_context(self, callback)
    }
    /// # 用途
    /// self 为当前查询；callback 为同步只读谓词，false 只过滤输出、不剪枝；创建不推进。
    fn filter_results<F>(self, callback: F) -> crate::Filter<'g, G, Self, F>
    where
        F: FnMut(&Self::Position, &Self::Context) -> bool,
    {
        crate::filter_results(self, callback)
    }
    /// # 用途
    /// self 为当前查询；limit 为成功输出上限，零不推进，到达上限释放上游且不额外探测。
    fn take(self, limit: usize) -> crate::Take<'g, G, Self> {
        crate::take(self, limit)
    }
    /// # 用途
    /// self 为当前查询；'q 为被持有查询的有效期，不要求 static；装箱不推进，保留错误和终止语义。
    fn boxed<'q>(
        self,
    ) -> crate::BoxedTraversal<'g, 'q, G, Self::Position, Self::Context, Self::Error>
    where
        Self: 'q,
    {
        crate::boxed(self)
    }
    /// # 用途
    /// self 为被消费的查询；顺序收集完整结果，首错丢弃部分集合；异步取消放弃查询和集合。
    fn collect(self) -> Result<Vec<crate::Traverser<Self::Position, Self::Context>>, Self::Error> {
        crate::collect(self)
    }
    /// # 用途
    /// self 为被消费的查询；重复逐条计数，空流为零，查询错误或计数溢出终止；异步取消放弃查询和计数。
    fn count(self) -> Result<usize, crate::CountError<Self::Error>> {
        crate::count(self)
    }
}
impl<'g, G, T> TraversalExt<'g, G> for T
where
    G: GraphBase + ?Sized + 'g,
    T: Traversal + TraversalView<'g, Graph = G>,
{
}

/// # 用途
/// 异步查询的链式入口；不增加状态，不改变底层组合器的错误、顺序及取消契约。
/// 'g 是固定视图生命周期，G 是原视图类型；仅满足对应能力时才可调用移动方法。
pub trait AsyncTraversalExt<'g, G>: AsyncTraversal + TraversalView<'g, Graph = G> + Sized
where
    G: GraphBase + Sync + ?Sized + 'g,
{
    /// # 用途
    /// 消费 self，异步检查成功后原样交付；inspect 借固定视图和临时位置、上下文构造 Future。
    /// Future 可在复制 ID 后读取图，不得借临时输入；错误终止，取消 next 保留同一次检查。
    fn await_probe<F, U>(
        self,
        inspect: F,
    ) -> impl AsyncTraversal<Position = Self::Position, Context = Self::Context, Error = Self::Error>
           + TraversalView<'g, Graph = G>
    where
        F: FnMut(&'g G, &Self::Position, &Self::Context) -> U + Send,
        U: Future<Output = Result<(), Self::Error>> + Send,
    {
        crate::traversal_probe::await_probe(self, inspect)
    }

    /// # 用途
    /// 消费 self；initial 为初值，fold 借固定视图、消费累积值及当前项，异步返回下一累积值。
    /// 串行推进，首错不返回部分结果；空流返回初值，取消等待放弃整条查询。
    fn await_fold<A, F, U>(
        self,
        initial: A,
        fold: F,
    ) -> impl Future<Output = Result<A, Self::Error>> + Send
    where
        A: Send,
        F: FnMut(&'g G, A, crate::Traverser<Self::Position, Self::Context>) -> U + Send,
        U: Future<Output = Result<A, Self::Error>> + Send,
    {
        crate::traversal_terminal::await_fold(self, initial, fold)
    }
    /// # 用途
    /// 消费 self；decide 借固定视图与临时位置、消费上下文，异步返回动作及上下文。
    /// 在构造 Future 时复制所需身份，由回调按需读取及处理缺失；可借外部会话。
    /// 取消 next 后恢复同一次操作；首错或停止后释放资源。构造不推进。
    fn await_control_results<F, U>(self, decide: F) -> crate::AwaitControlled<'g, G, Self, F, U>
    where
        F: FnMut(&'g G, &Self::Position, Self::Context) -> U + Send,
        U: Future<Output = Result<(crate::ResultControl, Self::Context), Self::Error>> + Send,
    {
        crate::traversal_control::await_control_results(self, decide)
    }
    /// # 用途
    /// 消费有限查询 self；compare(candidate, best) 返回 Greater 才换入候选，同分保留先到项。
    /// 上游成功耗尽才交付至多一条原项，保留其位置和上下文；空流无项，首错不交付暂定项。
    /// 构造不推进，不克隆结果、不自动读取元素。上游等待可取消恢复，比较器同步执行。
    fn async_select_by<F>(
        self,
        compare: F,
    ) -> crate::Selected<'g, G, Self, F, Self::Position, Self::Context>
    where
        F: FnMut(
                &crate::Traverser<Self::Position, Self::Context>,
                &crate::Traverser<Self::Position, Self::Context>,
            ) -> std::cmp::Ordering
            + Send,
    {
        crate::traversal_select::async_select_by(self, compare)
    }
    /// # 用途
    /// 消费 self；取得首项；空流返回 None，首错原样传播。取消等待会放弃查询。
    fn first_async(
        self,
    ) -> impl Future<
        Output = Result<Option<crate::Traverser<Self::Position, Self::Context>>, Self::Error>,
    > + Send {
        crate::first_async(self)
    }

    /// # 用途
    /// 消费 self；按交付顺序累积；initial 是初值，fold 是同步累积闭包；首错不交付部分结果。取消等待会放弃查询。
    fn fold_async<A, F>(
        self,
        initial: A,
        fold: F,
    ) -> impl Future<Output = Result<A, Self::Error>> + Send
    where
        F: FnMut(A, crate::Traverser<Self::Position, Self::Context>) -> A + Send,
        A: Send,
    {
        crate::fold_async(self, initial, fold)
    }

    /// # 用途
    /// 消费 self；用同步 reduce 闭包按序合并完整项；空流返回 None，首错不交付部分结果。取消等待会放弃查询。
    fn reduce_async<F>(
        self,
        reduce: F,
    ) -> impl Future<
        Output = Result<Option<crate::Traverser<Self::Position, Self::Context>>, Self::Error>,
    > + Send
    where
        F: FnMut(
                crate::Traverser<Self::Position, Self::Context>,
                crate::Traverser<Self::Position, Self::Context>,
            ) -> crate::Traverser<Self::Position, Self::Context>
            + Send,
    {
        crate::reduce_async(self, reduce)
    }

    /// # 用途
    /// 消费 self；inspect 同步观察每个成功项的位置及上下文，原样交付。构造不推进。
    fn async_probe<F>(self, inspect: F) -> crate::Probe<'g, G, Self, F>
    where
        F: FnMut(&Self::Position, &Self::Context) + Send,
    {
        crate::async_probe(self, inspect)
    }

    /// # 用途
    /// 消费 self；推进时记录成功项的位置及上下文，并原样交付；构造不输出。
    fn async_debug_results(self) -> crate::Probe<'g, G, Self, fn(&Self::Position, &Self::Context)>
    where
        Self::Position: std::fmt::Debug,
        Self::Context: std::fmt::Debug,
    {
        crate::async_debug_results(self)
    }
    /// # 用途
    /// 消费 self；上游就绪后，decide 同步借原位置与可变上下文，决定交付、跳过或停止。
    /// 不引入额外挂起点；停止只作用于本段查询，不再拉取上游。构造不推进。
    fn async_control_results<F>(self, decide: F) -> crate::Controlled<'g, G, Self, F>
    where
        F: FnMut(&Self::Position, &mut Self::Context) -> crate::ResultControl + Send,
    {
        crate::async_control_results(self, decide)
    }
    /// # 用途
    /// 消费当前节点流；callback 借当前对象和原上下文，成功后输出 (原上下文, 新值)。
    /// 不克隆上下文或对象；不隐式保存对象，输出不能借用临时对象。不筛选，构造不推进。
    /// 对象缺失报告 MissingNode，回调错误包装为 Execution 并终止。map_error 仅映射读取错误；等待读取可恢复，callback 同步执行。
    fn async_push_node_context<F, D, E, M>(
        self,
        callback: F,
        map_error: M,
    ) -> crate::AsyncNodeReadContext<
        'g,
        G,
        Self,
        impl FnMut(
                &<G as graph_core::AsyncNodeAccess>::NodeRef<'g>,
                Self::Context,
            ) -> Result<Option<(Self::Context, D)>, E>
            + Send,
        M,
    >
    where
        G: graph_core::AsyncNodeAccess,
        Self: AsyncTraversal<
            Position = crate::NodePosition<G::NodeId>,
            Error = crate::TraversalError<E>,
        >,
        F: FnMut(&<G as graph_core::AsyncNodeAccess>::NodeRef<'g>, &Self::Context) -> Result<D, E>
            + Send,
        M: FnMut(<G as graph_core::AsyncNodeAccess>::Error) -> E + Send,
        G::NodeId: Send,
        D: Send,
    {
        crate::elements::async_push_node_context(self, callback, map_error)
    }

    /// # 用途
    /// 消费当前节点流；callback 借当前对象和可变上下文，成功后原样交付位置及修改后的上下文。
    /// 不克隆上下文或对象；不隐式保存对象，输出不能借用临时对象。不筛选，构造不推进。
    /// 对象缺失报告 MissingNode，回调错误包装为 Execution 并终止。map_error 仅映射读取错误；等待读取可恢复，callback 同步执行。
    fn async_mutate_node_context<F, E, M>(
        self,
        callback: F,
        map_error: M,
    ) -> crate::AsyncNodeReadContext<
        'g,
        G,
        Self,
        impl FnMut(
                &<G as graph_core::AsyncNodeAccess>::NodeRef<'g>,
                Self::Context,
            ) -> Result<Option<Self::Context>, E>
            + Send,
        M,
    >
    where
        G: graph_core::AsyncNodeAccess,
        Self: AsyncTraversal<
            Position = crate::NodePosition<G::NodeId>,
            Error = crate::TraversalError<E>,
        >,
        F: FnMut(
                &<G as graph_core::AsyncNodeAccess>::NodeRef<'g>,
                &mut Self::Context,
            ) -> Result<(), E>
            + Send,
        M: FnMut(<G as graph_core::AsyncNodeAccess>::Error) -> E + Send,
        G::NodeId: Send,
    {
        crate::elements::async_mutate_node_context(self, callback, map_error)
    }

    /// # 用途
    /// 消费当前边流；callback 借当前对象和原上下文，成功后输出 (原上下文, 新值)。
    /// 不克隆上下文或对象；不隐式保存对象，输出不能借用临时对象。不筛选，构造不推进。
    /// 对象缺失报告 MissingEdge，回调错误包装为 Execution 并终止。map_error 仅映射读取错误；等待读取可恢复，callback 同步执行。
    fn async_push_edge_context<F, D, E, M>(
        self,
        callback: F,
        map_error: M,
    ) -> crate::AsyncEdgeReadContext<
        'g,
        G,
        Self,
        impl FnMut(
                &<G as graph_core::AsyncEdgeAccess>::EdgeRef<'g>,
                Self::Context,
            ) -> Result<Option<(Self::Context, D)>, E>
            + Send,
        M,
    >
    where
        G: graph_core::AsyncEdgeAccess,
        Self: AsyncTraversal<
            Position = crate::EdgePosition<G::EdgeId>,
            Error = crate::TraversalError<E>,
        >,
        F: FnMut(&<G as graph_core::AsyncEdgeAccess>::EdgeRef<'g>, &Self::Context) -> Result<D, E>
            + Send,
        M: FnMut(<G as graph_core::AsyncEdgeAccess>::Error) -> E + Send,
        G::EdgeId: Send,
        D: Send,
    {
        crate::elements::async_push_edge_context(self, callback, map_error)
    }

    /// # 用途
    /// 消费当前边流；callback 借当前对象和可变上下文，成功后原样交付位置及修改后的上下文。
    /// 不克隆上下文或对象；不隐式保存对象，输出不能借用临时对象。不筛选，构造不推进。
    /// 对象缺失报告 MissingEdge，回调错误包装为 Execution 并终止。map_error 仅映射读取错误；等待读取可恢复，callback 同步执行。
    fn async_mutate_edge_context<F, E, M>(
        self,
        callback: F,
        map_error: M,
    ) -> crate::AsyncEdgeReadContext<
        'g,
        G,
        Self,
        impl FnMut(
                &<G as graph_core::AsyncEdgeAccess>::EdgeRef<'g>,
                Self::Context,
            ) -> Result<Option<Self::Context>, E>
            + Send,
        M,
    >
    where
        G: graph_core::AsyncEdgeAccess,
        Self: AsyncTraversal<
            Position = crate::EdgePosition<G::EdgeId>,
            Error = crate::TraversalError<E>,
        >,
        F: FnMut(
                &<G as graph_core::AsyncEdgeAccess>::EdgeRef<'g>,
                &mut Self::Context,
            ) -> Result<(), E>
            + Send,
        M: FnMut(<G as graph_core::AsyncEdgeAccess>::Error) -> E + Send,
        G::EdgeId: Send,
    {
        crate::elements::async_mutate_edge_context(self, callback, map_error)
    }
    /// # 用途
    /// self 为父节点流；build 每条父记录调用一次，消费原项并构造同一视图的子查询。
    /// 每个子结果保留父位置、转移子上下文；空子流不输出，不克隆上下文。
    /// 创建不推进；父或子首错原样报告并释放状态，之后永久耗尽。取消保留活动子查询和父位置。
    fn async_detour<F, S>(self, build: F) -> crate::Detour<'g, G, Self, F, S>
    where
        Self: AsyncTraversal<Position = crate::NodePosition<G::NodeId>>,
        S: AsyncTraversal<Error = Self::Error> + TraversalView<'g, Graph = G>,
        F: FnMut(&'g G, crate::Traverser<crate::NodePosition<G::NodeId>, Self::Context>) -> S
            + Send,
        G::NodeId: Send,
    {
        crate::async_detour(self, build)
    }
    /// # 用途
    /// 消费节点查询；map 借当前对象并消费其上下文，返回一个业务值或执行错误。
    /// 构造不推进；保留上游顺序和重复，首错后耗尽；缺失报告 MissingNode，值不得借用临时对象。
    /// 输出不再支持图移动。map_error 仅转换读取错误；取消 next 恢复同次读取，map 同步执行。
    fn async_map_node<F, V, E, M>(
        self,
        map: F,
        map_error: M,
    ) -> crate::AsyncValues<
        crate::AsyncNodeReadContext<
            'g,
            G,
            Self,
            impl FnMut(
                    &<G as graph_core::AsyncNodeAccess>::NodeRef<'g>,
                    Self::Context,
                ) -> Result<Option<V>, E>
                + Send,
            M,
        >,
        fn(crate::Traverser<crate::NodePosition<G::NodeId>, V>) -> V,
    >
    where
        G: graph_core::AsyncNodeAccess,
        Self: AsyncTraversal<
            Position = crate::NodePosition<G::NodeId>,
            Error = crate::TraversalError<E>,
        >,
        F: FnMut(&<G as graph_core::AsyncNodeAccess>::NodeRef<'g>, Self::Context) -> Result<V, E>
            + Send,
        M: FnMut(<G as graph_core::AsyncNodeAccess>::Error) -> E + Send,
        G::NodeId: Send,
        V: Send,
    {
        crate::output::async_map_node(self, map, map_error)
    }
    /// # 用途
    /// 消费边查询；map 借当前对象并消费其上下文，返回一个业务值或执行错误。
    /// 构造不推进；保留上游顺序和重复，首错后耗尽；缺失报告 MissingEdge，值不得借用临时对象。
    /// 输出不再支持图移动。map_error 仅转换读取错误；取消 next 恢复同次读取，map 同步执行。
    fn async_map_edge<F, V, E, M>(
        self,
        map: F,
        map_error: M,
    ) -> crate::AsyncValues<
        crate::AsyncEdgeReadContext<
            'g,
            G,
            Self,
            impl FnMut(
                    &<G as graph_core::AsyncEdgeAccess>::EdgeRef<'g>,
                    Self::Context,
                ) -> Result<Option<V>, E>
                + Send,
            M,
        >,
        fn(crate::Traverser<crate::EdgePosition<G::EdgeId>, V>) -> V,
    >
    where
        G: graph_core::AsyncEdgeAccess,
        Self: AsyncTraversal<
            Position = crate::EdgePosition<G::EdgeId>,
            Error = crate::TraversalError<E>,
        >,
        F: FnMut(&<G as graph_core::AsyncEdgeAccess>::EdgeRef<'g>, Self::Context) -> Result<V, E>
            + Send,
        M: FnMut(<G as graph_core::AsyncEdgeAccess>::Error) -> E + Send,
        G::EdgeId: Send,
        V: Send,
    {
        crate::output::async_map_edge(self, map, map_error)
    }
    /// # 用途
    /// self 为被消费异步查询，返回标准 Stream 交付完整查询项，创建不推进。
    /// 'q 不超过捕获资源；取消等待保留同一操作，首错后耗尽，不要求 static/Unpin。
    fn into_stream<'q>(
        self,
    ) -> crate::QueryStream<'q, Self, crate::Traverser<Self::Position, Self::Context>, Self::Error>
    where
        Self: 'q,
        Self::Error: 'q,
    {
        crate::traversal_stream(self)
    }
    /// # 用途
    /// self 为被消费异步查询，map 消费完整项返回拥有输入的 Send Future，错误与上游同型。
    /// 按序串行，取消 next 保存业务操作不重调 map；首错后耗尽，构造不推进，不提供图移动。
    fn await_values<F, U, V>(self, map: F) -> crate::AwaitValues<Self, F, U>
    where
        F: FnMut(crate::Traverser<Self::Position, Self::Context>) -> U + Send,
        U: Future<Output = Result<V, Self::Error>> + Send,
        V: Send,
    {
        crate::await_values(self, map)
    }
    /// # 用途
    /// self 为被消费查询；map 同步消费原项返回业务值或同一链级错误，不嵌套错误。
    /// 首错后耗尽，构造不推进，不克隆结果；映射后不再提供图移动。取消 next 保留上游进度。
    fn async_try_values<F, V>(self, map: F) -> crate::AsyncTryValues<Self, F>
    where
        F: FnMut(crate::Traverser<Self::Position, Self::Context>) -> Result<V, Self::Error> + Send,
        V: Send,
    {
        crate::async_try_values(self, map)
    }

    /// # 用途
    /// self 为被消费异步查询；map 同步消费完整项产生 Send 值，首错后耗尽。
    /// 构造不推进；取消 next 保留上游进度，映射后不提供图移动；map 不 await。
    fn async_values<F, V>(self, map: F) -> crate::AsyncValues<Self, F>
    where
        F: FnMut(crate::Traverser<Self::Position, Self::Context>) -> V + Send,
        V: Send,
    {
        crate::async_values(self, map)
    }
    /// # 用途
    /// self 为被拥有的异步查询；B 指定 Send 集合，逐条扩展；首错不返回部分集合。
    /// 创建 Future 不推进；取消 Future 放弃查询及累积集合，不恢复本次终结操作。
    fn collect_into_async<B>(self) -> impl Future<Output = Result<B, Self::Error>> + Send
    where
        B: Default + Extend<crate::Traverser<Self::Position, Self::Context>> + Send,
    {
        crate::collect_into_async(self)
    }
    /// # 用途
    /// self 为node流，P 指定投影类别；callback 消费 ProjectionRef 句柄及旧上下文，get 取得限时投影，None 过滤，Some 更新上下文。
    /// 投影不匹配跳过，访问缺失报 MissingNode；不借出临时 Guard，不克隆上下文，构造不推进。map_error 映射读取失败；取消 next 保留读取，回调同步。
    fn async_project_node_context<P, F, M, D, E>(
        self,
        callback: F,
        map_error: M,
    ) -> crate::AsyncNodeProjectContext<'g, G, Self, P, F, M>
    where
        G: graph_core::AsyncNodeAccess,
        Self: AsyncTraversal<
            Position = crate::NodePosition<G::NodeId>,
            Error = crate::TraversalError<E>,
        >,
        <G as graph_core::AsyncNodeAccess>::NodeRef<'g>: graph_core::Project<P>,
        F: for<'r> FnMut(
                crate::ProjectionRef<'r, <G as graph_core::AsyncNodeAccess>::NodeRef<'g>, P>,
                Self::Context,
            ) -> Result<Option<D>, E>
            + Send,
        D: Send,
        G::NodeId: Send,
        M: FnMut(<G as graph_core::AsyncNodeAccess>::Error) -> E + Send,
    {
        crate::async_project_node_context(self, callback, map_error)
    }
    /// # 用途
    /// self 为edge流，P 指定投影类别；callback 消费 ProjectionRef 句柄及旧上下文，get 取得限时投影，None 过滤，Some 更新上下文。
    /// 投影不匹配跳过，访问缺失报 MissingEdge；不借出临时 Guard，不克隆上下文，构造不推进。map_error 映射读取失败；取消 next 保留读取，回调同步。
    fn async_project_edge_context<P, F, M, D, E>(
        self,
        callback: F,
        map_error: M,
    ) -> crate::AsyncEdgeProjectContext<'g, G, Self, P, F, M>
    where
        G: graph_core::AsyncEdgeAccess,
        Self: AsyncTraversal<
            Position = crate::EdgePosition<G::EdgeId>,
            Error = crate::TraversalError<E>,
        >,
        <G as graph_core::AsyncEdgeAccess>::EdgeRef<'g>: graph_core::Project<P>,
        F: for<'r> FnMut(
                crate::ProjectionRef<'r, <G as graph_core::AsyncEdgeAccess>::EdgeRef<'g>, P>,
                Self::Context,
            ) -> Result<Option<D>, E>
            + Send,
        D: Send,
        G::EdgeId: Send,
        M: FnMut(<G as graph_core::AsyncEdgeAccess>::Error) -> E + Send,
    {
        crate::async_project_edge_context(self, callback, map_error)
    }

    /// # 用途
    /// self 为node流；predicate 借元素与原上下文，true 保留原项，false 过滤，不要求 Clone。
    /// 缺失报 MissingNode；首错终止，构造不推进。map_error 映射读取失败，取消 next 保留读取；谓词同步。
    fn async_filter_node<F, M, E>(
        self,
        predicate: F,
        map_error: M,
    ) -> crate::AsyncNodeReadFilter<'g, G, Self, F, M>
    where
        G: graph_core::AsyncNodeAccess,
        Self: AsyncTraversal<
            Position = crate::NodePosition<G::NodeId>,
            Error = crate::TraversalError<E>,
        >,
        F: FnMut(
                &<G as graph_core::AsyncNodeAccess>::NodeRef<'g>,
                &Self::Context,
            ) -> Result<bool, E>
            + Send,
        G::NodeId: Send,
        M: FnMut(<G as graph_core::AsyncNodeAccess>::Error) -> E + Send,
    {
        crate::async_filter_node(self, predicate, map_error)
    }
    /// # 用途
    /// self 为edge流；predicate 借元素与原上下文，true 保留原项，false 过滤，不要求 Clone。
    /// 缺失报 MissingEdge；首错终止，构造不推进。map_error 映射读取失败，取消 next 保留读取；谓词同步。
    fn async_filter_edge<F, M, E>(
        self,
        predicate: F,
        map_error: M,
    ) -> crate::AsyncEdgeReadFilter<'g, G, Self, F, M>
    where
        G: graph_core::AsyncEdgeAccess,
        Self: AsyncTraversal<
            Position = crate::EdgePosition<G::EdgeId>,
            Error = crate::TraversalError<E>,
        >,
        F: FnMut(
                &<G as graph_core::AsyncEdgeAccess>::EdgeRef<'g>,
                &Self::Context,
            ) -> Result<bool, E>
            + Send,
        G::EdgeId: Send,
        M: FnMut(<G as graph_core::AsyncEdgeAccess>::Error) -> E + Send,
    {
        crate::async_filter_edge(self, predicate, map_error)
    }

    /// # 用途
    /// self 为异步node流；callback 拥有元素及上下文并返回 Send Future，map_error 映射读取错误。
    /// 取消 next 保留同一读取或业务 Future；缺失报一致性错误，回调错误终止，构造不推进。
    fn await_node_context<F, M, U, D, E>(
        self,
        callback: F,
        map_error: M,
    ) -> crate::AwaitNodeContext<'g, G, Self, F, M, U>
    where
        G: graph_core::AsyncNodeAccess,
        Self: AsyncTraversal<
            Position = crate::NodePosition<G::NodeId>,
            Error = crate::TraversalError<E>,
        >,
        G::NodeId: Send,
        F: FnMut(<G as graph_core::AsyncNodeAccess>::NodeRef<'g>, Self::Context) -> U + Send,
        U: Future<Output = Result<Option<D>, E>> + Send,
        D: Send,
        M: FnMut(<G as graph_core::AsyncNodeAccess>::Error) -> E + Send,
    {
        crate::await_node_context(self, callback, map_error)
    }
    /// # 用途
    /// self 为异步edge流；callback 拥有元素及上下文并返回 Send Future，map_error 映射读取错误。
    /// 取消 next 保留同一读取或业务 Future；缺失报一致性错误，回调错误终止，构造不推进。
    fn await_edge_context<F, M, U, D, E>(
        self,
        callback: F,
        map_error: M,
    ) -> crate::AwaitEdgeContext<'g, G, Self, F, M, U>
    where
        G: graph_core::AsyncEdgeAccess,
        Self: AsyncTraversal<
            Position = crate::EdgePosition<G::EdgeId>,
            Error = crate::TraversalError<E>,
        >,
        G::EdgeId: Send,
        F: FnMut(<G as graph_core::AsyncEdgeAccess>::EdgeRef<'g>, Self::Context) -> U + Send,
        U: Future<Output = Result<Option<D>, E>> + Send,
        D: Send,
        M: FnMut(<G as graph_core::AsyncEdgeAccess>::Error) -> E + Send,
    {
        crate::await_edge_context(self, callback, map_error)
    }

    /// # 用途
    /// self 为异步node流；callback 为取得元素后的同步转换，map_error 映射本步读取失败。
    /// 缺失报 MissingNode；Pending 保存输入与读取，输出不得借临时对象；构造不推进。
    fn async_read_node_context<F, M, D, E>(
        self,
        callback: F,
        map_error: M,
    ) -> crate::AsyncNodeReadContext<'g, G, Self, F, M>
    where
        G: graph_core::AsyncNodeAccess,
        Self: AsyncTraversal<
            Position = crate::NodePosition<G::NodeId>,
            Error = crate::TraversalError<E>,
        >,
        F: FnMut(
                &<G as graph_core::AsyncNodeAccess>::NodeRef<'g>,
                Self::Context,
            ) -> Result<Option<D>, E>
            + Send,
        M: FnMut(<G as graph_core::AsyncNodeAccess>::Error) -> E + Send,
        D: Send,
        G::NodeId: Send,
    {
        crate::async_read_node_context(self, callback, map_error)
    }
    /// # 用途
    /// self 为异步edge流；callback 为取得元素后的同步转换，map_error 映射本步读取失败。
    /// 缺失报 MissingEdge；Pending 保存输入与读取，输出不得借临时对象；构造不推进。
    fn async_read_edge_context<F, M, D, E>(
        self,
        callback: F,
        map_error: M,
    ) -> crate::AsyncEdgeReadContext<'g, G, Self, F, M>
    where
        G: graph_core::AsyncEdgeAccess,
        Self: AsyncTraversal<
            Position = crate::EdgePosition<G::EdgeId>,
            Error = crate::TraversalError<E>,
        >,
        F: FnMut(
                &<G as graph_core::AsyncEdgeAccess>::EdgeRef<'g>,
                Self::Context,
            ) -> Result<Option<D>, E>
            + Send,
        M: FnMut(<G as graph_core::AsyncEdgeAccess>::Error) -> E + Send,
        D: Send,
        G::EdgeId: Send,
    {
        crate::async_read_edge_context(self, callback, map_error)
    }

    /// # 用途
    /// self 为异步节点流，direction 限定范围，query 为稳定借用条件；本步错误与链级 E 相同。
    /// 构造不搜索；Pending 保存准备及游标，首错终止，Both 自环一次，顺序由后端决定。
    fn async_edges<Q: ?Sized + Sync + 'g, E>(
        self,
        direction: crate::EdgeDirection,
        query: &'g Q,
    ) -> crate::AsyncAdjacentEdges<'g, G, Q, Self, fn(E) -> E>
    where
        G: crate::AsyncAdjacentEdgeSearch<Q, Error = E>,
        Self: AsyncTraversal<
            Position = crate::NodePosition<G::NodeId>,
            Error = crate::TraversalError<E>,
        >,
        Self::Context: Clone,
        G::NodeId: Send,
        G::EdgeId: Send,
    {
        crate::async_edges(self, direction, query)
    }
    /// # 用途
    /// self、direction、query 的搜索边界同 async_edges；map_error 同步转换本步准备及读取错误。
    /// 上游错误原样传播，取消后不重建准备 Future，不对副作用承诺回滚。
    fn async_edges_with_error<Q: ?Sized + Sync + 'g, F, E>(
        self,
        direction: crate::EdgeDirection,
        query: &'g Q,
        map_error: F,
    ) -> crate::AsyncAdjacentEdges<'g, G, Q, Self, F>
    where
        G: crate::AsyncAdjacentEdgeSearch<Q>,
        Self: AsyncTraversal<
            Position = crate::NodePosition<G::NodeId>,
            Error = crate::TraversalError<E>,
        >,
        Self::Context: Clone,
        G::NodeId: Send,
        G::EdgeId: Send,
        F: FnMut(<G as crate::AsyncAdjacentEdgeSearch<Q>>::Error) -> E + Send,
    {
        crate::async_edges_with_error(self, direction, query, map_error)
    }
    /// # 用途
    /// self 为当前节点流；按绑定视图邻接顺序分叉，每条边克隆上下文；创建不推进，保留重复。
    fn async_out_edges(self) -> crate::AsyncEdges<'g, G, Self, <G as AsyncOutEdges>::Cursor<'g>>
    where
        G: AsyncOutEdges,
        Self: AsyncTraversal<
            Position = crate::NodePosition<G::NodeId>,
            Error = crate::TraversalError<<G as AsyncOutEdges>::Error>,
        >,
        Self::Context: Clone,
        G::NodeId: Send,
        G::EdgeId: Send,
    {
        crate::async_out_edges(self)
    }
    /// # 用途
    /// self 为当前节点流；按绑定视图邻接顺序分叉，每条边克隆上下文；创建不推进，保留重复。
    fn async_in_edges(self) -> crate::AsyncEdges<'g, G, Self, <G as AsyncInEdges>::Cursor<'g>>
    where
        G: AsyncInEdges,
        Self: AsyncTraversal<
            Position = crate::NodePosition<G::NodeId>,
            Error = crate::TraversalError<<G as AsyncInEdges>::Error>,
        >,
        Self::Context: Clone,
        G::NodeId: Send,
        G::EdgeId: Send,
    {
        crate::async_in_edges(self)
    }
    /// # 用途
    /// self 为边流；按视图方向读取端点，一对一转移上下文，缺失端点终止并报告一致性错误。
    fn async_source(self) -> crate::AsyncEndpoint<'g, G, Self>
    where
        G: AsyncEdgeEndpoints,
        Self: AsyncTraversal<
            Position = crate::EdgePosition<G::EdgeId>,
            Error = crate::TraversalError<<G as AsyncEdgeEndpoints>::Error>,
        >,
        G::NodeId: Send,
        G::EdgeId: Send,
    {
        crate::async_source(self)
    }
    /// # 用途
    /// self 为边流；按视图方向读取端点，一对一转移上下文，缺失端点终止并报告一致性错误。
    fn async_target(self) -> crate::AsyncEndpoint<'g, G, Self>
    where
        G: AsyncEdgeEndpoints,
        Self: AsyncTraversal<
            Position = crate::EdgePosition<G::EdgeId>,
            Error = crate::TraversalError<<G as AsyncEdgeEndpoints>::Error>,
        >,
        G::NodeId: Send,
        G::EdgeId: Send,
    {
        crate::async_target(self)
    }
    /// # 用途
    /// self 为当前查询；callback 同步消费旧上下文生成新值，位置不变，不隐式克隆；创建不推进。
    fn async_map_context<F, D>(self, callback: F) -> crate::ContextMap<'g, G, Self, F>
    where
        F: FnMut(&Self::Position, Self::Context) -> D + Send,
        D: Send,
    {
        crate::async_map_context(self, callback)
    }
    /// # 用途
    /// self 为当前查询；callback 为同步只读谓词，false 只过滤输出、不剪枝；创建不推进。
    fn async_filter_results<F>(self, callback: F) -> crate::Filter<'g, G, Self, F>
    where
        F: FnMut(&Self::Position, &Self::Context) -> bool + Send,
    {
        crate::async_filter_results(self, callback)
    }
    /// # 用途
    /// self 为当前查询；limit 为成功输出上限，零不推进，到达上限释放上游且不额外探测。
    fn async_take(self, limit: usize) -> crate::Take<'g, G, Self> {
        crate::async_take(self, limit)
    }
    /// # 用途
    /// self 为当前查询；'q 为被持有查询的有效期，不要求 static；装箱不推进，保留错误和终止语义。
    fn boxed_async<'q>(
        self,
    ) -> crate::BoxedAsyncTraversal<'g, 'q, G, Self::Position, Self::Context, Self::Error>
    where
        Self: 'q,
    {
        crate::boxed_async(self)
    }
    /// # 用途
    /// self 为被消费的查询；顺序收集完整结果，首错丢弃部分集合；异步取消放弃查询和集合。
    fn collect_async(
        self,
    ) -> impl Future<
        Output = Result<Vec<crate::Traverser<Self::Position, Self::Context>>, Self::Error>,
    > + Send {
        crate::collect_async(self)
    }
    /// # 用途
    /// self 为被消费的查询；重复逐条计数，空流为零，查询错误或计数溢出终止；异步取消放弃查询和计数。
    fn count_async(
        self,
    ) -> impl Future<Output = Result<usize, crate::CountError<Self::Error>>> + Send {
        crate::count_async(self)
    }
}
impl<'g, G, T> AsyncTraversalExt<'g, G> for T
where
    G: GraphBase + Sync + ?Sized + 'g,
    T: AsyncTraversal + TraversalView<'g, Graph = G>,
{
}
