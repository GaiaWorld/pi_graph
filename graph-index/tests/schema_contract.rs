//! 编译期消费者：只检查公共接口组合，不执行尚未实现的路径。

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct QueryNode(SparseNodeId);
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct QueryEdge(SparseEdgeId);
struct QueryNodeMapping;
struct QueryEdgeMapping;
impl graph_adaptor::IdMapping<SparseNodeId> for QueryNodeMapping {
    type External = QueryNode;
    fn to_external(&self, id: SparseNodeId) -> Option<QueryNode> {
        Some(QueryNode(id))
    }
    fn to_internal(&self, id: QueryNode) -> Option<SparseNodeId> {
        Some(id.0)
    }
}
impl graph_adaptor::IdMapping<SparseEdgeId> for QueryEdgeMapping {
    type External = QueryEdge;
    fn to_external(&self, id: SparseEdgeId) -> Option<QueryEdge> {
        Some(QueryEdge(id))
    }
    fn to_internal(&self, id: QueryEdge) -> Option<SparseEdgeId> {
        Some(id.0)
    }
}

// 原条件须同时满足身份/方向/选择无关，实际属性 DSL 调用点位于下方。
#[allow(dead_code)]
fn translated_index_conditions<M, W, NS, ES, NQ, EQ>(
    graph: &IndexedGraph<SparseGraph<M, W>, NodeIndexes<M, NS>, EdgeIndexes<W, ES>>,
    nodes: &NQ,
    edges: &EQ,
) -> Result<(), graph_query::TraversalError<SyncIndexError>>
where
    NS: ModelIndexes<M, SparseNodeId>,
    ES: ModelIndexes<W, SparseEdgeId>,
    NQ: ExecuteQuery<M, SparseNodeId, NS>,
    EQ: ExecuteQuery<W, SparseEdgeId, ES>,
{
    use graph_adaptor::{
        DirectionIndependent, GraphAdaptExt, IdentityIndependent, SelectionIndependent,
    };
    use graph_query::TraversalExt;

    let identity_nodes = IdentityIndependent::new(nodes);
    let identity_edges = IdentityIndependent::new(edges);
    let selected_nodes = SelectionIndependent::new(&identity_nodes);
    let selected_edges = SelectionIndependent::new(&identity_edges);
    let outer_nodes = DirectionIndependent::new(&selected_nodes);
    let outer_edges = DirectionIndependent::new(&selected_edges);
    let view = graph
        .map_ids(QueryNodeMapping, QueryEdgeMapping)
        .filter_edges(|_: QueryEdge| true)
        .reversed();
    let query = graph_query::query(&view)
        .nodes_by_query(&outer_nodes)
        .edges(graph_query::EdgeDirection::Both, &outer_edges);
    query.target().collect()?;
    let query = graph_query::query(&view).edges_by_query(&outer_edges);
    query.source().collect()?;
    // 改变视图顺序后，条件包装顺序同步改变：外层身份→反向→过滤→底层 DSL。
    let selected_nodes = SelectionIndependent::new(nodes);
    let selected_edges = SelectionIndependent::new(edges);
    let direction_nodes = DirectionIndependent::new(&selected_nodes);
    let direction_edges = DirectionIndependent::new(&selected_edges);
    let outer_nodes = IdentityIndependent::new(&direction_nodes);
    let outer_edges = IdentityIndependent::new(&direction_edges);
    let view = graph
        .filter_edges(|_: SparseEdgeId| true)
        .reversed()
        .map_ids(QueryNodeMapping, QueryEdgeMapping);
    let query = graph_query::query(&view)
        .nodes_by_query(&outer_nodes)
        .edges(graph_query::EdgeDirection::Incoming, &outer_edges);
    query.target().collect()?;
    Ok(())
}

// 原条件须同时满足身份/方向/选择无关，实际属性 DSL 调用点位于下方。
#[allow(dead_code)]
async fn async_translated_index_conditions<M, W, NS, ES, NQ, EQ>(
    graph: &IndexedGraph<SparseGraph<M, W>, NodeIndexes<M, NS>, EdgeIndexes<W, ES>>,
    nodes: &NQ,
    edges: &EQ,
) -> Result<(), graph_query::TraversalError<SyncIndexError>>
where
    NS: ModelIndexes<M, SparseNodeId> + Sync,
    ES: ModelIndexes<W, SparseEdgeId> + Sync,
    NQ: ExecuteQuery<M, SparseNodeId, NS> + Sync,
    EQ: ExecuteQuery<W, SparseEdgeId, ES> + Sync,
    M: Sync,
    W: Sync,
    NS::Config: Sync,
    ES::Config: Sync,
{
    use graph_adaptor::{
        DirectionIndependent, GraphAdaptExt, IdentityIndependent, SelectionIndependent,
    };
    use graph_query::AsyncTraversalExt;
    fn send<F: std::future::Future + Send>(f: F) -> F {
        f
    }
    let identity_nodes = IdentityIndependent::new(nodes);
    let identity_edges = IdentityIndependent::new(edges);
    let selected_nodes = SelectionIndependent::new(&identity_nodes);
    let selected_edges = SelectionIndependent::new(&identity_edges);
    let outer_nodes = DirectionIndependent::new(&selected_nodes);
    let outer_edges = DirectionIndependent::new(&selected_edges);
    let view = graph_index::IndexedAsyncRead::new(graph)
        .map_ids(QueryNodeMapping, QueryEdgeMapping)
        .filter_edges(|_: QueryEdge| true)
        .reversed();
    let query = graph_query::query(&view)
        .async_nodes_by_query(&outer_nodes)
        .async_edges(graph_query::EdgeDirection::Both, &outer_edges);
    send(
        graph_query::async_target_with_error(
            query,
            |e: std::convert::Infallible| -> SyncIndexError { match e {} },
        )
        .collect_async(),
    )
    .await?;
    let query = graph_query::query(&view).async_edges_by_query(&outer_edges);
    send(
        graph_query::async_source_with_error(
            query,
            |e: std::convert::Infallible| -> SyncIndexError { match e {} },
        )
        .collect_async(),
    )
    .await?;
    // 改变视图顺序后，条件包装顺序同步改变：外层身份→反向→过滤→底层 DSL。
    let selected_nodes = SelectionIndependent::new(nodes);
    let selected_edges = SelectionIndependent::new(edges);
    let direction_nodes = DirectionIndependent::new(&selected_nodes);
    let direction_edges = DirectionIndependent::new(&selected_edges);
    let outer_nodes = IdentityIndependent::new(&direction_nodes);
    let outer_edges = IdentityIndependent::new(&direction_edges);
    let view = graph_index::IndexedAsyncRead::new(graph)
        .filter_edges(|_: SparseEdgeId| true)
        .reversed()
        .map_ids(QueryNodeMapping, QueryEdgeMapping);
    let query = graph_query::query(&view)
        .async_nodes_by_query(&outer_nodes)
        .async_edges(graph_query::EdgeDirection::Incoming, &outer_edges);
    send(
        graph_query::async_target_with_error(
            query,
            |e: std::convert::Infallible| -> SyncIndexError { match e {} },
        )
        .collect_async(),
    )
    .await?;
    Ok(())
}
use graph_core::{EdgeAccess, EdgeIds, EdgeRef, NodeAccess, NodeIds, NodeRef};
use graph_index::ExecuteQuery;

// 索引候选错误与端点 Infallible 不同，显式统一到 SyncIndexError 后继续单项读取。
#[allow(dead_code)]
async fn async_subgraph_index_errors<M, W, NS, ES, NQ, EQ>(
    graph: &IndexedGraph<SparseGraph<M, W>, NodeIndexes<M, NS>, EdgeIndexes<W, ES>>,
    nodes: &NQ,
    edges: &EQ,
    selected: SparseNodeId,
) -> Result<(), graph_query::TraversalError<SyncIndexError>>
where
    M: Sync,
    W: Sync,
    NS: ModelIndexes<M, SparseNodeId> + Sync,
    ES: ModelIndexes<W, SparseEdgeId> + Sync,
    NS::Config: Sync,
    ES::Config: Sync,
    NQ: ExecuteQuery<M, SparseNodeId, NS> + Sync,
    EQ: ExecuteQuery<W, SparseEdgeId, ES> + Sync,
{
    use graph_adaptor::{
        DirectionIndependent, GraphAdaptExt, SelectionIndependent, SubgraphReadError,
    };
    use graph_query::AsyncTraversalExt;
    fn send<F: std::future::Future + Send>(future: F) -> F {
        future
    }
    fn unify(error: SubgraphReadError<SyncIndexError, std::convert::Infallible>) -> SyncIndexError {
        match error {
            SubgraphReadError::Candidate(error) => error,
            SubgraphReadError::Endpoints(error) => match error {},
        }
    }
    let direction_nodes = DirectionIndependent::new(nodes);
    let direction_edges = DirectionIndependent::new(edges);
    let selected_nodes = SelectionIndependent::new(&direction_nodes);
    let selected_edges = SelectionIndependent::new(&direction_edges);
    let reversed_first = graph_index::IndexedAsyncRead::new(graph)
        .reversed()
        .filter_nodes(|id| id == selected);
    let query = graph_query::query(&reversed_first).async_nodes_by_query(&selected_nodes);
    let query = graph_query::async_edges_with_error(
        query,
        graph_query::EdgeDirection::Incoming,
        &selected_edges,
        unify,
    );
    send(
        graph_query::async_source_with_error(
            query,
            |e: std::convert::Infallible| -> SyncIndexError { match e {} },
        )
        .collect_async(),
    )
    .await?;
    let nodes = SelectionIndependent::new(nodes);
    let edges = SelectionIndependent::new(edges);
    let view = graph_index::IndexedAsyncRead::new(graph).filter_nodes(|id| id == selected);
    let query = graph_query::query(&view).async_nodes_by_query(&nodes);
    let query =
        graph_query::async_edges_with_error(query, graph_query::EdgeDirection::Both, &edges, unify);
    let query = query.async_read_edge_context(
        |edge, ()| Ok::<_, SyncIndexError>(Some(graph_core::EdgeRef::id(edge))),
        |e: std::convert::Infallible| -> SyncIndexError { match e {} },
    );
    let query = graph_query::async_target_with_error(
        query,
        |e: std::convert::Infallible| -> SyncIndexError { match e {} },
    );
    send(query.collect_async()).await?;
    let query = graph_query::query(&view).async_edges_by_query(&edges);
    let query = graph_query::async_map_execution_error(query, unify);
    send(
        graph_query::async_source_with_error(
            query,
            |e: std::convert::Infallible| -> SyncIndexError { match e {} },
        )
        .collect_async(),
    )
    .await?;
    // 外层反向先解方向包装，内层子图再解选择包装。
    let reversed_nodes = DirectionIndependent::new(&nodes);
    let reversed_edges = DirectionIndependent::new(&edges);
    let reversed = view.reversed();
    let query = graph_query::query(&reversed).async_nodes_by_query(&reversed_nodes);
    let query = graph_query::async_edges_with_error(
        query,
        graph_query::EdgeDirection::Outgoing,
        &reversed_edges,
        unify,
    );
    let query = graph_query::async_target_with_error(
        query,
        |e: std::convert::Infallible| -> SyncIndexError { match e {} },
    );
    send(query.collect_async()).await?;
    Ok(())
}

// 调用方保证 NQ/EQ 满足取交集等价；下面 consume 传入实际属性组合及排序表达式。
#[allow(dead_code)]
fn filtered_index_conditions<M, W, NS, ES, NQ, EQ>(
    graph: &IndexedGraph<SparseGraph<M, W>, NodeIndexes<M, NS>, EdgeIndexes<W, ES>>,
    nodes: &NQ,
    edges: &EQ,
    selected: SparseNodeId,
) -> Result<(), graph_query::TraversalError<SyncIndexError>>
where
    NS: ModelIndexes<M, SparseNodeId>,
    ES: ModelIndexes<W, SparseEdgeId>,
    NQ: ExecuteQuery<M, SparseNodeId, NS>,
    EQ: ExecuteQuery<W, SparseEdgeId, ES>,
{
    use graph_adaptor::{DirectionIndependent, GraphAdaptExt, SelectionIndependent};
    use graph_query::TraversalExt;
    let nodes = SelectionIndependent::new(nodes);
    let edges = SelectionIndependent::new(edges);
    let view = graph.filter_nodes(|id| id == selected);
    graph_query::query(&view)
        .nodes_by_query(&nodes)
        .edges(graph_query::EdgeDirection::Both, &edges)
        .target()
        .collect()?;
    graph_query::query(&view)
        .edges_by_query(&edges)
        .source()
        .collect()?;
    let view = graph.filter_edges(|_| true);
    graph_query::query(&view)
        .nodes_by_query(&nodes)
        .edges(graph_query::EdgeDirection::Incoming, &edges)
        .target()
        .collect()?;
    graph_query::query(&view)
        .edges_by_query(&edges)
        .source()
        .collect()?;
    // 本消费者另要求原条件方向无关，以验证两层视图包装的索引查询接线。
    let nodes = DirectionIndependent::new(&nodes);
    let edges = DirectionIndependent::new(&edges);
    let view = view.reversed();
    graph_query::query(&view)
        .nodes_by_query(&nodes)
        .edges(graph_query::EdgeDirection::Outgoing, &edges)
        .target()
        .collect()?;
    Ok(())
}

// 具体 DSL 类型由表达式构造，不以任意 NQ/EQ 掩盖组合和排序约束。
#[allow(dead_code)]
async fn async_reversed_property_dsl<M, E, NS, ES, K, L, EK>(
    graph: &IndexedGraph<SparseGraph<M, E>, NodeIndexes<M, NS>, EdgeIndexes<E, ES>>,
    key: K,
    other: L,
    edge_key: EK,
    value: K::Value,
    other_value: L::Value,
    edge_value: EK::Value,
    selected: SparseNodeId,
) -> Result<(), graph_query::TraversalError<SyncIndexError>>
where
    M: Sync,
    E: Sync,
    K: SchemaKey + PropertyReplace<Model = M> + Sync,
    K::Value: Ord + Sync,
    L: PropertyReplace<Model = M> + Sync,
    L::Value: Eq + Sync,
    EK: PropertyReplace<Model = E> + Sync,
    EK::Value: Eq + Sync,
    NS: ModelIndexes<M, SparseNodeId>
        + FieldLookup<K, SparseNodeId>
        + FieldLookup<L, SparseNodeId>
        + Sync,
    ES: ModelIndexes<E, SparseEdgeId> + FieldLookup<EK, SparseEdgeId> + Sync,
    NS::Config: Sync,
    ES::Config: Sync,
{
    let filter = key.clone().eq(value).and(other.eq(other_value));
    let sorted = filter.ordered(key, SortDirection::Ascending);
    let edge_filter = edge_key.eq(edge_value);
    async_reversed_index_conditions(graph, &sorted, &edge_filter).await?;
    async_translated_index_conditions(graph, &sorted, &edge_filter).await?;
    async_subgraph_index_errors(graph, &sorted, &edge_filter, selected).await
}

// NQ/EQ 由调用方保证方向无关；真实多字段索引包装，不增加 Clone/static。
#[allow(dead_code)]
fn reversed_index_conditions<M, W, NS, ES, NQ, EQ>(
    graph: &IndexedGraph<SparseGraph<M, W>, NodeIndexes<M, NS>, EdgeIndexes<W, ES>>,
    nodes: &NQ,
    edges: &EQ,
) -> Result<(), graph_query::TraversalError<SyncIndexError>>
where
    NS: ModelIndexes<M, SparseNodeId>,
    ES: ModelIndexes<W, SparseEdgeId>,
    NQ: ExecuteQuery<M, SparseNodeId, NS>,
    EQ: ExecuteQuery<W, SparseEdgeId, ES>,
{
    use graph_adaptor::{DirectionIndependent, GraphAdaptExt};
    use graph_query::TraversalExt;
    let nodes = DirectionIndependent::new(nodes);
    let edges = DirectionIndependent::new(edges);
    let view = graph.reversed();
    graph_query::query(&view)
        .nodes_by_query(&nodes)
        .edges(graph_query::EdgeDirection::Outgoing, &edges)
        .target()
        .collect()?;
    let query = graph_query::query(&view).edges_by_query(&edges);
    query.source().collect()?;
    Ok(())
}
#[allow(dead_code)]
async fn async_reversed_index_conditions<M, W, NS, ES, NQ, EQ>(
    graph: &IndexedGraph<SparseGraph<M, W>, NodeIndexes<M, NS>, EdgeIndexes<W, ES>>,
    nodes: &NQ,
    edges: &EQ,
) -> Result<(), graph_query::TraversalError<SyncIndexError>>
where
    M: Sync,
    W: Sync,
    NS: ModelIndexes<M, SparseNodeId> + Sync,
    ES: ModelIndexes<W, SparseEdgeId> + Sync,
    NS::Config: Sync,
    ES::Config: Sync,
    NQ: ExecuteQuery<M, SparseNodeId, NS> + Sync,
    EQ: ExecuteQuery<W, SparseEdgeId, ES> + Sync,
{
    use graph_adaptor::{DirectionIndependent, GraphAdaptExt};
    use graph_query::AsyncTraversalExt;
    fn send<F: std::future::Future + Send>(future: F) -> F {
        future
    }
    let nodes = DirectionIndependent::new(nodes);
    let edges = DirectionIndependent::new(edges);
    let view = graph_index::IndexedAsyncRead::new(graph).reversed();
    let query = graph_query::query(&view)
        .async_nodes_by_query(&nodes)
        .async_edges(graph_query::EdgeDirection::Incoming, &edges);
    send(
        graph_query::async_target_with_error(
            query,
            |error: std::convert::Infallible| -> SyncIndexError { match error {} },
        )
        .collect_async(),
    )
    .await?;
    let query = graph_query::query(&view).async_edges_by_query(&edges);
    send(
        graph_query::async_source_with_error(
            query,
            |error: std::convert::Infallible| -> SyncIndexError { match error {} },
        )
        .collect_async(),
    )
    .await?;
    Ok(())
}

// 全图与边 ID 起点不要求索引 Ready，也不要求模型 Clone/static。
#[allow(dead_code)]
fn indexed_identity_sources<M, W, NS, ES>(
    graph: &IndexedGraph<SparseGraph<M, W>, NodeIndexes<M, NS>, EdgeIndexes<W, ES>>,
    ids: Vec<SparseEdgeId>,
) -> Result<(), graph_query::TraversalError<std::convert::Infallible>>
where
    NS: ModelIndexes<M, SparseNodeId>,
    ES: ModelIndexes<W, SparseEdgeId>,
{
    use graph_query::TraversalExt;
    graph_query::query(graph)
        .all_nodes()
        .out_edges()
        .target()
        .collect()?;
    graph_query::query(graph).all_edges().source().collect()?;
    graph_query::query(graph)
        .edges_by_id(ids)
        .target()
        .collect()?;
    Ok(())
}
#[allow(dead_code)]
async fn indexed_async_identity_sources<M, W, NS, ES>(
    graph: &IndexedGraph<SparseGraph<M, W>, NodeIndexes<M, NS>, EdgeIndexes<W, ES>>,
    ids: Vec<SparseEdgeId>,
) -> Result<(), graph_query::TraversalError<std::convert::Infallible>>
where
    M: Sync,
    W: Sync,
    NS: ModelIndexes<M, SparseNodeId> + Sync,
    ES: ModelIndexes<W, SparseEdgeId> + Sync,
    NS::Config: Sync,
    ES::Config: Sync,
{
    use graph_query::AsyncTraversalExt;
    fn send<F: std::future::Future + Send>(future: F) -> F {
        future
    }
    let view = graph_index::IndexedAsyncRead::new(graph);
    send(
        graph_query::query(&view)
            .async_all_nodes()
            .async_out_edges()
            .async_target()
            .collect_async(),
    )
    .await?;
    send(
        graph_query::query(&view)
            .async_all_edges()
            .async_source()
            .collect_async(),
    )
    .await?;
    send(
        graph_query::query(&view)
            .async_edges_by_id(ids)
            .async_target()
            .collect_async(),
    )
    .await?;
    Ok(())
}

// 真实多字段索引包装：节点条件起点、局部边条件、端点及收集。
#[allow(dead_code)]
fn indexed_adjacent<M, E, NS, ES, NQ, EQ>(
    graph: &graph_index::IndexedGraph<
        graph_storage::SparseGraph<M, E>,
        graph_index::NodeIndexes<M, NS>,
        graph_index::EdgeIndexes<E, ES>,
    >,
    nodes: &NQ,
    edges: &EQ,
) -> Result<(), graph_query::TraversalError<graph_index::SyncIndexError>>
where
    NS: graph_index::ModelIndexes<M, graph_storage::SparseNodeId>,
    ES: graph_index::ModelIndexes<E, graph_storage::SparseEdgeId>,
    NQ: ExecuteQuery<M, graph_storage::SparseNodeId, NS>,
    EQ: ExecuteQuery<E, graph_storage::SparseEdgeId, ES>,
{
    use graph_query::TraversalExt;
    graph_query::query(graph)
        .nodes_by_query(nodes)
        .edges(graph_query::EdgeDirection::Both, edges)
        .target()
        .collect()?;
    Ok(())
}

#[allow(dead_code)]
async fn indexed_async_adjacent<M, E, NS, ES, NQ, EQ>(
    graph: &graph_index::IndexedGraph<
        graph_storage::SparseGraph<M, E>,
        graph_index::NodeIndexes<M, NS>,
        graph_index::EdgeIndexes<E, ES>,
    >,
    nodes: &NQ,
    edges: &EQ,
) -> Result<(), graph_query::TraversalError<graph_index::SyncIndexError>>
where
    M: Sync,
    E: Sync,
    NS: graph_index::ModelIndexes<M, graph_storage::SparseNodeId> + Sync,
    ES: graph_index::ModelIndexes<E, graph_storage::SparseEdgeId> + Sync,
    NS::Config: Sync,
    ES::Config: Sync,
    NQ: ExecuteQuery<M, graph_storage::SparseNodeId, NS> + Sync,
    EQ: ExecuteQuery<E, graph_storage::SparseEdgeId, ES> + Sync,
{
    use graph_query::AsyncTraversalExt;
    let view = graph_index::IndexedAsyncRead::new(graph);
    let query = graph_query::query(&view)
        .async_nodes_by_query(nodes)
        .async_edges(graph_query::EdgeDirection::Both, edges);
    let query = graph_query::async_target_with_error(
        query,
        |error: std::convert::Infallible| -> graph_index::SyncIndexError { match error {} },
    );
    query.collect_async().await?;
    Ok(())
}

// 验证临时引用包装不能直接返回 weight 的问题由局部 guard 缓冲解决。
#[allow(dead_code)]
fn read_rows<M, E, S, Q>(graph: &SparseGraph<M, E>, indexes: &S, query: &Q)
where
    Q: ExecuteQuery<M, SparseNodeId, S> + ExecuteQuery<E, SparseEdgeId, S>,
{
    let nodes: Vec<_> = graph.node_ids().filter_map(|id| graph.node(id)).collect();
    let _node_ids = <Q as ExecuteQuery<M, SparseNodeId, S>>::execute(
        query,
        nodes.iter().map(|n| (n.id(), n.weight())),
        indexes,
    );
    let edges: Vec<_> = graph.edge_ids().filter_map(|id| graph.edge(id)).collect();
    let _edge_ids = <Q as ExecuteQuery<E, SparseEdgeId, S>>::execute(
        query,
        edges.iter().map(|e| (e.id(), e.weight())),
        indexes,
    );
}
use graph_core::{PropertyIndexConfig, PropertyReplace};
use graph_index::{
    ConfigureField, EdgeIndexes, FieldLookup, IndexedGraph, ModelIndexes, NodeIndexes,
    PrepareField, SchemaKey, SyncIndexError,
};
use graph_core::{EdgeSearch, NodeSearch};
use graph_index::{PredicateExt, PropertyQueryExt, SortDirection};
use graph_storage::{SparseEdgeId, SparseGraph, SparseNodeId};

/// graph/config/key/value 来自消费者；本函数不被测试运行，只由编译器检查完整组合。
/// 两节点字段组合后排序，并独立搜索及修改边；不对模型施加 Clone/static。
#[allow(dead_code)]
fn consume<M, E, NS, ES, K, L, EK>(
    graph: &mut IndexedGraph<SparseGraph<M, E>, NodeIndexes<M, NS>, EdgeIndexes<E, ES>>,
    config: &mut NS::Config,
    override_config: PropertyIndexConfig<K>,
    key: K,
    other: L,
    edge_key: EK,
    value: K::Value,
    other_value: L::Value,
    edge_value: EK::Value,
    node: SparseNodeId,
    edge: SparseEdgeId,
) -> Result<(), SyncIndexError>
where
    K: SchemaKey + PropertyReplace<Model = M>,
    K::Value: Ord,
    L: PropertyReplace<Model = M>,
    L::Value: Eq,
    EK: PropertyReplace<Model = E>,
    EK::Value: Eq,
    NS: ModelIndexes<M, SparseNodeId>
        + FieldLookup<K, SparseNodeId>
        + FieldLookup<L, SparseNodeId>
        + PrepareField<K, SparseNodeId>,
    NS::Config: ConfigureField<K>,
    ES: ModelIndexes<E, SparseEdgeId>
        + FieldLookup<EK, SparseEdgeId>
        + PrepareField<EK, SparseEdgeId>,
{
    // 配置覆盖仅核查签名；实际应在构造前调用，不在线改变 graph。
    let _configuration_result = config.configure(override_config);
    let filter = key.clone().eq(value).and(other.eq(other_value));
    let sorted = filter.ordered(key, SortDirection::Ascending);
    let _nodes: Vec<SparseNodeId> = NodeSearch::search_nodes(graph, &sorted)?.collect();
    // 同一类型化属性条件可作为惰性 Traversal 起点；终结消费后不阻止后续受控修改。
    let _traversal_count = graph_query::count(graph_query::query(&*graph).nodes_by_query(&sorted));
    let edge_filter = edge_key.eq(edge_value);
    let _edge_count = graph_query::count(graph_query::query(&*graph).edges_by_query(&edge_filter));
    let _edges: Vec<SparseEdgeId> = EdgeSearch::search_edges(graph, &edge_filter)?.collect();
    // 具体属性组合及排序条件均只读取权重字段，满足方向无关前提。
    let _reversed_result = reversed_index_conditions(&*graph, &sorted, &edge_filter);
    let _translated_result = translated_index_conditions(&*graph, &sorted, &edge_filter);
    let _filtered_result = filtered_index_conditions(&*graph, &sorted, &edge_filter, node);
    graph.set_edge_property(edge, edge_filter.key, edge_filter.value)?;
    graph.set_node_property(node, sorted.filter.left.key, sorted.filter.left.value)?;
    graph.remove_edge(edge)?;
    graph.remove_node(node)?;
    Ok(())
}

/// source 与两份配置转移给包装；仅检查构造、配置关联和重建签名。
#[allow(dead_code)]
fn construct<M, E, NS, ES>(source: SparseGraph<M, E>, nodes: NS::Config, edges: ES::Config)
where
    NS: ModelIndexes<M, SparseNodeId>,
    ES: ModelIndexes<E, SparseEdgeId>,
{
    type Graph<M, E, NS, ES> =
        IndexedGraph<SparseGraph<M, E>, NodeIndexes<M, NS>, EdgeIndexes<E, ES>>;
    let result = Graph::<M, E, NS, ES>::new(source, nodes, edges);
    if let Ok(mut graph) = result {
        let _rebuild_result = graph.rebuild_indexes();
    }
}
