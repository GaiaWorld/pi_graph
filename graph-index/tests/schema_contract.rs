//! 编译期消费者：只检查公共接口组合，不执行尚未实现的路径。
use graph_core::{EdgeAccess, EdgeIds, EdgeRef, NodeAccess, NodeIds, NodeRef};
use graph_index::ExecuteQuery;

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
use graph_query::{EdgeSearch, NodeSearch, PredicateExt, PropertyQueryExt, SortDirection};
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
    let edge_filter = edge_key.eq(edge_value);
    let _edges: Vec<SparseEdgeId> = EdgeSearch::search_edges(graph, &edge_filter)?.collect();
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
