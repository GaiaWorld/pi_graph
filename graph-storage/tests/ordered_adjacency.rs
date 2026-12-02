use graph_core::*;
use graph_storage::{DenseGraph, SparseGraph};
use std::fmt::Debug;

// 完整公开读取快照，保留枚举及邻接次序，错误前后逐项比较。
fn observable<G>(graph: &G) -> String
where
    G: NodeIds
        + EdgeIds
        + NodeAccess<Node = i32>
        + EdgeAccess<Edge = i32>
        + OrderedOutEdges
        + InEdges
        + InNeighbors
        + GraphVersion<Version = u64>,
    G::NodeId: Debug,
    G::EdgeId: Debug,
{
    let nodes = graph
        .node_ids()
        .map(|id| {
            (
                id,
                *graph.node(id).unwrap().weight(),
                graph.out_edges(id).collect::<Vec<_>>(),
                graph.out_neighbors(id).collect::<Vec<_>>(),
                graph.in_edges(id).collect::<Vec<_>>(),
                graph.in_neighbors(id).collect::<Vec<_>>(),
            )
        })
        .collect::<Vec<_>>();
    let edges = graph
        .edge_ids()
        .map(|id| (id, graph.endpoints(id), *graph.edge(id).unwrap().weight()))
        .collect::<Vec<_>>();
    format!("{:?} {:?} {:?}", graph.version(), nodes, edges)
}

// 公共 seam：重排能力与身份、端点、属性、版本和邻接读取的联合契约。
fn complete_order<G>(mut graph: G)
where
    G: GraphInsert<Node = i32, Edge = i32>
        + ReorderOutEdges
        + GraphVersion<Version = u64>
        + NodeIds
        + EdgeIds
        + InEdges
        + InNeighbors
        + EdgeAccess<Edge = i32>
        + NodeAccess<Node = i32>
        + GraphRemove
        + Clone,
    <G as GraphInsert>::Error: Debug,
    <G as ReorderOutEdges>::Error: Debug,
    <G as GraphRemove>::Error: Debug,
    G::NodeId: Debug,
    G::EdgeId: Debug,
{
    let a = graph.insert_node(1).unwrap();
    let b = graph.insert_node(2).unwrap();
    let e0 = graph.insert_edge(a, b, 10).unwrap();
    let e1 = graph.insert_edge(a, a, 20).unwrap();
    let e2 = graph.insert_edge(a, b, 30).unwrap();
    let other = graph.insert_edge(b, a, 40).unwrap();
    let nodes = graph.node_ids().collect::<Vec<_>>();
    let edges = graph.edge_ids().collect::<Vec<_>>();
    let incoming_a = graph.in_edges(a).collect::<Vec<_>>();
    let incoming_b = graph.in_edges(b).collect::<Vec<_>>();
    let version = graph.version();
    assert!(graph.reorder_out_edges(a, &[e2, e0, e1]).unwrap());
    assert_eq!(graph.out_edges(a).collect::<Vec<_>>(), vec![e2, e0, e1]);
    assert_eq!(graph.out_neighbors(a).collect::<Vec<_>>(), vec![b, b, a]);
    assert_eq!(graph.version(), version + 1);
    assert_eq!(graph.node_ids().collect::<Vec<_>>(), nodes);
    assert_eq!(graph.edge_ids().collect::<Vec<_>>(), edges);
    assert_eq!(graph.in_edges(a).collect::<Vec<_>>(), incoming_a);
    assert_eq!(graph.in_edges(b).collect::<Vec<_>>(), incoming_b);
    assert_eq!(graph.out_edges(b).collect::<Vec<_>>(), vec![other]);
    for (edge, target, weight) in [(e0, b, 10), (e1, a, 20), (e2, b, 30)] {
        assert_eq!(graph.endpoints(edge), Some((a, target)));
        assert_eq!(*graph.edge(edge).unwrap().weight(), weight);
    }
    assert!(!graph.reorder_out_edges(a, &[e2, e0, e1]).unwrap());
    assert_eq!(graph.version(), version + 1);
    let unchanged = observable(&graph);
    // 非法排列不能发布任何中间状态。
    for invalid in [
        vec![e0],
        vec![e0, e0, e2],
        vec![e0, e1, other],
        vec![e0, e1, e2, other],
    ] {
        assert!(graph.reorder_out_edges(a, &invalid).is_err());
        assert_eq!(graph.out_edges(a).collect::<Vec<_>>(), vec![e2, e0, e1]);
        assert_eq!(graph.in_edges(b).collect::<Vec<_>>(), incoming_b);
        assert_eq!(graph.edge_ids().collect::<Vec<_>>(), edges);
        assert_eq!(graph.version(), version + 1);
        assert_eq!(observable(&graph), unchanged);
    }
    assert!(graph.reorder_out_edges(a, &[e1, e0, e2]).unwrap());
    let mut cloned = graph.clone();
    assert_eq!(observable(&cloned), observable(&graph));
    assert!(cloned.reorder_out_edges(a, &[e0, e2, e1]).unwrap());
    assert_eq!(graph.out_edges(a).collect::<Vec<_>>(), vec![e1, e0, e2]);
    let appended = graph.insert_edge(a, b, 50).unwrap();
    assert_eq!(
        graph.out_edges(a).collect::<Vec<_>>(),
        vec![e1, e0, e2, appended]
    );
    // 删除末边避免 Dense 搬移；其余边实体的相对顺序保持。
    graph.remove_edge(appended).unwrap();
    assert_eq!(graph.out_edges(a).collect::<Vec<_>>(), vec![e1, e0, e2]);
    let unchanged = observable(&graph);
    assert!(graph.reorder_out_edges(a, &[e1, e0, appended]).is_err());
    assert_eq!(observable(&graph), unchanged);
    let isolated = graph.insert_node(3).unwrap();
    let version = graph.version();
    assert!(!graph.reorder_out_edges(isolated, &[]).unwrap());
    assert_eq!(graph.version(), version);
    graph.remove_node(isolated).unwrap();
    let unchanged = observable(&graph);
    assert!(graph.reorder_out_edges(isolated, &[]).is_err());
    assert!(graph.out_edges(isolated).next().is_none());
    assert!(graph.out_neighbors(isolated).next().is_none());
    assert_eq!(observable(&graph), unchanged);
    fn read_shared<G: OrderedOutEdges + ?Sized>(graph: &G, node: G::NodeId) -> Vec<G::NodeId> {
        let targets = graph
            .out_edges(node)
            .map(|edge| graph.endpoints(edge).unwrap().1)
            .collect::<Vec<_>>();
        assert!(graph.out_neighbors(node).eq(targets.iter().copied()));
        targets
    }
    assert_eq!(read_shared(&&graph, a), vec![a, b, b]);
    // 删除实际重排过的自环，验证 Sparse out_link 反查及 Dense 原位修复。
    graph.remove_edge(e1).unwrap();
    let weights = graph
        .out_edges(a)
        .map(|edge| *graph.edge(edge).unwrap().weight())
        .collect::<Vec<_>>();
    assert_eq!(weights, vec![10, 30]);
    assert_eq!(graph.out_neighbors(a).collect::<Vec<_>>(), vec![b, b]);
    assert_eq!(graph.in_edges(a).count(), 1);
}

fn single_moves<G>(mut graph: G)
where
    G: GraphInsert<Node = i32, Edge = i32>
        + GraphRemove
        + Clone
        + ReorderOutEdges
        + GraphVersion<Version = u64>
        + NodeIds
        + EdgeIds
        + NodeAccess<Node = i32>
        + EdgeAccess<Edge = i32>
        + InEdges
        + InNeighbors,
    <G as GraphInsert>::Error: Debug,
    <G as GraphRemove>::Error: Debug,
    <G as ReorderOutEdges>::Error: Debug,
    G::NodeId: Debug,
    G::EdgeId: Debug,
{
    let a = graph.insert_node(1).unwrap();
    let b = graph.insert_node(2).unwrap();
    let x = graph.insert_edge(a, b, 10).unwrap();
    let y = graph.insert_edge(a, a, 20).unwrap();
    let z = graph.insert_edge(a, b, 30).unwrap();
    let foreign = graph.insert_edge(b, a, 40).unwrap();
    let stale = graph.insert_edge(a, b, 50).unwrap();
    graph.remove_edge(stale).unwrap();
    let missing = graph.insert_node(3).unwrap();
    graph.remove_node(missing).unwrap();
    let version = graph.version();
    // 向前、向后、移末尾；每一步与完整排列入口的全部可观察状态相同。
    for (edge, before, expected) in [
        (z, Some(x), vec![z, x, y]),
        (z, Some(y), vec![x, z, y]),
        (x, None, vec![z, y, x]),
    ] {
        let mut equivalent = graph.clone();
        equivalent.reorder_out_edges(a, &expected).unwrap();
        assert!(graph.move_out_edge_before(a, edge, before).unwrap());
        assert_eq!(observable(&graph), observable(&equivalent));
        assert_eq!(graph.out_edges(a).collect::<Vec<_>>(), expected);
    }
    assert_eq!(graph.version(), version + 3);
    let unchanged = observable(&graph);
    for (edge, before) in [(y, Some(y)), (z, Some(y)), (x, None)] {
        assert!(!graph.move_out_edge_before(a, edge, before).unwrap());
        assert_eq!(observable(&graph), unchanged);
    }
    for (node, edge, before) in [
        (a, foreign, Some(x)),
        (a, x, Some(foreign)),
        (a, stale, None),
        (a, x, Some(stale)),
        (missing, x, None),
        (b, x, Some(x)),
    ] {
        assert!(graph.move_out_edge_before(node, edge, before).is_err());
        assert_eq!(observable(&graph), unchanged);
    }
}

#[test]
fn sparse_single_moves() {
    single_moves(SparseGraph::new());
}

#[test]
fn dense_single_moves() {
    single_moves(DenseGraph::new());
}

#[test]
fn sparse_complete_order_preserves_graph() {
    complete_order(SparseGraph::new());
}

#[test]
fn dense_reordered_entities_survive_edge_and_node_relocation() {
    let mut graph = DenseGraph::<i32, i32>::new();
    let hole = graph.insert_node(0).unwrap();
    let b = graph.insert_node(2).unwrap();
    let a = graph.insert_node(1).unwrap();
    let e0 = graph.insert_edge(a, b, 10).unwrap();
    let e1 = graph.insert_edge(a, a, 20).unwrap();
    let e2 = graph.insert_edge(a, b, 30).unwrap();
    let e3 = graph.insert_edge(a, b, 40).unwrap();
    // ANCHOR: storage_reorder
    assert!(graph.reorder_out_edges(a, &[e2, e3, e0, e1]).unwrap());
    assert_eq!(graph.out_edges(a).collect::<Vec<_>>(), [e2, e3, e0, e1]);
    assert_eq!(graph.endpoints(e2), Some((a, b)));
    // ANCHOR_END: storage_reorder
    graph.remove_edge(e0).unwrap();
    assert!(graph.edge(e0).is_none());
    assert!(graph.edge(e3).is_none());
    let moved = graph
        .edge_ids()
        .find(|&id| *graph.edge(id).unwrap().weight() == 40)
        .unwrap();
    assert_ne!(moved, e3);
    assert_eq!(graph.out_edges(a).collect::<Vec<_>>(), vec![e2, moved, e1]);
    assert_eq!(graph.in_edges(b).collect::<Vec<_>>(), vec![e2, moved]);
    graph.remove_node(hole).unwrap();
    assert!(graph.node(a).is_none());
    assert!(graph.node(hole).is_none());
    let relocated = graph
        .node_ids()
        .find(|&id| *graph.node(id).unwrap().weight() == 1)
        .unwrap();
    assert_eq!(
        graph.out_edges(relocated).collect::<Vec<_>>(),
        vec![e2, moved, e1]
    );
    assert_eq!(
        graph.out_neighbors(relocated).collect::<Vec<_>>(),
        vec![b, b, relocated]
    );
    assert_eq!(graph.in_edges(relocated).collect::<Vec<_>>(), vec![e1]);
    assert_eq!(graph.endpoints(e1), Some((relocated, relocated)));
    assert_eq!(graph.endpoints(moved), Some((relocated, b)));
    let before = observable(&graph);
    assert!(graph.reorder_out_edges(a, &[]).is_err());
    assert!(graph.reorder_out_edges(relocated, &[e2, e3, e1]).is_err());
    assert_eq!(observable(&graph), before);
    assert!(graph
        .reorder_out_edges(relocated, &[e1, moved, e2])
        .unwrap());
    graph.remove_node(relocated).unwrap();
    assert_eq!(graph.edge_count(), 0);
    assert!(graph.in_edges(b).next().is_none());
}

#[test]
fn dense_complete_order_preserves_graph() {
    complete_order(DenseGraph::new());
}
