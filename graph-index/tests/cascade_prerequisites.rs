//! 验证级联设计依赖的既有存储行为，不执行尚未实现的索引路径。
use graph_core::{
    EdgeAccess, EdgeRef, GraphInsert, GraphRemove, GraphVersion, InEdges, NodeAccess, OutEdges,
};
use graph_storage::SparseGraph;
use std::collections::HashSet;

#[test]
fn incident_edges_are_readable_before_one_cascade_removal() {
    let mut graph = SparseGraph::new();
    let center = graph.insert_node("center").unwrap();
    let other = graph.insert_node("other").unwrap();
    let remote = graph.insert_node("remote").unwrap();
    let loop_id = graph.insert_edge(center, center, "loop").unwrap();
    let parallel_a = graph.insert_edge(center, other, "parallel-a").unwrap();
    let parallel_b = graph.insert_edge(center, other, "parallel-b").unwrap();
    let incoming = graph.insert_edge(other, center, "incoming").unwrap();
    let unrelated = graph.insert_edge(other, remote, "unrelated").unwrap();

    let raw: Vec<_> = graph
        .out_edges(center)
        .chain(graph.in_edges(center))
        .collect();
    assert_eq!(raw.iter().filter(|id| **id == loop_id).count(), 2);
    let incident: HashSet<_> = raw.into_iter().collect();
    assert_eq!(
        incident,
        HashSet::from([loop_id, parallel_a, parallel_b, incoming])
    );
    let mut weights: Vec<_> = incident
        .iter()
        .map(|id| {
            let edge = graph.edge(*id).unwrap();
            *edge.weight()
        })
        .collect();
    weights.sort_unstable();
    assert_eq!(
        weights,
        vec!["incoming", "loop", "parallel-a", "parallel-b"]
    );

    let version = graph.version();
    assert!(graph.remove_node(center).unwrap());
    assert_eq!(graph.version(), version + 1);
    assert!(graph.node(center).is_none());
    for id in incident {
        assert!(graph.edge(id).is_none());
    }
    assert_eq!(*graph.edge(unrelated).unwrap().weight(), "unrelated");
    assert_eq!(graph.edge_count(), 1);
    assert!(!graph.remove_node(center).unwrap());
    assert_eq!(graph.version(), version + 1);
}
