use graph_core::{GraphInsert, NodeProperty, PropertyKey, PropertyReplace};
use graph_index::Equal;
use graph_index::{HashIndex, IndexEnd, IndexedGraph};
use graph_storage::{SparseGraph, SparseNodeId};

#[derive(Debug)]
enum Person {
    User(String),
    Other,
}
#[derive(Clone, Copy, PartialEq, Eq)]
struct Username;
impl PropertyKey for Username {
    type Model = Person;
    type Value = String;
    fn read<'a>(&self, model: &'a Person) -> Option<&'a String> {
        match model {
            Person::User(name) => Some(name),
            Person::Other => None,
        }
    }
}
impl NodeProperty for Username {
    type Value = String;
}
impl PropertyReplace for Username {
    fn replace(&self, model: &mut Person, value: String) -> Result<String, String> {
        match model {
            Person::User(name) => {
                let old = std::mem::replace(name, value);
                if name == "!panic" {
                    panic!("模拟字段提交后中断");
                }
                Ok(old)
            }
            Person::Other => Err(value),
        }
    }
}

#[test]
fn interrupted_update_blocks_queries_until_rebuild() {
    use graph_index::IndexState;
    use std::panic::{catch_unwind, AssertUnwindSafe};
    let mut graph = Graph::new(SparseGraph::new(), Username, ()).unwrap();
    let id = graph.insert_node(Person::User("before".into())).unwrap();
    // ANCHOR: index_rebuild
    let result = catch_unwind(AssertUnwindSafe(|| {
        let _ = graph.set_node_property(id, Username, "!panic".into());
    }));
    assert!(result.is_err());
    assert_eq!(graph.index_state(), IndexState::Invalid);
    let query = Equal {
        key: Username,
        value: "before".to_owned(),
    };
    assert!(graph.search_nodes(&query).is_err());
    assert!(graph.insert_node(Person::Other).is_err());
    graph.rebuild_indexes().unwrap();
    assert_eq!(graph.index_state(), IndexState::Ready);
    assert!(find(&graph, "before").is_empty());
    assert_eq!(find(&graph, "!panic"), vec![id]);
    // ANCHOR_END: index_rebuild
}
type Graph = IndexedGraph<SparseGraph<Person, ()>, HashIndex<Username, SparseNodeId>, IndexEnd>;

// 完整选取索引候选后，再走受控字段更新接口。
fn rename_matches(
    graph: &mut Graph,
    before: &str,
    after: &str,
) -> Result<
    graph_query::WriteReport<SparseNodeId, graph_index::NodeHashError>,
    graph_index::IndexedGraphError<std::convert::Infallible, std::convert::Infallible>,
> {
    graph_query::select_and_write(
        graph,
        |view| {
            let query = Equal {
                key: Username,
                value: before.to_owned(),
            };
            Ok(view.search_nodes(&query)?.collect())
        },
        |graph, &id| graph.set_node_property(id, Username, after.to_owned()),
    )
}
fn find(graph: &Graph, name: &str) -> Vec<SparseNodeId> {
    let query = Equal {
        key: Username,
        value: name.to_owned(),
    };
    graph.search_nodes(&query).unwrap().collect()
}

#[test]
fn guide_hash_lookup_and_batch_rename_keep_index_current() {
    // ANCHOR: guide_hash
    let mut graph = Graph::new(SparseGraph::new(), Username, ()).unwrap();
    let id = graph.insert_node(Person::User("alice".into())).unwrap();
    let before = Equal {
        key: Username,
        value: "alice".into(),
    };
    assert_eq!(
        graph.search_nodes(&before).unwrap().collect::<Vec<_>>(),
        [id]
    );

    let report = rename_matches(&mut graph, "alice", "bob").unwrap();
    assert_eq!(report.completed, 1);
    assert!(report.failure.is_none());
    assert!(graph.search_nodes(&before).unwrap().next().is_none());
    assert_eq!(find(&graph, "bob"), [id]);
    // ANCHOR_END: guide_hash
}

#[test]
fn builds_hash_index_from_existing_graph_with_duplicates_and_other_variants() {
    let mut source = SparseGraph::new();
    let alice = source.insert_node(Person::User("alice".into())).unwrap();
    let alice2 = source.insert_node(Person::User("alice".into())).unwrap();
    source.insert_node(Person::Other).unwrap();
    let graph = Graph::new(source, Username, ()).unwrap();
    let found = find(&graph, "alice");
    assert_eq!(found.len(), 2);
    assert!(found.contains(&alice));
    assert!(found.contains(&alice2));
    assert!(find(&graph, "missing").is_empty());
}

#[test]
fn insert_update_remove_keep_hash_results_current_without_rebuilding() {
    let mut graph = Graph::new(SparseGraph::new(), Username, ()).unwrap();
    let a = graph.insert_node(Person::User("alice".into())).unwrap();
    let b = graph.insert_node(Person::User("alice".into())).unwrap();
    let other = graph.insert_node(Person::Other).unwrap();
    graph.set_node_property(a, Username, "bob".into()).unwrap();
    assert_eq!(find(&graph, "alice"), vec![b]);
    assert_eq!(find(&graph, "bob"), vec![a]);
    assert!(graph
        .set_node_property(other, Username, "no".into())
        .is_err());
    assert!(find(&graph, "no").is_empty());
    assert!(graph.remove_node(a).unwrap());
    assert!(!graph.remove_node(a).unwrap());
    assert!(graph.set_node_property(a, Username, "gone".into()).is_err());
    assert!(find(&graph, "bob").is_empty());
    let replacement = graph.insert_node(Person::User("carol".into())).unwrap();
    assert_ne!(replacement, a);
    assert_eq!(find(&graph, "carol"), vec![replacement]);
    assert_eq!(find(&graph, "alice"), vec![b]);
    graph.rebuild_indexes().unwrap();
    assert_eq!(find(&graph, "carol"), vec![replacement]);
}
