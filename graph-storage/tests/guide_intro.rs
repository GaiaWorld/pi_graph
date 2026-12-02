use graph_core::{AsyncNodeAccess, EdgeEndpoints, GraphInsert, GraphRemove, NodeAccess, NodeRef};
use graph_query::{AsyncTraversalExt, EdgeDirection::Outgoing, QueryExt, TraversalExt};
use graph_storage::{SparseAsyncRead, SparseGraph};
use std::{
    convert::Infallible,
    future::Future,
    task::{Context, Poll, Waker},
};

fn ready<F: Future>(future: F) -> F::Output {
    match std::pin::pin!(future).poll(&mut Context::from_waker(Waker::noop())) {
        Poll::Ready(value) => value,
        Poll::Pending => panic!("本地 Sparse 示例应立即就绪"),
    }
}

#[test]
fn getting_started() {
    // ANCHOR: basic
    use graph_core::GraphInsert;
    use graph_query::{QueryExt, TraversalExt};
    use graph_storage::SparseGraph;

    let mut graph = SparseGraph::new();
    let a = graph.insert_node("甲").unwrap();
    let b = graph.insert_node("乙").unwrap();
    graph.insert_edge(a, b, "认识").unwrap();
    let found = graph
        .query()
        .nodes_by_id([a])
        .out_edges()
        .target()
        .first()
        .unwrap();
    assert_eq!(found.unwrap().position.id, b);
    // ANCHOR_END: basic
    ready(async {
        // ANCHOR: basic_async
        use graph_query::AsyncTraversalExt;
        use graph_storage::SparseAsyncRead;

        let view = SparseAsyncRead::new(&graph);
        let found = view
            .query()
            .async_nodes_by_id([a])
            .async_out_edges()
            .async_target()
            .first_async()
            .await
            .unwrap();
        assert_eq!(found.unwrap().position.id, b);
        // ANCHOR_END: basic_async
    });
}

#[test]
fn defined_model() {
    // ANCHOR: model
    enum Node<'a> {
        Person(&'a str),
        Project { title: String },
    }
    enum Relation {
        Knows,
        Created,
    }
    let name = String::from("甲");
    let mut graph = SparseGraph::<Node<'_>, Relation>::new();
    let person = graph.insert_node(Node::Person(&name)).unwrap();
    let project = graph
        .insert_node(Node::Project {
            title: "地图".into(),
        })
        .unwrap();
    graph
        .insert_edge(person, project, Relation::Created)
        .unwrap();
    let title = graph
        .query()
        .nodes_by_id([project])
        .map_node(|node, ()| {
            Ok(match node.weight() {
                Node::Project { title } => title.clone(),
                Node::Person(name) => (*name).to_owned(),
            })
        })
        .next()
        .unwrap()
        .unwrap();
    assert_eq!(title, "地图");
    // ANCHOR_END: model
    graph.insert_edge(person, person, Relation::Knows).unwrap();
}

#[test]
fn predicate_and_text() {
    let mut graph = SparseGraph::<_, ()>::new();
    let a = graph.insert_node("地图项目").unwrap();
    graph.insert_node("样例").unwrap();
    // ANCHOR: scan
    let is_project = |name: &&str| name.ends_with("项目");
    let found = graph
        .query()
        .nodes_by_query(&is_project)
        .first()
        .unwrap()
        .unwrap();
    assert_eq!(found.position.id, a);
    // ANCHOR_END: scan
    // ANCHOR: text
    let keyword = "地图";
    let contains_word = |name: &&str| name.contains(keyword);
    assert_eq!(
        graph
            .query()
            .nodes_by_query(&contains_word)
            .count()
            .unwrap(),
        1
    );
    // ANCHOR_END: text
}

#[test]
fn edits() {
    // ANCHOR: edit
    let mut graph = SparseGraph::new();
    let a = graph.insert_node("甲").unwrap();
    let b = graph.insert_node("乙").unwrap();
    let edge = graph.insert_edge(a, b, "认识").unwrap();
    assert_eq!(graph.endpoints(edge), Some((a, b)));
    assert_eq!(*graph.node(a).unwrap().weight(), "甲");
    assert!(graph.remove_node(b).unwrap());
    assert!(graph.endpoints(edge).is_none());
    // ANCHOR_END: edit
    ready(async {
        // ANCHOR: edit_async
        let view = SparseAsyncRead::new(&graph);
        assert_eq!(*view.node(a).await.unwrap().unwrap().weight(), "甲");
        assert!(view.node(b).await.unwrap().is_none());
        // ANCHOR_END: edit_async
    });
}

#[test]
fn two_hops() {
    let mut graph = SparseGraph::new();
    let a = graph.insert_node("甲").unwrap();
    let b = graph.insert_node("乙").unwrap();
    let project = graph.insert_node("项目").unwrap();
    graph.insert_edge(a, b, "认识").unwrap();
    graph.insert_edge(b, project, "创建").unwrap();
    let knows = |e: &&str| *e == "认识";
    let created = |e: &&str| *e == "创建";
    // ANCHOR: walk
    let projects = graph
        .query()
        .nodes_by_id([a])
        .edges(Outgoing, &knows)
        .target()
        .edges(Outgoing, &created)
        .target()
        .map_node(|n, ()| Ok(n.weight().to_string()))
        .collect::<Result<Vec<_>, _>>()
        .unwrap();
    assert_eq!(projects, ["项目"]);
    // ANCHOR_END: walk
    ready(async {
        // ANCHOR: walk_async
        let view = SparseAsyncRead::new(&graph);
        let no_error = |e: Infallible| match e {};
        let projects: Vec<_> = view
            .query()
            .async_nodes_by_id([a])
            .async_edges(Outgoing, &knows)
            .async_target()
            .async_edges(Outgoing, &created)
            .async_target()
            .async_map_node(|n, ()| Ok(n.weight().to_string()), no_error)
            .collect_into_async()
            .await
            .unwrap();
        assert_eq!(projects, ["项目"]);
        // ANCHOR_END: walk_async
    });
}
