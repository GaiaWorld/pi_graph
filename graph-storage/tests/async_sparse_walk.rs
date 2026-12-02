use graph_core::{AsyncCursor, AsyncInEdges, AsyncOutEdges, GraphInsert, GraphRemove};
use graph_storage::{SparseAsyncRead, SparseGraph};
use std::future::Future;
use std::task::{Context, Poll, Waker};

fn ready<F: Future + Send>(future: F) -> F::Output {
    match std::pin::pin!(future).poll(&mut Context::from_waker(Waker::noop())) {
        Poll::Ready(output) => output,
        Poll::Pending => panic!("Sparse reads must be immediately ready"),
    }
}

#[test]
fn sparse_async_edges_keep_parallel_ids_and_direction() {
    let mut graph = SparseGraph::new();
    let from = graph.insert_node(()).unwrap();
    let to = graph.insert_node(()).unwrap();
    let stale = graph.insert_node(()).unwrap();
    graph.remove_node(stale).unwrap();
    let first = graph.insert_edge(from, to, ()).unwrap();
    let second = graph.insert_edge(from, to, ()).unwrap();
    let self_loop = graph.insert_edge(to, to, ()).unwrap();
    let view = SparseAsyncRead::new(&graph);

    let mut incoming = ready(view.in_edges(to)).unwrap();
    let mut outgoing = ready(view.out_edges(from)).unwrap();
    drop(incoming.next());
    for edge in [first, second] {
        assert_eq!(ready(incoming.next()).unwrap(), Some(edge));
        assert_eq!(ready(outgoing.next()).unwrap(), Some(edge));
    }
    assert_eq!(ready(incoming.next()).unwrap(), Some(self_loop));
    assert_eq!(ready(outgoing.next()).unwrap(), None);
    assert_eq!(ready(incoming.next()).unwrap(), None);
    assert_eq!(ready(incoming.next()).unwrap(), None);
    let mut empty = ready(view.in_edges(stale)).unwrap();
    assert_eq!(ready(empty.next()).unwrap(), None);
}

#[test]
fn sparse_async_edge_borrows_non_clone_weight_and_preserves_endpoints() {
    use graph_core::{AsyncEdgeAccess, AsyncEdgeEndpoints, EdgeAccess, EdgeRef};

    struct Weight(u32);
    let mut graph = SparseGraph::new();
    let from = graph.insert_node(()).unwrap();
    let to = graph.insert_node(()).unwrap();
    let edge = graph.insert_edge(from, to, Weight(42)).unwrap();
    let stale = graph.insert_edge(to, from, Weight(0)).unwrap();
    graph.remove_edge(stale).unwrap();
    let view = SparseAsyncRead::new(&graph);
    let mut incoming = ready(view.in_edges(to)).unwrap();
    let found = ready(incoming.next()).unwrap().unwrap();
    let borrowed = ready(view.edge(found)).unwrap().unwrap();
    let original = graph.edge(edge).unwrap();
    assert_eq!(borrowed.id(), edge);
    assert_eq!((borrowed.source(), borrowed.target()), (from, to));
    assert_eq!(ready(view.endpoints(found)).unwrap(), Some((from, to)));
    assert_eq!(borrowed.weight().0, 42);
    assert!(std::ptr::eq(borrowed.weight(), original.weight()));
    assert!(ready(view.edge(stale)).unwrap().is_none());
    assert_eq!(ready(incoming.next()).unwrap(), None);
}

#[test]
fn sparse_async_neighbors_keep_outgoing_order_and_multiplicity() {
    use graph_core::AsyncOutNeighbors;

    let mut graph = SparseGraph::new();
    let root = graph.insert_node(()).unwrap();
    let child = graph.insert_node(()).unwrap();
    let stale = graph.insert_node(()).unwrap();
    graph.remove_node(stale).unwrap();
    graph.insert_edge(root, child, ()).unwrap();
    graph.insert_edge(root, root, ()).unwrap();
    graph.insert_edge(root, child, ()).unwrap();
    graph.insert_edge(child, root, ()).unwrap();
    let view = SparseAsyncRead::new(&graph);
    let mut neighbors = ready(view.out_neighbors(root)).unwrap();
    drop(neighbors.next());
    let mut reverse = ready(view.out_neighbors(child)).unwrap();
    assert_eq!(ready(reverse.next()).unwrap(), Some(root));
    assert_eq!(ready(reverse.next()).unwrap(), None);
    for expected in [Some(child), Some(root), Some(child), None, None] {
        assert_eq!(ready(neighbors.next()).unwrap(), expected);
    }
    let mut empty = ready(view.out_neighbors(stale)).unwrap();
    assert_eq!(ready(empty.next()).unwrap(), None);
}

#[test]
fn sparse_async_walk_roots_keep_bfs_and_dfs_order_and_allow_navigation() {
    use graph_query::{
        async_walk, AsyncBfs, AsyncDfs, AsyncTraversalExt, AsyncWalker, TraversalView,
    };

    let mut graph = SparseGraph::new();
    let root = graph.insert_node(()).unwrap();
    let left = graph.insert_node(()).unwrap();
    let right = graph.insert_node(()).unwrap();
    let leaf = graph.insert_node(()).unwrap();
    let external = graph.insert_node(()).unwrap();
    graph.insert_edge(root, left, ()).unwrap();
    graph.insert_edge(root, left, ()).unwrap();
    graph.insert_edge(root, right, ()).unwrap();
    graph.insert_edge(root, root, ()).unwrap();
    graph.insert_edge(left, leaf, ()).unwrap();
    graph.insert_edge(leaf, root, ()).unwrap();
    graph.insert_edge(external, root, ()).unwrap();
    // ANCHOR: algo_async
    let view = SparseAsyncRead::new(&graph);

    let bfs = async_walk(AsyncBfs::new(&view, root));
    let dfs = async_walk(AsyncDfs::new(&view, root));
    assert!(std::ptr::eq(bfs.view(), &view));
    assert!(std::ptr::eq(dfs.view(), &view));
    let bfs_ids: Vec<_> = ready(
        bfs.async_values(|item| item.position.id)
            .collect_into_async(),
    )
    .unwrap();
    let dfs_ids: Vec<_> = ready(
        dfs.async_values(|item| item.position.id)
            .collect_into_async(),
    )
    .unwrap();
    assert_eq!(bfs_ids, [root, left, right, leaf]);
    assert_eq!(dfs_ids, [root, left, leaf, right]);

    // ANCHOR_END: algo_async
    let mut bfs = AsyncBfs::new(&view, root);
    assert_eq!(ready(bfs.next()).unwrap(), Some(root));
    let targets: Vec<_> = ready(
        async_walk(bfs)
            .async_out_edges()
            .async_target()
            .async_values(|item| item.position.id)
            .collect_into_async(),
    )
    .unwrap();
    assert_eq!(targets, [leaf, root]);

    let sources: Vec<_> = ready(
        async_walk(AsyncDfs::new(&view, root))
            .async_in_edges()
            .async_source()
            .async_values(|item| item.position.id)
            .collect_into_async(),
    )
    .unwrap();
    assert_eq!(sources, [root, leaf, external, root, root, left, root]);
}
