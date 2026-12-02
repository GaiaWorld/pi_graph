use graph_adaptor::{GraphAdaptExt, IdMapping};
use graph_core::{EdgeEndpoints, GraphInsert, OutEdges};
use graph_query::{async_seed, seed, AsyncTraversalExt, QueryExt, TraversalExt};
use graph_storage::{SparseAsyncRead, SparseGraph};
use std::future::Future;
use std::task::{Context, Poll, Waker};

fn ready<F: Future>(future: F) -> F::Output {
    match std::pin::pin!(future).poll(&mut Context::from_waker(Waker::noop())) {
        Poll::Ready(output) => output,
        Poll::Pending => panic!("本地 Sparse 示例应立即就绪"),
    }
}

// ANCHOR: view_id
struct Public;
impl<I: Copy + Eq + std::hash::Hash> IdMapping<I> for Public {
    type External = (I, bool);

    fn to_external(&self, id: I) -> Option<Self::External> {
        Some((id, true))
    }

    fn to_internal(&self, (id, tagged): Self::External) -> Option<I> {
        tagged.then_some(id)
    }
}
// ANCHOR_END: view_id

#[test]
fn guide_composed_views_preserve_identity_direction_and_visibility() {
    // ANCHOR: view_sync
    let mut graph = SparseGraph::new();
    let library = graph.insert_node("库").unwrap();
    let app = graph.insert_node("应用").unwrap();
    let hidden = graph.insert_node("内部测试").unwrap();
    let dependency = graph.insert_edge(library, app, ()).unwrap();
    graph.insert_edge(hidden, app, ()).unwrap();

    let view = (&graph)
        .filter_nodes(|id| id != hidden)
        .reversed()
        .map_ids(Public, Public);
    assert_eq!(
        view.out_edges((app, true)).collect::<Vec<_>>(),
        [(dependency, true)]
    );
    assert_eq!(
        view.endpoints((dependency, true)),
        Some(((app, true), (library, true)))
    );
    // ANCHOR_END: view_sync

    ready(async {
        // ANCHOR: view_async
        let view = SparseAsyncRead::new(&graph)
            .filter_nodes(|id| id != hidden)
            .reversed()
            .map_ids(Public, Public);
        let roots = view.query().async_nodes_by_id([(app, true)]);
        let edges = graph_query::async_out_edges_with_error(roots, |error| match error {
            graph_adaptor::SubgraphReadError::Candidate(never)
            | graph_adaptor::SubgraphReadError::Endpoints(never) => match never {},
        });
        let libraries: Vec<_> = edges
            .async_target()
            .async_values(|item| item.position.id)
            .collect_into_async()
            .await
            .unwrap();
        assert_eq!(libraries, [(library, true)]);
        // ANCHOR_END: view_async
    });
}

#[test]
fn guide_branch_choice_changes_the_output_position_and_multiplicity() {
    // ANCHOR: branch_fixture
    let mut graph = SparseGraph::new();
    let follower = graph.insert_node("关注者").unwrap();
    let author = graph.insert_node("作者").unwrap();
    let project = graph.insert_node("项目").unwrap();
    graph.insert_edge(follower, author, ()).unwrap();
    graph.insert_edge(author, project, ()).unwrap();
    graph.insert_edge(author, project, ()).unwrap();
    // ANCHOR_END: branch_fixture

    // ANCHOR: branch_sync
    use graph_query::{dedup_by, flat_map, where_exists};
    let roots = || graph.query().nodes_by_id([follower]);
    let parents = where_exists(roots(), |view, parent| {
        view.query()
            .nodes_by_id([parent.position.id])
            .out_edges()
            .target()
            .out_edges()
            .target()
    })
    .collect()
    .unwrap();
    assert_eq!(parents[0].position.id, follower);
    assert_eq!(parents.len(), 1);

    let children = flat_map(roots(), |view, parent| {
        seed(view, parent).out_edges().target().out_edges().target()
    });
    let unique = dedup_by(children, |position, _| position.id)
        .collect()
        .unwrap();
    assert_eq!(unique[0].position.id, project);
    assert_eq!(unique.len(), 1);
    // ANCHOR_END: branch_sync

    // ANCHOR: branch_expand
    let descendants = graph_query::expand(
        roots(),
        2,
        |view, item| seed(view, item).out_edges().target(),
        |_, _, depth| graph_query::ExpandControl::Continue {
            emit: depth != 0,
            descend: true,
        },
    );
    let path_items = descendants
        .values(|item| item.position.id)
        .collect::<Result<Vec<_>, _>>()
        .unwrap();
    assert_eq!(path_items, [author, project, project]);
    // ANCHOR_END: branch_expand

    ready(async {
        // ANCHOR: branch_async
        use graph_query::{async_dedup_by, async_flat_map};
        let view = SparseAsyncRead::new(&graph);
        let roots = view.query().async_nodes_by_id([follower]);
        let children = async_flat_map(roots, |view, parent| {
            async_seed(view, parent)
                .async_out_edges()
                .async_target()
                .async_out_edges()
                .async_target()
        });
        let unique = async_dedup_by(children, |position, _| position.id)
            .collect_async()
            .await
            .unwrap();
        assert_eq!(unique[0].position.id, project);
        assert_eq!(unique.len(), 1);
        // ANCHOR_END: branch_async
    });
}
