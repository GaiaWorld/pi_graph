#![allow(unused_imports, unused_variables, unused_mut)]
// ANCHOR: imports
use futures_core::Stream;
use graph_core::{AsyncNodeAccess, EdgeRef, GraphInsert, GraphRemove, NodeRef};
use graph_query::{
    async_seed, async_write_batch, seed, select_and_write, AsyncTraversalExt,
    EdgeDirection::Outgoing, QueryExt, ResultControl, TraversalExt,
};
use graph_storage::{SparseAsyncRead, SparseEdgeId, SparseGraph, SparseNodeId};
use std::{
    collections::VecDeque,
    convert::Infallible,
    future::Future,
    pin::Pin,
    task::{Context, Poll, Waker},
};

// ANCHOR_END: imports
// ANCHOR: fixture
fn fixture() -> (
    SparseGraph<&'static str, &'static str>,
    SparseNodeId,
    SparseNodeId,
    SparseEdgeId,
) {
    let mut g = SparseGraph::new();
    let a = g.insert_node("甲").unwrap();
    let b = g.insert_node("乙").unwrap();
    let project = g.insert_node("项目").unwrap();
    let ab = g.insert_edge(a, b, "认识").unwrap();
    g.insert_edge(b, project, "创建").unwrap();
    (g, a, b, ab)
}
// ANCHOR_END: fixture
fn no_error(e: Infallible) -> Infallible {
    match e {}
}

#[test]
fn advanced_walker_examples() {
    use graph_query::EdgeDirection::Incoming;

    let (g, a, b, _) = fixture();
    // ANCHOR: edges_incoming
    let knows = |label: &&str| *label == "认识";
    let sources = g
        .query()
        .nodes_by_id([b])
        .edges(Incoming, &knows)
        .source()
        .values(|row| row.position.id)
        .collect::<Result<Vec<_>, _>>()
        .unwrap();
    assert_eq!(sources, [a]);
    // ANCHOR_END: edges_incoming

    let v = SparseAsyncRead::new(&g);
    ready(async {
        // ANCHOR: detour_nested
        let knows = |label: &&str| *label == "认识";
        let created = |label: &&str| *label == "创建";
        let rows = v
            .query()
            .async_nodes_by_id([a])
            .async_detour(|view, parent| {
                async_seed(view, parent)
                    .async_edges(Outgoing, &knows)
                    .async_target()
                    .async_detour(|view, author| {
                        let author_id = author.position.id;
                        async_seed(view, author)
                            .async_edges(Outgoing, &created)
                            .async_target()
                            .async_read_node_context(
                                move |project, ()| {
                                    Ok(Some((author_id, project.weight().to_string())))
                                },
                                no_error,
                            )
                    })
            })
            .collect_async()
            .await
            .unwrap();
        assert_eq!(rows[0].position.id, a);
        assert_eq!(rows[0].context, (b, "项目".to_owned()));
        // ANCHOR_END: detour_nested
    });
}
fn ready<F: Future>(f: F) -> F::Output {
    match std::pin::pin!(f).poll(&mut Context::from_waker(Waker::noop())) {
        Poll::Ready(value) => value,
        Poll::Pending => panic!("该内存示例应立即就绪"),
    }
}

#[test]
fn vertices() {
    let (mut g, a, b, ab) = fixture();
    // ANCHOR: vertices_sync
    let pred = |name: &&str| *name != "乙";
    assert_eq!(g.query().nodes_by_query(&pred).count().unwrap(), 2);
    assert_eq!(g.query().all_nodes().count().unwrap(), 3);
    // ANCHOR_END: vertices_sync
    let (g, a, b, ab) = fixture();
    let v = SparseAsyncRead::new(&g);
    ready(async {
        // ANCHOR: vertices_async
        let pred = |name: &&str| *name != "乙";
        assert_eq!(
            v.query()
                .async_nodes_by_query(&pred)
                .count_async()
                .await
                .unwrap(),
            2
        );
        assert_eq!(v.query().async_all_nodes().count_async().await.unwrap(), 3);
        // ANCHOR_END: vertices_async
    });
}

#[test]
fn vertices_by_id() {
    let (mut g, a, b, ab) = fixture();
    // ANCHOR: vertices_by_id_sync
    assert_eq!(g.query().nodes_by_id([a, a]).count().unwrap(), 2);
    assert_eq!(
        g.query()
            .edges_by_id([ab])
            .target()
            .first()
            .unwrap()
            .unwrap()
            .position
            .id,
        b
    );
    // ANCHOR_END: vertices_by_id_sync
    let (g, a, b, ab) = fixture();
    let v = SparseAsyncRead::new(&g);
    ready(async {
        // ANCHOR: vertices_by_id_async
        assert_eq!(
            v.query()
                .async_nodes_by_id([a, a])
                .count_async()
                .await
                .unwrap(),
            2
        );
        assert_eq!(
            v.query()
                .async_edges_by_id([ab])
                .async_target()
                .first_async()
                .await
                .unwrap()
                .unwrap()
                .position
                .id,
            b
        );
        // ANCHOR_END: vertices_by_id_async
    });
}

#[test]
fn edges() {
    let (mut g, a, b, ab) = fixture();
    // ANCHOR: edges_sync
    let pred = |label: &&str| *label == "认识";
    assert_eq!(
        g.query()
            .nodes_by_id([a])
            .edges(Outgoing, &pred)
            .limit_per_anchor(1)
            .first()
            .unwrap()
            .unwrap()
            .position
            .id,
        ab
    );
    // ANCHOR_END: edges_sync
    let (g, a, b, ab) = fixture();
    let v = SparseAsyncRead::new(&g);
    ready(async {
        // ANCHOR: edges_async
        let pred = |label: &&str| *label == "认识";
        assert_eq!(
            v.query()
                .async_nodes_by_id([a])
                .async_edges(Outgoing, &pred)
                .limit_per_anchor(1)
                .first_async()
                .await
                .unwrap()
                .unwrap()
                .position
                .id,
            ab
        );
        // ANCHOR_END: edges_async
    });
}

#[test]
fn head() {
    let (mut g, a, b, ab) = fixture();
    // ANCHOR: head_sync
    assert_eq!(
        g.query()
            .edges_by_id([ab])
            .target()
            .first()
            .unwrap()
            .unwrap()
            .position
            .id,
        b
    );
    // ANCHOR_END: head_sync
    let (g, a, b, ab) = fixture();
    let v = SparseAsyncRead::new(&g);
    ready(async {
        // ANCHOR: head_async
        assert_eq!(
            v.query()
                .async_edges_by_id([ab])
                .async_target()
                .first_async()
                .await
                .unwrap()
                .unwrap()
                .position
                .id,
            b
        );
        // ANCHOR_END: head_async
    });
}

#[test]
fn tail() {
    let (mut g, a, b, ab) = fixture();
    // ANCHOR: tail_sync
    assert_eq!(
        g.query()
            .edges_by_id([ab])
            .source()
            .first()
            .unwrap()
            .unwrap()
            .position
            .id,
        a
    );
    // ANCHOR_END: tail_sync
    let (g, a, b, ab) = fixture();
    let v = SparseAsyncRead::new(&g);
    ready(async {
        // ANCHOR: tail_async
        assert_eq!(
            v.query()
                .async_edges_by_id([ab])
                .async_source()
                .first_async()
                .await
                .unwrap()
                .unwrap()
                .position
                .id,
            a
        );
        // ANCHOR_END: tail_async
    });
}

#[test]
fn filter() {
    let (mut g, a, b, ab) = fixture();
    // ANCHOR: filter_sync
    let ids = g
        .query()
        .all_nodes()
        .filter_node(|n, _| Ok(*n.weight() == "乙"))
        .collect()
        .unwrap();
    assert_eq!(ids[0].position.id, b);
    // ANCHOR_END: filter_sync
    let (g, a, b, ab) = fixture();
    let v = SparseAsyncRead::new(&g);
    ready(async {
        // ANCHOR: filter_async
        let ids = v
            .query()
            .async_all_nodes()
            .async_filter_node(|n, _| Ok(*n.weight() == "乙"), no_error)
            .collect_async()
            .await
            .unwrap();
        assert_eq!(ids[0].position.id, b);
        // ANCHOR_END: filter_async
    });
}

#[test]
fn control_flow() {
    let (mut g, a, b, ab) = fixture();
    // ANCHOR: control_flow_sync
    let q = g
        .query()
        .all_nodes()
        .control_results(|_, _| ResultControl::KeepAndStop);
    assert_eq!(q.count().unwrap(), 1);
    // ANCHOR_END: control_flow_sync
    let (g, a, b, ab) = fixture();
    let v = SparseAsyncRead::new(&g);
    ready(async {
        // ANCHOR: control_flow_async
        let q = v
            .query()
            .async_all_nodes()
            .await_control_results(
                |_, _, ctx| async move { Ok((ResultControl::KeepAndStop, ctx)) },
            );
        assert_eq!(q.count_async().await.unwrap(), 1);
        // ANCHOR_END: control_flow_async
    });
}

#[test]
fn map() {
    let (mut g, a, b, ab) = fixture();
    // ANCHOR: map_sync
    let names = g
        .query()
        .nodes_by_id([a])
        .map_node(|n, ()| Ok(n.weight().to_string()))
        .collect::<Result<Vec<_>, _>>()
        .unwrap();
    assert_eq!(names, ["甲"]);
    // ANCHOR_END: map_sync
    let (g, a, b, ab) = fixture();
    let v = SparseAsyncRead::new(&g);
    ready(async {
        // ANCHOR: map_async
        let names: Vec<_> = v
            .query()
            .async_nodes_by_id([a])
            .async_map_node(|n, ()| Ok(n.weight().to_string()), no_error)
            .collect_into_async()
            .await
            .unwrap();
        assert_eq!(names, ["甲"]);
        // ANCHOR_END: map_async
    });
}

#[test]
fn fold() {
    let (mut g, a, b, ab) = fixture();
    // ANCHOR: fold_sync
    assert_eq!(
        g.query().nodes_by_id([a, b]).fold(0, |n, _| n + 1).unwrap(),
        2
    );
    // ANCHOR_END: fold_sync
    let (g, a, b, ab) = fixture();
    let v = SparseAsyncRead::new(&g);
    ready(async {
        // ANCHOR: fold_async
        assert_eq!(
            v.query()
                .async_nodes_by_id([a, b])
                .fold_async(0, |n, _| n + 1)
                .await
                .unwrap(),
            2
        );
        // ANCHOR_END: fold_async
    });
}

#[test]
fn reduce() {
    let (mut g, a, b, ab) = fixture();
    // ANCHOR: reduce_sync
    let selected = g
        .query()
        .nodes_by_id([a])
        .select_by(|_, _| std::cmp::Ordering::Equal);
    assert_eq!(
        selected
            .out_edges()
            .target()
            .first()
            .unwrap()
            .unwrap()
            .position
            .id,
        b
    );
    assert!(g
        .query()
        .nodes_by_id([a])
        .reduce(|left, _| left)
        .unwrap()
        .is_some());
    // ANCHOR_END: reduce_sync
    let (g, a, b, ab) = fixture();
    let v = SparseAsyncRead::new(&g);
    ready(async {
        // ANCHOR: reduce_async
        let selected = v
            .query()
            .async_nodes_by_id([a])
            .async_select_by(|_, _| std::cmp::Ordering::Equal);
        assert_eq!(
            selected
                .async_out_edges()
                .async_target()
                .first_async()
                .await
                .unwrap()
                .unwrap()
                .position
                .id,
            b
        );
        assert!(v
            .query()
            .async_nodes_by_id([a])
            .reduce_async(|left, _| left)
            .await
            .unwrap()
            .is_some());
        // ANCHOR_END: reduce_async
    });
}

#[test]
fn take() {
    let (mut g, a, b, ab) = fixture();
    // ANCHOR: take_sync
    assert_eq!(g.query().all_nodes().take(2).count().unwrap(), 2);
    // ANCHOR_END: take_sync
    let (g, a, b, ab) = fixture();
    let v = SparseAsyncRead::new(&g);
    ready(async {
        // ANCHOR: take_async
        assert_eq!(
            v.query()
                .async_all_nodes()
                .async_take(2)
                .count_async()
                .await
                .unwrap(),
            2
        );
        // ANCHOR_END: take_async
    });
}

#[test]
fn first() {
    let (mut g, a, b, ab) = fixture();
    // ANCHOR: first_sync
    let first = g.query().nodes_by_id([b, a]).first().unwrap().unwrap();
    assert_eq!(first.position.id, b);
    // ANCHOR_END: first_sync
    let (g, a, b, ab) = fixture();
    let v = SparseAsyncRead::new(&g);
    ready(async {
        // ANCHOR: first_async
        let first = v
            .query()
            .async_nodes_by_id([b, a])
            .first_async()
            .await
            .unwrap()
            .unwrap();
        assert_eq!(first.position.id, b);
        // ANCHOR_END: first_async
    });
}

#[test]
fn push_context() {
    let (mut g, a, b, ab) = fixture();
    // ANCHOR: push_context_sync
    let item = g
        .query()
        .nodes_by_id([a])
        .push_node_context(|n, &()| Ok(n.weight().to_string()))
        .first()
        .unwrap()
        .unwrap();
    assert_eq!(item.context, ((), "甲".to_owned()));
    // ANCHOR_END: push_context_sync
    let (g, a, b, ab) = fixture();
    let v = SparseAsyncRead::new(&g);
    ready(async {
        // ANCHOR: push_context_async
        let item = v
            .query()
            .async_nodes_by_id([a])
            .async_push_node_context(|n, &()| Ok(n.weight().to_string()), no_error)
            .first_async()
            .await
            .unwrap()
            .unwrap();
        assert_eq!(item.context, ((), "甲".to_owned()));
        // ANCHOR_END: push_context_async
    });
}

#[test]
fn default_context() {
    let (mut g, a, b, ab) = fixture();
    // ANCHOR: default_context_sync
    let item = g
        .query()
        .nodes_by_id([a])
        .map_context(|_, ()| Vec::<String>::default())
        .first()
        .unwrap()
        .unwrap();
    assert!(item.context.is_empty());
    // ANCHOR_END: default_context_sync
    let (g, a, b, ab) = fixture();
    let v = SparseAsyncRead::new(&g);
    ready(async {
        // ANCHOR: default_context_async
        let item = v
            .query()
            .async_nodes_by_id([a])
            .async_map_context(|_, ()| Vec::<String>::default())
            .first_async()
            .await
            .unwrap()
            .unwrap();
        assert!(item.context.is_empty());
        // ANCHOR_END: default_context_async
    });
}

#[test]
fn mutate_context() {
    let (mut g, a, b, ab) = fixture();
    // ANCHOR: mutate_context_sync
    let item = g
        .query()
        .nodes_by_id([a])
        .map_context(|_, ()| String::new())
        .mutate_node_context(|n, text| {
            text.push_str(n.weight());
            Ok(())
        })
        .first()
        .unwrap()
        .unwrap();
    assert_eq!(item.context, "甲");
    // ANCHOR_END: mutate_context_sync
    let (g, a, b, ab) = fixture();
    let v = SparseAsyncRead::new(&g);
    ready(async {
        // ANCHOR: mutate_context_async
        let item = v
            .query()
            .async_nodes_by_id([a])
            .async_map_context(|_, ()| String::new())
            .async_mutate_node_context(
                |n, text| {
                    text.push_str(n.weight());
                    Ok(())
                },
                no_error,
            )
            .first_async()
            .await
            .unwrap()
            .unwrap();
        assert_eq!(item.context, "甲");
        // ANCHOR_END: mutate_context_async
    });
}

#[test]
fn detour() {
    let (mut g, a, b, ab) = fixture();
    // ANCHOR: detour_sync
    let item = g
        .query()
        .nodes_by_id([a])
        .detour(|view, parent| {
            seed(view, parent)
                .out_edges()
                .target()
                .map_context(|p, ()| p.id)
        })
        .first()
        .unwrap()
        .unwrap();
    assert_eq!((item.position.id, item.context), (a, b));
    // ANCHOR_END: detour_sync
    let (g, a, b, ab) = fixture();
    let v = SparseAsyncRead::new(&g);
    ready(async {
        // ANCHOR: detour_async
        let item = v
            .query()
            .async_nodes_by_id([a])
            .async_detour(|view, parent| {
                async_seed(view, parent)
                    .async_out_edges()
                    .async_target()
                    .async_map_context(|p, ()| p.id)
            })
            .first_async()
            .await
            .unwrap()
            .unwrap();
        assert_eq!((item.position.id, item.context), (a, b));
        // ANCHOR_END: detour_async
    });
}

#[test]
fn collect() {
    let (mut g, a, b, ab) = fixture();
    // ANCHOR: collect_sync
    let items: VecDeque<_> = g.query().nodes_by_id([a, a]).collect_into().unwrap();
    assert_eq!(items.len(), 2);
    // ANCHOR_END: collect_sync
    let (g, a, b, ab) = fixture();
    let v = SparseAsyncRead::new(&g);
    ready(async {
        // ANCHOR: collect_async
        let items: VecDeque<_> = v
            .query()
            .async_nodes_by_id([a, a])
            .collect_into_async()
            .await
            .unwrap();
        assert_eq!(items.len(), 2);
        // ANCHOR_END: collect_async
    });
}

#[test]
fn count() {
    let (mut g, a, b, ab) = fixture();
    // ANCHOR: count_sync
    assert_eq!(g.query().nodes_by_id([a, a]).count().unwrap(), 2);
    // ANCHOR_END: count_sync
    let (g, a, b, ab) = fixture();
    let v = SparseAsyncRead::new(&g);
    ready(async {
        // ANCHOR: count_async
        assert_eq!(
            v.query()
                .async_nodes_by_id([a, a])
                .count_async()
                .await
                .unwrap(),
            2
        );
        // ANCHOR_END: count_async
    });
}

#[test]
fn into_iter() {
    let (mut g, a, b, ab) = fixture();
    // ANCHOR: into_iter_sync
    let items = g
        .query()
        .nodes_by_id([a, b])
        .into_iter()
        .collect::<Result<Vec<_>, _>>()
        .unwrap();
    assert_eq!(items.len(), 2);
    // ANCHOR_END: into_iter_sync
    let (g, a, b, ab) = fixture();
    let v = SparseAsyncRead::new(&g);
    ready(async {
        // ANCHOR: into_iter_async
        let mut stream = v.query().async_nodes_by_id([a]).into_stream();
        let first = std::future::poll_fn(|cx| Pin::new(&mut stream).poll_next(cx)).await;
        assert_eq!(first.unwrap().unwrap().position.id, a);
        // ANCHOR_END: into_iter_async
    });
}

#[test]
fn probe() {
    let (mut g, a, b, ab) = fixture();
    // ANCHOR: probe_sync
    let mut seen = Vec::new();
    g.query()
        .nodes_by_id([a, b])
        .probe(|pos, _| seen.push(pos.id))
        .take(1)
        .collect()
        .unwrap();
    assert_eq!(seen, [a]);
    // ANCHOR_END: probe_sync
    let (g, a, b, ab) = fixture();
    let v = SparseAsyncRead::new(&g);
    ready(async {
        // ANCHOR: probe_async
        let q = v
            .query()
            .async_nodes_by_id([a])
            .await_probe(|view, pos, _| {
                let id = pos.id;
                async move {
                    assert!(view.node(id).await.unwrap().is_some());
                    Ok(())
                }
            });
        assert_eq!(q.count_async().await.unwrap(), 1);
        // ANCHOR_END: probe_async
    });
}

#[test]
fn mutate() {
    let (mut g, a, b, ab) = fixture();
    // ANCHOR: mutate_sync
    let report = select_and_write(
        &mut g,
        |g| {
            g.query()
                .nodes_by_id([a])
                .values(|x| x.position.id)
                .collect::<Result<Vec<_>, _>>()
        },
        |g, &id| g.remove_node(id).map(|_| ()),
    )
    .unwrap();
    assert_eq!(report.completed, 1);
    // ANCHOR_END: mutate_sync
    let (g, a, b, ab) = fixture();
    let v = SparseAsyncRead::new(&g);
    ready(async {
        // ANCHOR: mutate_async
        let ids: Vec<_> = v
            .query()
            .async_nodes_by_id([a])
            .async_values(|x| x.position.id)
            .collect_into_async()
            .await
            .unwrap();
        // 用共享内存写入句柄演示批次；实际应用可换成异步后端会话。
        let log = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
        let writer = log.clone();
        let mut batch = async_write_batch(ids, move |id| {
            let writer = writer.clone();
            async move {
                writer
                    .lock()
                    .map_err(|_| graph_query::WriteFailure {
                        target: id,
                        error: "写入句柄不可用",
                    })?
                    .push(id);
                Ok(())
            }
        });
        assert_eq!(batch.run().await.unwrap().completed, 1);
        assert_eq!(*log.lock().unwrap(), [a]);
        // ANCHOR_END: mutate_async
    });
}

#[test]
fn boxed() {
    let (mut g, a, b, ab) = fixture();
    // ANCHOR: boxed_sync
    let q = g.query().nodes_by_id([a]).boxed();
    assert_eq!(
        q.out_edges().target().first().unwrap().unwrap().position.id,
        b
    );
    // ANCHOR_END: boxed_sync
    let (g, a, b, ab) = fixture();
    let v = SparseAsyncRead::new(&g);
    ready(async {
        // ANCHOR: boxed_async
        let q = v.query().async_nodes_by_id([a]).boxed_async();
        assert_eq!(
            q.async_out_edges()
                .async_target()
                .first_async()
                .await
                .unwrap()
                .unwrap()
                .position
                .id,
            b
        );
        // ANCHOR_END: boxed_async
    });
}

#[test]
fn dbg() {
    let (mut g, a, b, ab) = fixture();
    // ANCHOR: dbg_sync
    assert_eq!(
        g.query().nodes_by_id([a]).debug_results().count().unwrap(),
        1
    );
    // ANCHOR_END: dbg_sync
    let (g, a, b, ab) = fixture();
    let v = SparseAsyncRead::new(&g);
    ready(async {
        // ANCHOR: dbg_async
        assert_eq!(
            v.query()
                .async_nodes_by_id([a])
                .async_debug_results()
                .count_async()
                .await
                .unwrap(),
            1
        );
        // ANCHOR_END: dbg_async
    });
}
