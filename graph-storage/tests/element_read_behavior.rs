//! X3 public traversal seams, with explicit upstream positions and observable access lifetimes.
use graph_core::{
    AsyncEdgeAccess, AsyncNodeAccess, EdgeAccess, EdgeRef, GraphBase, GraphInsert, GraphRemove,
    NodeRef, Project,
};
use graph_query::*;
use std::{
    convert::Infallible,
    future::{poll_fn, Future},
    sync::atomic::{AtomicUsize, Ordering::Relaxed},
    task::{Context, Poll, Waker},
};

struct Source<'g, G, P, C> {
    view: &'g G,
    items: std::vec::IntoIter<Traverser<P, C>>,
    pulls: &'g AtomicUsize,
}

impl<'g, G: GraphBase, P, C> TraversalView<'g> for Source<'g, G, P, C> {
    type Graph = G;
    fn view(&self) -> &'g G {
        self.view
    }
}

impl<G, P, C> Traversal for Source<'_, G, P, C> {
    type Position = P;
    type Context = C;
    type Error = TraversalError<&'static str>;
    fn next(&mut self) -> Result<Option<Traverser<P, C>>, Self::Error> {
        self.pulls.fetch_add(1, Relaxed);
        Ok(self.items.next())
    }
}

impl<G: Sync, P: Send, C: Send> AsyncTraversal for Source<'_, G, P, C> {
    type Position = P;
    type Context = C;
    type Error = TraversalError<&'static str>;
    async fn next(&mut self) -> Result<Option<Traverser<P, C>>, Self::Error> {
        Traversal::next(self)
    }
}

struct Payload<'a>(&'a str);

struct Label;
struct Model<'a>(Option<&'a str>);
impl Project<Label> for Model<'_> {
    type Output<'a>
        = &'a str
    where
        Self: 'a;
    fn project(&self) -> Option<&str> {
        self.0
    }
}

impl Project<Label> for Guard<'_> {
    type Output<'a>
        = &'a u8
    where
        Self: 'a;
    fn project(&self) -> Option<&u8> {
        self.view.probes.fetch_add(1, Relaxed);
        (self.id != 0).then_some(&self.id)
    }
}

#[test]
fn async_node_projection_resumes_read_and_releases_guard_before_delivery() {
    let view = Controlled::default();
    let pulls = AtomicUsize::new(0);
    let calls = AtomicUsize::new(0);
    let mut query = async_project_node_context::<_, _, Label, _, _, _, _>(
        source(
            &view,
            [0, 2, 2, 8, 3].map(|id| NodePosition { id }),
            "node",
            &pulls,
        ),
        |projection, context| {
            calls.fetch_add(1, Relaxed);
            assert_eq!(view.guards.load(Relaxed), 1);
            Ok(Some((*projection.get().unwrap(), context.0)))
        },
        |e| e,
    );
    assert!(std::ptr::eq(query.view(), &view));
    assert_eq!(view.reads.load(Relaxed), 0);
    assert!(poll_once(query.next()).is_pending()); // read the mismatch
    assert!(poll_once(query.next()).is_pending()); // skip it and start the matching read
    assert_eq!(calls.load(Relaxed), 0);
    assert_eq!(view.probes.load(Relaxed), 1);
    let item = ready(query.next()).unwrap().unwrap();
    assert_eq!((item.position.id, item.context), (2, (2, "node")));
    assert_eq!(view.guards.load(Relaxed), 0);
    assert_eq!(view.reads.load(Relaxed), 2);
    assert_eq!(view.probes.load(Relaxed), 3);
    assert!(poll_once(query.next()).is_pending());
    assert_eq!(ready(query.next()).unwrap().unwrap(), item);
    assert!(poll_once(query.next()).is_pending());
    assert_eq!(ready(query.next()), Err(TraversalError::MissingNode));
    assert!(ready(query.next()).unwrap().is_none());
    assert_eq!(pulls.load(Relaxed), 4);
    assert_eq!(calls.load(Relaxed), 2);
}

#[test]
fn sparse_edge_projection_skips_mismatch_then_stops_on_business_error() {
    use graph_storage::SparseGraph;
    let label = String::from("edge");
    let mut graph = SparseGraph::<(), _>::new();
    let from = graph.insert_node(()).unwrap();
    let to = graph.insert_node(()).unwrap();
    let matched = graph.insert_edge(from, to, Model(Some(&label))).unwrap();
    let skipped = graph.insert_edge(from, to, Model(None)).unwrap();
    let pulls = AtomicUsize::new(0);
    let mut calls = 0;
    let mut query = project_edge_context::<_, _, Label, _, _, _>(
        source(
            &graph,
            [skipped, matched, matched, matched].map(|id| EdgePosition { id }),
            &label,
            &pulls,
        ),
        |projection, context| {
            calls += 1;
            if calls == 2 {
                return Err("callback");
            }
            assert_eq!(projection.get(), Some("edge"));
            Ok(Some(context.0))
        },
    );
    assert!(std::ptr::eq(query.view(), &graph));
    let item = query.next().unwrap().unwrap();
    assert_eq!((item.position.id, item.context), (matched, "edge"));
    assert_eq!(query.next(), Err(TraversalError::Execution("callback")));
    assert!(query.next().unwrap().is_none());
    assert_eq!(pulls.load(Relaxed), 3);
}

#[test]
fn async_edge_projection_maps_read_error_without_invoking_callback() {
    let view = Controlled::default();
    let pulls = AtomicUsize::new(0);
    let mut query = async_project_edge_context::<_, _, Label, _, _, _, _>(
        source(
            &view,
            [0, 2, 9, 3].map(|id| EdgePosition { id }),
            "edge",
            &pulls,
        ),
        |projection, context| Ok(Some((*projection.get().unwrap(), context.0))),
        |error| {
            assert_eq!(error, "backend");
            "mapped"
        },
    );
    assert!(std::ptr::eq(query.view(), &view));
    assert!(poll_once(query.next()).is_pending());
    assert!(poll_once(query.next()).is_pending());
    let item = ready(query.next()).unwrap().unwrap();
    assert_eq!((item.position.id, item.context), (2, (2, "edge")));
    assert_eq!(view.guards.load(Relaxed), 0);
    assert_eq!(view.probes.load(Relaxed), 3);
    assert!(poll_once(query.next()).is_pending());
    assert_eq!(
        ready(query.next()),
        Err(TraversalError::Execution("mapped"))
    );
    assert!(ready(query.next()).unwrap().is_none());
    assert_eq!(view.reads.load(Relaxed), 3);
}

#[test]
fn sparse_node_filter_preserves_payload_and_reports_missing_id() {
    use graph_storage::SparseGraph;
    let mut graph = SparseGraph::<_, ()>::new();
    let kept = graph.insert_node(Model(None)).unwrap();
    let missing = graph.insert_node(Model(None)).unwrap();
    assert!(graph.remove_node(missing).unwrap());
    let text = String::from("keep");
    let pulls = AtomicUsize::new(0);
    let mut query = filter_node(
        source(
            &graph,
            [kept, missing, kept].map(|id| NodePosition { id }),
            &text,
            &pulls,
        ),
        |node, old| Ok(node.weight().0.is_none() && old.0 == "keep"),
    );
    assert!(std::ptr::eq(query.view(), &graph));
    assert_eq!(pulls.load(Relaxed), 0);
    let item = query.next().unwrap().unwrap();
    assert_eq!((item.position.id, item.context.0), (kept, "keep"));
    assert!(matches!(query.next(), Err(TraversalError::MissingNode)));
    assert!(query.next().unwrap().is_none());
    assert_eq!(pulls.load(Relaxed), 2);
}

#[test]
fn async_node_filter_releases_guard_and_stops_on_predicate_error() {
    let view = Controlled::default();
    let pulls = AtomicUsize::new(0);
    let mut query = async_filter_node(
        source(
            &view,
            [0, 1, 2, 3].map(|id| NodePosition { id }),
            "node",
            &pulls,
        ),
        |node, old| match *NodeRef::weight(node) {
            2 => Err("predicate"),
            1 => Ok(old.0 == "node"),
            _ => Ok(false),
        },
        |_| panic!("predicate errors must not be mapped"),
    );
    assert!(std::ptr::eq(query.view(), &view));
    assert!(poll_once(query.next()).is_pending());
    assert!(poll_once(query.next()).is_pending());
    let item = ready(query.next()).unwrap().unwrap();
    assert_eq!((item.position.id, item.context.0), (1, "node"));
    assert_eq!(view.guards.load(Relaxed), 0);
    assert!(poll_once(query.next()).is_pending());
    assert!(matches!(
        ready(query.next()),
        Err(TraversalError::Execution("predicate"))
    ));
    assert_eq!(view.guards.load(Relaxed), 0);
    assert!(ready(query.next()).unwrap().is_none());
    assert_eq!(view.reads.load(Relaxed), 3);
}

#[test]
fn sparse_edge_filter_preserves_duplicate_edges_and_owned_payload() {
    use graph_storage::SparseGraph;
    let text = String::from("edge");
    let mut graph = SparseGraph::<(), _>::new();
    let node = graph.insert_node(()).unwrap();
    let kept = graph.insert_edge(node, node, Model(Some(&text))).unwrap();
    let skipped = graph.insert_edge(node, node, Model(None)).unwrap();
    let pulls = AtomicUsize::new(0);
    let mut query = filter_edge(
        source(
            &graph,
            [kept, skipped, kept].map(|id| EdgePosition { id }),
            &text,
            &pulls,
        ),
        |edge, old| Ok(edge.weight().0 == Some(old.0)),
    );
    assert!(std::ptr::eq(query.view(), &graph));
    for _ in 0..2 {
        let item = query.next().unwrap().unwrap();
        assert_eq!((item.position.id, item.context.0), (kept, "edge"));
    }
    assert!(query.next().unwrap().is_none());
    assert_eq!(pulls.load(Relaxed), 4);
}

#[test]
fn async_edge_filter_preserves_payload_and_reports_missing_id() {
    let view = Controlled::default();
    let pulls = AtomicUsize::new(0);
    let mut query = async_filter_edge(
        source(
            &view,
            [1, 8, 2].map(|id| EdgePosition { id }),
            "edge",
            &pulls,
        ),
        |edge, old| Ok(*EdgeRef::weight(edge) == 1 && old.0 == "edge"),
        |_| panic!("missing ID must not be mapped"),
    );
    assert!(std::ptr::eq(query.view(), &view));
    assert_eq!(view.reads.load(Relaxed), 0);
    assert!(poll_once(query.next()).is_pending());
    let item = ready(query.next()).unwrap().unwrap();
    assert_eq!((item.position.id, item.context.0), (1, "edge"));
    assert_eq!(view.guards.load(Relaxed), 0);
    assert!(poll_once(query.next()).is_pending());
    assert!(matches!(
        ready(query.next()),
        Err(TraversalError::MissingEdge)
    ));
    assert!(ready(query.next()).unwrap().is_none());
    assert_eq!(view.reads.load(Relaxed), 2);
}

#[test]
fn sparse_read_context_transforms_nodes_and_edges_with_borrowed_models() {
    use graph_storage::{SparseAsyncRead, SparseGraph};
    let text = String::from("borrowed");
    let mut graph = SparseGraph::<_, _>::new();
    let node = graph.insert_node(Model(Some(&text))).unwrap();
    let edge = graph.insert_edge(node, node, Model(Some(&text))).unwrap();
    let pulls = AtomicUsize::new(0);
    let mut nodes = read_node_context(
        source(&graph, [NodePosition { id: node }], &text, &pulls),
        |node, old| Ok(Some(format!("{}:{}", node.weight().0.unwrap(), old.0))),
    );
    assert_eq!(nodes.next().unwrap().unwrap().context, "borrowed:borrowed");
    let view = SparseAsyncRead::new(&graph);
    let mut async_nodes = async_read_node_context(
        source(&view, [NodePosition { id: node }], &text, &pulls),
        |node, old| Ok(Some(format!("{}:{}", node.weight().0.unwrap(), old.0))),
        |e: Infallible| match e {},
    );
    assert_eq!(
        ready(async_nodes.next()).unwrap().unwrap().context,
        "borrowed:borrowed"
    );
    let mut edges = read_edge_context(
        source(
            &graph,
            [edge, edge, edge].map(|id| EdgePosition { id }),
            &text,
            &pulls,
        ),
        |edge, old| Ok(Some(format!("{}:{}", edge.weight().0.unwrap(), old.0))),
    );
    assert!(std::ptr::eq(edges.view(), &graph));
    let item = edges.next().unwrap().unwrap();
    assert_eq!(
        (item.position.id, item.context.as_str()),
        (edge, "borrowed:borrowed")
    );
    assert_eq!(edges.next().unwrap().unwrap(), item);
    let mapped = source(&graph, [EdgePosition { id: edge }], &text, &pulls)
        .map_edge(|edge, old| Ok(edge.weight().0 == Some(old.0)))
        .collect::<Result<Vec<_>, _>>()
        .unwrap();
    assert_eq!(mapped, [true]);
}

#[test]
fn context_convenience_steps_keep_position_and_move_owned_context() {
    use graph_storage::{SparseAsyncRead, SparseGraph};
    struct Snapshot(String);
    let text = String::from("model");
    let mut graph = SparseGraph::new();
    let node = graph.insert_node(text.as_str()).unwrap();
    let edge = graph.insert_edge(node, node, 7).unwrap();
    let result = query(&graph)
        .nodes_by_id([node])
        .map_context(|_, ()| Snapshot("old".into()))
        .push_node_context(|node, old| Ok(Snapshot(format!("{}:{}", old.0, node.weight()))))
        .mutate_node_context(|_, (old, new)| {
            old.0.push('!');
            new.0.push('?');
            Ok(())
        })
        .first()
        .unwrap()
        .unwrap();
    assert_eq!(
        (
            result.position.id,
            result.context.0 .0.as_str(),
            result.context.1 .0.as_str()
        ),
        (node, "old!", "old:model?")
    );
    let result = query(&graph)
        .edges_by_id([edge])
        .push_edge_context(|edge, &()| Ok(Snapshot(edge.weight().to_string())))
        .mutate_edge_context(|_, (_, owned)| {
            owned.0.push('!');
            Ok(())
        })
        .first()
        .unwrap()
        .unwrap();
    assert_eq!(
        (result.position.id, result.context.1 .0.as_str()),
        (edge, "7!")
    );

    let view = SparseAsyncRead::new(&graph);
    let no_error = |e: Infallible| match e {};
    let result = ready(
        query(&view)
            .async_nodes_by_id([node])
            .async_map_context(|_, ()| Snapshot("old".into()))
            .async_push_node_context(
                |node, old| Ok(Snapshot(format!("{}:{}", old.0, node.weight()))),
                no_error,
            )
            .async_mutate_node_context(
                |_, (old, new)| {
                    old.0.push('!');
                    new.0.push('?');
                    Ok(())
                },
                no_error,
            )
            .first_async(),
    )
    .unwrap()
    .unwrap();
    assert_eq!(
        (
            result.position.id,
            result.context.0 .0.as_str(),
            result.context.1 .0.as_str()
        ),
        (node, "old!", "old:model?")
    );
    let result = ready(
        query(&view)
            .async_edges_by_id([edge])
            .async_push_edge_context(
                |edge, &()| Ok(Snapshot(edge.weight().to_string())),
                no_error,
            )
            .async_mutate_edge_context(
                |_, (_, owned)| {
                    owned.0.push('!');
                    Ok(())
                },
                no_error,
            )
            .first_async(),
    )
    .unwrap()
    .unwrap();
    assert_eq!(
        (result.position.id, result.context.1 .0.as_str()),
        (edge, "7!")
    );
}

#[test]
fn async_edge_read_resumes_and_missing_edge_terminates() {
    let view = Controlled::default();
    let pulls = AtomicUsize::new(0);
    let calls = AtomicUsize::new(0);
    let mut query = async_read_edge_context(
        source(
            &view,
            [1, 8, 2].map(|id| EdgePosition { id }),
            "edge",
            &pulls,
        ),
        |edge, old| {
            calls.fetch_add(1, Relaxed);
            assert_eq!(view.guards.load(Relaxed), 1);
            Ok(Some((*EdgeRef::weight(edge), old.0)))
        },
        |e| e,
    );
    assert!(std::ptr::eq(query.view(), &view));
    assert_eq!(view.reads.load(Relaxed), 0);
    assert!(poll_once(query.next()).is_pending());
    let item = ready(query.next()).unwrap().unwrap();
    assert_eq!((item.position.id, item.context), (1, (1, "edge")));
    assert_eq!(view.guards.load(Relaxed), 0);
    assert_eq!(view.reads.load(Relaxed), 1);
    assert_eq!(pulls.load(Relaxed), 1);
    assert!(poll_once(query.next()).is_pending());
    assert_eq!(ready(query.next()), Err(TraversalError::MissingEdge));
    assert!(ready(query.next()).unwrap().is_none());
    assert_eq!(calls.load(Relaxed), 1);
}

#[test]
fn sparse_node_projection_skips_mismatches_and_keeps_order_and_duplicates() {
    use graph_storage::SparseGraph;
    let label = String::from("first");
    let mut graph = SparseGraph::<_, ()>::new();
    let first = graph.insert_node(Model(Some(&label))).unwrap();
    let skipped = graph.insert_node(Model(None)).unwrap();
    let second = graph.insert_node(Model(Some("second"))).unwrap();
    let pulls = AtomicUsize::new(0);
    let calls = AtomicUsize::new(0);
    let mut query = project_node_context::<_, _, Label, _, _, _>(
        source(
            &graph,
            [second, skipped, first, second].map(|id| NodePosition { id }),
            &label,
            &pulls,
        ),
        |projected, context| {
            calls.fetch_add(1, Relaxed);
            Ok(Some(format!("{}:{}", projected.get().unwrap(), context.0)))
        },
    );
    assert!(std::ptr::eq(query.view(), &graph));
    assert_eq!(pulls.load(Relaxed), 0);
    for (id, text) in [
        (second, "second:first"),
        (first, "first:first"),
        (second, "second:first"),
    ] {
        let item = query.next().unwrap().unwrap();
        assert_eq!((item.position.id, item.context.as_str()), (id, text));
    }
    assert!(query.next().unwrap().is_none());
    assert_eq!(calls.load(Relaxed), 3);
}

fn source<'g, G, P>(
    view: &'g G,
    positions: impl IntoIterator<Item = P>,
    text: &'g str,
    pulls: &'g AtomicUsize,
) -> Source<'g, G, P, Payload<'g>> {
    Source {
        view,
        items: positions
            .into_iter()
            .map(|position| Traverser {
                position,
                context: Payload(text),
            })
            .collect::<Vec<_>>()
            .into_iter(),
        pulls,
    }
}

fn poll_once<F: Future>(future: F) -> Poll<F::Output> {
    std::pin::pin!(future).poll(&mut Context::from_waker(Waker::noop()))
}

fn ready<F: Future>(future: F) -> F::Output {
    match poll_once(future) {
        Poll::Ready(output) => output,
        Poll::Pending => panic!("expected readiness in this poll"),
    }
}

async fn suspend_once() {
    let mut suspended = false;
    poll_fn(|cx| {
        if std::mem::replace(&mut suspended, true) {
            Poll::Ready(())
        } else {
            cx.waker().wake_by_ref();
            Poll::Pending
        }
    })
    .await
}

#[derive(Default)]
struct Controlled {
    reads: AtomicUsize,
    pending: AtomicUsize,
    guards: AtomicUsize,
    probes: AtomicUsize,
}

struct Lease<'a>(&'a AtomicUsize);
impl<'a> Lease<'a> {
    fn new(count: &'a AtomicUsize) -> Self {
        count.fetch_add(1, Relaxed);
        Self(count)
    }
}
impl Drop for Lease<'_> {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Relaxed);
    }
}

struct Guard<'a> {
    view: &'a Controlled,
    id: u8,
    _lease: Lease<'a>,
}

impl Controlled {
    fn read(&self, id: u8) -> impl Future<Output = Result<Option<Guard<'_>>, &'static str>> + Send {
        self.reads.fetch_add(1, Relaxed);
        let pending = Lease::new(&self.pending);
        async move {
            suspend_once().await;
            drop(pending);
            match id {
                8 => Ok(None),
                9 => Err("backend"),
                _ => Ok(Some(self.guard(id))),
            }
        }
    }
    fn guard(&self, id: u8) -> Guard<'_> {
        Guard {
            id,
            view: self,
            _lease: Lease::new(&self.guards),
        }
    }
}

impl GraphBase for Controlled {
    type NodeId = u8;
    type EdgeId = u8;
}
impl NodeRef for Guard<'_> {
    type NodeId = u8;
    type Weight = u8;
    fn id(&self) -> u8 {
        self.id
    }
    fn weight(&self) -> &u8 {
        &self.id
    }
}
impl EdgeRef for Guard<'_> {
    type NodeId = u8;
    type EdgeId = u8;
    type Weight = u8;
    fn id(&self) -> u8 {
        self.id
    }
    fn source(&self) -> u8 {
        0
    }
    fn target(&self) -> u8 {
        1
    }
    fn weight(&self) -> &u8 {
        &self.id
    }
}
impl EdgeAccess for Controlled {
    type Edge = u8;
    type EdgeRef<'a> = Guard<'a>;
    fn edge(&self, id: u8) -> Option<Guard<'_>> {
        self.reads.fetch_add(1, Relaxed);
        (id != 8).then(|| self.guard(id))
    }
}

impl AsyncNodeAccess for Controlled {
    type Node = u8;
    type Error = &'static str;
    type NodeRef<'a> = Guard<'a>;
    fn node(&self, id: u8) -> impl Future<Output = Result<Option<Guard<'_>>, Self::Error>> + Send {
        self.read(id)
    }
}
impl AsyncEdgeAccess for Controlled {
    type Edge = u8;
    type Error = &'static str;
    type EdgeRef<'a> = Guard<'a>;
    fn edge(&self, id: u8) -> impl Future<Output = Result<Option<Guard<'_>>, Self::Error>> + Send {
        self.read(id)
    }
}

#[test]
fn sync_edge_read_drops_guard_before_delivery_and_before_error() {
    let view = Controlled::default();
    let pulls = AtomicUsize::new(0);
    let mut query = read_edge_context(
        source(
            &view,
            [1, 2, 3].map(|id| EdgePosition { id }),
            "edge",
            &pulls,
        ),
        |edge, _| {
            assert_eq!(view.guards.load(Relaxed), 1);
            match *EdgeRef::weight(edge) {
                2 => Err("callback"),
                value => Ok(Some(value)),
            }
        },
    );
    assert_eq!(query.next().unwrap().unwrap().context, 1);
    assert_eq!(view.guards.load(Relaxed), 0);
    assert_eq!(query.next(), Err(TraversalError::Execution("callback")));
    assert_eq!(view.guards.load(Relaxed), 0);
    assert!(query.next().unwrap().is_none());
    assert_eq!(view.reads.load(Relaxed), 2);
}

#[test]
fn await_edge_skip_then_first_business_error_releases_operation_and_upstream() {
    let view = Controlled::default();
    let pulls = AtomicUsize::new(0);
    let calls = AtomicUsize::new(0);
    let active = AtomicUsize::new(0);
    let lease = Lease::new(&active);
    let mut query = await_edge_context(
        source(
            &view,
            [0, 1, 2].map(|id| EdgePosition { id }),
            "edge",
            &pulls,
        ),
        {
            let calls = &calls;
            move |guard, _| {
                let _ = &lease;
                calls.fetch_add(1, Relaxed);
                async move {
                    suspend_once().await;
                    match *EdgeRef::weight(&guard) {
                        0 => Ok(None::<()>),
                        _ => Err("business"),
                    }
                }
            }
        },
        |_| panic!("business errors must not be mapped"),
    );
    assert!(poll_once(query.next()).is_pending()); // first read
    assert!(poll_once(query.next()).is_pending()); // first callback
    assert!(poll_once(query.next()).is_pending()); // first skipped; second read
    assert_eq!(view.guards.load(Relaxed), 0);
    assert!(poll_once(query.next()).is_pending()); // second callback
    assert_eq!(
        ready(query.next()),
        Err(TraversalError::Execution("business"))
    );
    assert_eq!(active.load(Relaxed), 0);
    assert_eq!(view.guards.load(Relaxed), 0);
    assert_eq!(view.pending.load(Relaxed), 0);
    assert!(ready(query.next()).unwrap().is_none());
    assert_eq!(calls.load(Relaxed), 2);
    assert_eq!(pulls.load(Relaxed), 2);
}

#[test]
fn await_node_resumes_the_same_read_and_owned_callback() {
    let view = Controlled::default();
    let pulls = AtomicUsize::new(0);
    let calls = AtomicUsize::new(0);
    let session = String::from("session");
    let session = session.as_str();
    let mut query = await_node_context(
        source(&view, [1, 2].map(|id| NodePosition { id }), session, &pulls),
        |node, context| {
            calls.fetch_add(1, Relaxed);
            async move {
                let projected = Project::<Label>::project(&node).unwrap();
                suspend_once().await;
                Ok(Some(format!("{session}:{}:{projected}", context.0)))
            }
        },
        |e| e,
    );
    assert!(std::ptr::eq(query.view(), &view));
    assert_eq!(view.reads.load(Relaxed), 0);
    assert!(poll_once(query.next()).is_pending());
    assert_eq!(view.pending.load(Relaxed), 1);
    assert_eq!(calls.load(Relaxed), 0);
    assert!(poll_once(query.next()).is_pending());
    assert_eq!(view.pending.load(Relaxed), 0);
    assert_eq!(view.guards.load(Relaxed), 1);
    assert_eq!(calls.load(Relaxed), 1);
    let item = ready(query.next()).unwrap().unwrap();
    assert_eq!(
        (item.position.id, item.context.as_str()),
        (1, "session:session:1")
    );
    assert_eq!(view.guards.load(Relaxed), 0);
    assert_eq!(view.reads.load(Relaxed), 1);
    assert_eq!(calls.load(Relaxed), 1);
    assert_eq!(pulls.load(Relaxed), 1);
    assert!(poll_once(query.next()).is_pending());
    drop(query);
    assert_eq!(view.pending.load(Relaxed), 0);
}

#[test]
fn await_edge_keeps_the_guard_until_the_operation_is_dropped() {
    let view = Controlled::default();
    let pulls = AtomicUsize::new(0);
    let callbacks = AtomicUsize::new(0);
    let mut query = await_edge_context(
        source(&view, [1, 2].map(|id| EdgePosition { id }), "edge", &pulls),
        |edge, context| {
            callbacks.fetch_add(1, Relaxed);
            async move {
                let weight = EdgeRef::weight(&edge);
                suspend_once().await;
                Ok(Some((*weight, context.0)))
            }
        },
        |e| e,
    );
    assert!(std::ptr::eq(query.view(), &view));
    assert_eq!(view.reads.load(Relaxed), 0);
    assert!(poll_once(query.next()).is_pending());
    assert!(poll_once(query.next()).is_pending());
    assert_eq!(view.guards.load(Relaxed), 1);
    let first = ready(query.next()).unwrap().unwrap();
    assert_eq!((first.position.id, first.context), (1, (1, "edge")));
    assert_eq!(view.guards.load(Relaxed), 0);
    assert_eq!(view.reads.load(Relaxed), 1);
    assert_eq!(callbacks.load(Relaxed), 1);
    assert!(poll_once(query.next()).is_pending());
    assert!(poll_once(query.next()).is_pending());
    assert_eq!(view.guards.load(Relaxed), 1);
    drop(query);
    assert_eq!(view.guards.load(Relaxed), 0);
}
