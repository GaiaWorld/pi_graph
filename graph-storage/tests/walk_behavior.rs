use graph_core::{GraphInsert, GraphRemove};
use graph_query::AsyncTraversalExt;
use graph_query::{EdgeDirection::Outgoing, QueryExt, Traversal, TraversalExt};
use graph_storage::{SparseAsyncRead, SparseNodeId};
use std::convert::Infallible;
use std::future::Future;
use std::task::{Context, Poll, Waker};

fn ready<F: Future + Send>(future: F) -> F::Output {
    match std::pin::pin!(future)
        .as_mut()
        .poll(&mut Context::from_waker(Waker::noop()))
    {
        Poll::Ready(output) => output,
        Poll::Pending => panic!("Sparse operation must be immediately ready"),
    }
}

#[test]
fn sparse_graph_query_starts_preserve_visible_identities_and_continue_walking() {
    let mut graph = SparseGraph::new();
    let from = graph.insert_node("from").unwrap();
    let to = graph.insert_node("to").unwrap();
    let isolated = graph.insert_node("isolated").unwrap();
    let first = graph.insert_edge(from, to, "match").unwrap();
    let second = graph.insert_edge(from, to, "match").unwrap();
    let other = graph.insert_edge(to, from, "other").unwrap();
    let node_match = |name: &&str| *name == "from";
    let edge_match = |label: &&str| *label == "match";
    let missing = |value: &&str| *value == "missing";
    let q = graph.query();
    let node_id = |item: graph_query::Traverser<graph_query::NodePosition<_>>| item.position.id;
    let edge_id = |item: graph_query::Traverser<graph_query::EdgePosition<_>>| item.position.id;

    let all_nodes: Vec<_> = q
        .all_nodes()
        .values(node_id)
        .collect::<Result<_, _>>()
        .unwrap();
    assert_eq!(all_nodes, [from, to, isolated]);
    let all_edges: Vec<_> = q
        .all_edges()
        .values(edge_id)
        .collect::<Result<_, _>>()
        .unwrap();
    assert_eq!(all_edges, [first, second, other]);
    let mut walk = q.all_nodes().out_edges().target();
    assert_eq!(walk.next().unwrap().map(node_id), Some(to));
    assert_eq!(walk.next().unwrap().map(node_id), Some(to));
    assert_eq!(walk.next().unwrap().map(node_id), Some(from));
    assert!(walk.next().unwrap().is_none());
    assert_eq!(
        q.all_edges().source().next().unwrap().map(node_id),
        Some(from)
    );
    let matched: Vec<_> = q
        .nodes_by_query(&node_match)
        .out_edges()
        .values(edge_id)
        .collect::<Result<_, _>>()
        .unwrap();
    assert_eq!(matched, [first, second]);
    let matched: Vec<_> = q
        .edges_by_query(&edge_match)
        .source()
        .values(node_id)
        .collect::<Result<_, _>>()
        .unwrap();
    assert_eq!(matched, [from, from]);
    assert!(q.nodes_by_query(&missing).next().unwrap().is_none());
    assert!(q.edges_by_query(&missing).next().unwrap().is_none());

    let view = SparseAsyncRead::new(&graph);
    let q = view.query();
    let all_nodes: Vec<_> = ready(
        q.async_all_nodes()
            .async_values(node_id)
            .collect_into_async(),
    )
    .unwrap();
    assert_eq!(all_nodes, [from, to, isolated]);
    let all_edges: Vec<_> = ready(
        q.async_all_edges()
            .async_values(edge_id)
            .collect_into_async(),
    )
    .unwrap();
    assert_eq!(all_edges, [first, second, other]);
    let walked: Vec<_> = ready(
        q.async_all_nodes()
            .async_out_edges()
            .async_target()
            .async_values(node_id)
            .collect_into_async(),
    )
    .unwrap();
    assert_eq!(walked, [to, to, from]);
    let walked: Vec<_> = ready(
        q.async_all_edges()
            .async_source()
            .async_values(node_id)
            .collect_into_async(),
    )
    .unwrap();
    assert_eq!(walked, [from, from, to]);
    let matched: Vec<_> = ready(
        q.async_nodes_by_query(&node_match)
            .async_out_edges()
            .async_values(edge_id)
            .collect_into_async(),
    )
    .unwrap();
    assert_eq!(matched, [first, second]);
    let matched: Vec<_> = ready(
        q.async_edges_by_query(&edge_match)
            .async_source()
            .async_values(node_id)
            .collect_into_async(),
    )
    .unwrap();
    assert_eq!(matched, [from, from]);
    assert!(ready(q.async_nodes_by_query(&missing).next())
        .unwrap()
        .is_none());
    assert!(ready(q.async_edges_by_query(&missing).next())
        .unwrap()
        .is_none());
}

fn no_error(error: Infallible) -> Infallible {
    match error {}
}

#[test]
fn async_walk_limits_each_anchor_and_preserves_order() {
    let Fixture { graph, people, .. } = fixture();
    let view = SparseAsyncRead::new(&graph);
    let checks = std::sync::atomic::AtomicUsize::new(0);
    let projects = |label: &&str| {
        checks.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        created(label)
    };
    let names: Vec<_> = ready(
        view.query()
            .async_nodes_by_id(people)
            .async_edges(Outgoing, &follows)
            .async_target()
            .async_edges(Outgoing, &projects)
            .limit_per_anchor(1)
            .async_target()
            .async_map_node(|node, ()| Ok(*graph_core::NodeRef::weight(node)), no_error)
            .collect_into_async(),
    )
    .unwrap();
    assert_eq!(names, ["P", "Q", "P", "P"]);
    assert_eq!(checks.into_inner(), 4);
}

struct Fixture {
    graph: SparseGraph<&'static str, &'static str>,
    people: [SparseNodeId; 4],
    authors: [SparseNodeId; 2],
    projects: [SparseNodeId; 2],
}

fn fixture() -> Fixture {
    let mut graph = SparseGraph::new();
    let [alice, bob, empty, carol, dan, eve, p, q] =
        ["Alice", "Bob", "Empty", "Carol", "Dan", "Eve", "P", "Q"]
            .map(|name| graph.insert_node(name).unwrap());
    for (source, target, label) in [
        (alice, dan, "knows"),
        (alice, dan, "follows"),
        (alice, carol, "follows"),
        (bob, eve, "follows"),
        (bob, carol, "follows"),
        (carol, p, "created"),
        (carol, p, "created"),
        (carol, q, "created"),
        (eve, q, "created"),
    ] {
        graph.insert_edge(source, target, label).unwrap();
    }
    Fixture {
        graph,
        people: [alice, empty, bob, alice],
        authors: [carol, eve],
        projects: [p, q],
    }
}

fn follows(label: &&str) -> bool {
    *label == "follows"
}
fn created(label: &&str) -> bool {
    *label == "created"
}

#[test]
fn sync_walk_limits_each_anchor_and_does_not_probe_past_quota() {
    let Fixture { graph, people, .. } = fixture();
    let checked = std::cell::Cell::new(0);
    let projects = |label: &&str| {
        checked.set(checked.get() + 1);
        created(label)
    };
    let names: Vec<_> = graph
        .query()
        .nodes_by_id(people)
        .edges(Outgoing, &follows)
        .target()
        .edges(Outgoing, &projects)
        .limit_per_anchor(1)
        .target()
        .map_node(|node, ()| Ok(*graph_core::NodeRef::weight(node)))
        .collect::<Result<_, _>>()
        .unwrap();
    assert_eq!(names, ["P", "Q", "P", "P"]);
    assert_eq!(checked.get(), 4);
}
use graph_storage::SparseGraph;

#[test]
fn sync_nested_detour_restores_both_parent_positions_and_keeps_duplicates() {
    let Fixture {
        graph,
        people,
        authors: [carol, eve],
        projects: [p, q],
    } = fixture();
    let actual: Vec<_> = graph
        .query()
        .nodes_by_id(people)
        .detour(|view, person| {
            graph_query::seed(view, person)
                .edges(Outgoing, &follows)
                .target()
                .detour(|view, author| {
                    graph_query::seed(view, author)
                        .edges(Outgoing, &created)
                        .target()
                        .map_context(|project, ()| Box::new(project.id))
                })
                .map_context(|author, project| (author.id, project))
        })
        .into_iter()
        .map(|result| result.map(|item| (item.position.id, item.context.0, *item.context.1)))
        .collect::<Result<_, _>>()
        .unwrap();
    let [alice, _, bob, _] = people;
    assert_eq!(
        actual,
        [
            (alice, carol, p),
            (alice, carol, p),
            (alice, carol, q),
            (bob, eve, q),
            (bob, carol, p),
            (bob, carol, p),
            (bob, carol, q),
            (alice, carol, p),
            (alice, carol, p),
            (alice, carol, q),
        ]
    );
}

#[test]
fn sync_select_keeps_first_tie_and_walk_continues_from_winner() {
    let Fixture {
        graph,
        people: [alice, empty, bob, _],
        authors: [carol, _],
        ..
    } = fixture();
    struct Score(usize);
    let names: Vec<_> = graph
        .query()
        .nodes_by_id([empty, alice, bob, carol])
        .filter_results(|person, ()| person.id != carol)
        .read_node_context(|node, ()| {
            Ok(Some(Score(usize::from(
                *graph_core::NodeRef::weight(node) != "Empty",
            ))))
        })
        .select_by(|candidate, best| candidate.context.0.cmp(&best.context.0))
        .map_context(|_, _| ())
        .edges(Outgoing, &follows)
        .target()
        .edges(Outgoing, &created)
        .target()
        .map_node(|node, ()| Ok(*graph_core::NodeRef::weight(node)))
        .collect::<Result<_, _>>()
        .unwrap();
    assert_eq!(names, ["P", "P", "Q"]);
}

#[test]
fn async_nested_detour_restores_both_parent_positions_and_keeps_duplicates() {
    let Fixture {
        graph,
        people,
        authors: [carol, eve],
        projects: [p, q],
    } = fixture();
    let view = SparseAsyncRead::new(&graph);
    let actual: Vec<_> = ready(
        view.query()
            .async_nodes_by_id(people)
            .async_detour(|view, person| {
                graph_query::async_seed(view, person)
                    .async_edges(Outgoing, &follows)
                    .async_target()
                    .async_detour(|view, author| {
                        graph_query::async_seed(view, author)
                            .async_edges(Outgoing, &created)
                            .async_target()
                            .async_read_node_context(
                                |node, ()| Ok(Some(OwnedProject(graph_core::NodeRef::id(node)))),
                                no_error,
                            )
                    })
                    .async_map_context(|author, project| (author.id, project))
            })
            .collect_async(),
    )
    .unwrap()
    .into_iter()
    .map(|item| (item.position.id, item.context.0, item.context.1 .0))
    .collect();
    let [alice, _, bob, _] = people;
    assert_eq!(
        actual,
        [
            (alice, carol, p),
            (alice, carol, p),
            (alice, carol, q),
            (bob, eve, q),
            (bob, carol, p),
            (bob, carol, p),
            (bob, carol, q),
            (alice, carol, p),
            (alice, carol, p),
            (alice, carol, q),
        ]
    );
}

#[test]
fn async_select_keeps_first_tie_and_walk_continues_from_winner() {
    let Fixture {
        graph,
        people: [alice, empty, bob, _],
        authors: [carol, _],
        ..
    } = fixture();
    let view = SparseAsyncRead::new(&graph);
    struct Score(usize);
    let names: Vec<_> = ready(
        view.query()
            .async_nodes_by_id([empty, alice, bob, carol])
            .async_filter_results(|person, ()| person.id != carol)
            .async_read_node_context(
                |node, ()| {
                    Ok(Some(Score(usize::from(
                        *graph_core::NodeRef::weight(node) != "Empty",
                    ))))
                },
                no_error,
            )
            .async_select_by(|candidate, best| candidate.context.0.cmp(&best.context.0))
            .async_map_context(|_, _| ())
            .async_edges(Outgoing, &follows)
            .async_target()
            .async_edges(Outgoing, &created)
            .async_target()
            .async_map_node(|node, ()| Ok(*graph_core::NodeRef::weight(node)), no_error)
            .collect_into_async(),
    )
    .unwrap();
    assert_eq!(names, ["P", "P", "Q"]);
}

struct OwnedProject(SparseNodeId);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ReadEvent {
    Open(u8),
    Poll(u8),
    DropOpen(u8),
    Next(u8),
    DropCursor(u8),
    StartRead(u8),
    PollRead(u8),
    OwnResult(u8),
    DropResult(u8),
}
use graph_core::{
    AsyncAdjacentEdgeSearch, AsyncCursor, AsyncEdgeEndpoints, AsyncNodePresence, GraphBase,
};
use graph_query::{AsyncTraversal, EdgeDirection, TraversalError};
use std::sync::Mutex;
use ReadEvent::*;

#[derive(Default)]
struct DelayedView {
    events: Mutex<Vec<ReadEvent>>,
    fail_open_at: Option<u8>,
    fail_cursor_at: Option<u8>,
    pause_second_read: bool,
}

impl DelayedView {
    fn log(&self, event: ReadEvent) {
        self.events.lock().unwrap().push(event);
    }
    fn events(&self) -> Vec<ReadEvent> {
        self.events.lock().unwrap().clone()
    }
}

impl GraphBase for DelayedView {
    type NodeId = u8;
    type EdgeId = u8;
}

impl AsyncNodePresence for DelayedView {
    type Error = &'static str;
    async fn contains_node(&self, id: u8) -> Result<bool, Self::Error> {
        Ok(id < 4)
    }
}

impl AsyncEdgeEndpoints for DelayedView {
    type Error = &'static str;
    async fn endpoints(&self, edge: u8) -> Result<Option<(u8, u8)>, Self::Error> {
        Ok((edge < 3).then_some((edge, edge + 1)))
    }
}

struct OpenGuard<'a>(&'a DelayedView, u8);
impl Drop for OpenGuard<'_> {
    fn drop(&mut self) {
        self.0.log(DropOpen(self.1));
    }
}

struct DelayedCursor<'a> {
    view: &'a DelayedView,
    anchor: u8,
    delivered: u8,
    second_read_started: bool,
}
impl Drop for DelayedCursor<'_> {
    fn drop(&mut self) {
        self.view.log(DropCursor(self.anchor));
    }
}
impl AsyncCursor for DelayedCursor<'_> {
    type Item = u8;
    type Error = &'static str;
    async fn next(&mut self) -> Result<Option<u8>, Self::Error> {
        if self.view.fail_cursor_at == Some(self.anchor) {
            return Err("cursor");
        }
        let count = if self.view.pause_second_read { 3 } else { 1 };
        if self.view.pause_second_read && self.delivered == 1 {
            let edge = self.anchor + 1;
            std::future::poll_fn(|cx| {
                let starting = !std::mem::replace(&mut self.second_read_started, true);
                if starting {
                    self.view.log(StartRead(edge));
                }
                self.view.log(PollRead(edge));
                if starting {
                    cx.waker().wake_by_ref();
                    Poll::Pending
                } else {
                    Poll::Ready(())
                }
            })
            .await;
        }
        self.view.log(Next(self.anchor));
        if self.delivered == count {
            return Ok(None);
        }
        let edge = self.anchor + self.delivered;
        self.delivered += 1;
        Ok(Some(edge))
    }
}

impl AsyncAdjacentEdgeSearch<str> for DelayedView {
    type Error = &'static str;
    type Cursor<'a> = DelayedCursor<'a>;
    fn search_adjacent_edges<'a>(
        &'a self,
        anchor: u8,
        direction: EdgeDirection,
        label: &'a str,
    ) -> impl Future<Output = Result<Self::Cursor<'a>, Self::Error>> + Send + 'a {
        assert_eq!(direction, Outgoing);
        assert_eq!(label, if anchor == 0 { "follows" } else { "created" });
        self.open_cursor(anchor)
    }
}

impl DelayedView {
    fn open_cursor(
        &self,
        anchor: u8,
    ) -> impl Future<Output = Result<DelayedCursor<'_>, &'static str>> + Send {
        self.log(Open(anchor));
        let guard = OpenGuard(self, anchor);
        async move {
            let mut pending = true;
            std::future::poll_fn(|cx| {
                guard.0.log(Poll(anchor));
                if std::mem::replace(&mut pending, false) {
                    cx.waker().wake_by_ref();
                    std::task::Poll::Pending
                } else {
                    std::task::Poll::Ready(())
                }
            })
            .await;
            drop(guard);
            if self.fail_open_at == Some(anchor) {
                return Err("prepare");
            }
            Ok(DelayedCursor {
                view: self,
                anchor,
                delivered: 0,
                second_read_started: false,
            })
        }
    }
}

impl graph_core::AsyncOutEdges for DelayedView {
    type Error = &'static str;
    type Cursor<'a> = DelayedCursor<'a>;

    fn out_edges(
        &self,
        node: u8,
    ) -> impl Future<Output = Result<Self::Cursor<'_>, Self::Error>> + Send {
        self.open_cursor(node)
    }
}

#[test]
fn async_out_edges_resumes_the_current_anchor_and_stops_at_first_error() {
    let view = DelayedView {
        pause_second_read: true,
        fail_open_at: Some(1),
        ..DelayedView::default()
    };
    let mut walk = view
        .query()
        .async_nodes_by_id([0, 1, 2])
        .async_out_edges()
        .async_target();
    assert!(view.events().is_empty());
    expect_pending(walk.next());
    assert_eq!(
        ready(walk.next()).unwrap().map(|item| item.position.id),
        Some(1)
    );
    expect_pending(walk.next());
    assert_eq!(
        ready(walk.next()).unwrap().map(|item| item.position.id),
        Some(2)
    );
    assert_eq!(
        ready(walk.next()).unwrap().map(|item| item.position.id),
        Some(3)
    );
    expect_pending(walk.next());
    assert!(matches!(
        ready(walk.next()),
        Err(TraversalError::Execution("prepare"))
    ));
    assert!(ready(walk.next()).unwrap().is_none());
    assert_eq!(
        view.events(),
        [
            Open(0),
            Poll(0),
            Poll(0),
            DropOpen(0),
            Next(0),
            StartRead(1),
            PollRead(1),
            PollRead(1),
            Next(0),
            Next(0),
            Next(0),
            DropCursor(0),
            Open(1),
            Poll(1),
            Poll(1),
            DropOpen(1),
        ]
    );
}

impl graph_core::AsyncNodeIds for DelayedView {
    type Error = &'static str;
    type Cursor<'a> = DelayedCursor<'a>;

    fn node_ids(&self) -> impl Future<Output = Result<Self::Cursor<'_>, Self::Error>> + Send {
        self.open_cursor(0)
    }
}

impl graph_core::AsyncEdgeIds for DelayedView {
    type Error = &'static str;
    type Cursor<'a> = DelayedCursor<'a>;

    fn edge_ids(&self) -> impl Future<Output = Result<Self::Cursor<'_>, Self::Error>> + Send {
        self.open_cursor(0)
    }
}

impl graph_core::AsyncNodeSearch<str> for DelayedView {
    type Error = &'static str;
    type Cursor<'a> = DelayedCursor<'a>;

    fn search_nodes<'a>(
        &'a self,
        query: &'a str,
    ) -> impl Future<Output = Result<Self::Cursor<'a>, Self::Error>> + Send + 'a {
        assert_eq!(query, "match");
        self.open_cursor(0)
    }
}

impl graph_core::AsyncEdgeSearch<str> for DelayedView {
    type Error = &'static str;
    type Cursor<'a> = DelayedCursor<'a>;

    fn search_edges<'a>(
        &'a self,
        query: &'a str,
    ) -> impl Future<Output = Result<Self::Cursor<'a>, Self::Error>> + Send + 'a {
        assert_eq!(query, "match");
        self.open_cursor(0)
    }
}

fn check_async_start<T, P>(view: &DelayedView, mut start: T, id: impl Fn(P) -> u8)
where
    T: AsyncTraversal<Position = P, Context = (), Error = TraversalError<&'static str>>,
{
    assert!(view.events().is_empty());
    drop(start.next());
    assert!(view.events().is_empty());
    expect_pending(start.next());
    assert_eq!(view.events(), [Open(0), Poll(0)]);
    assert_eq!(
        ready(start.next()).unwrap().map(|item| id(item.position)),
        Some(0)
    );
    expect_pending(start.next());
    assert_eq!(view.events().last(), Some(&PollRead(1)));
    assert_eq!(
        ready(start.next()).unwrap().map(|item| id(item.position)),
        Some(1)
    );
    assert_eq!(
        ready(start.next()).unwrap().map(|item| id(item.position)),
        Some(2)
    );
    assert!(ready(start.next()).unwrap().is_none());
    assert_eq!(
        view.events(),
        [
            Open(0),
            Poll(0),
            Poll(0),
            DropOpen(0),
            Next(0),
            StartRead(1),
            PollRead(1),
            PollRead(1),
            Next(0),
            Next(0),
            Next(0),
            DropCursor(0),
        ]
    );
    assert!(ready(start.next()).unwrap().is_none());
    assert_eq!(view.events().len(), 12);
}

#[test]
fn async_query_starts_resume_the_same_prepare_and_cursor_read() {
    let delayed = || DelayedView {
        pause_second_read: true,
        ..DelayedView::default()
    };
    let view = delayed();
    check_async_start(&view, view.query().async_all_nodes(), |p| p.id);
    let view = delayed();
    check_async_start(&view, view.query().async_all_edges(), |p| p.id);
    let view = delayed();
    check_async_start(&view, view.query().async_nodes_by_query("match"), |p| p.id);
    let view = delayed();
    check_async_start(&view, view.query().async_edges_by_query("match"), |p| p.id);
}

#[test]
fn async_query_starts_release_on_first_error_or_drop() {
    let view = DelayedView {
        fail_open_at: Some(0),
        ..DelayedView::default()
    };
    let mut start = view.query().async_all_edges();
    expect_pending(start.next());
    assert!(matches!(
        ready(start.next()),
        Err(TraversalError::Execution("prepare"))
    ));
    assert!(ready(start.next()).unwrap().is_none());
    assert_eq!(view.events(), [Open(0), Poll(0), Poll(0), DropOpen(0)]);

    let view = DelayedView {
        fail_cursor_at: Some(0),
        ..DelayedView::default()
    };
    let mut start = view.query().async_nodes_by_query("match");
    expect_pending(start.next());
    assert!(matches!(
        ready(start.next()),
        Err(TraversalError::Execution("cursor"))
    ));
    assert!(ready(start.next()).unwrap().is_none());
    assert_eq!(
        view.events(),
        [Open(0), Poll(0), Poll(0), DropOpen(0), DropCursor(0)]
    );

    let view = DelayedView::default();
    let mut start = view.query().async_edges_by_query("match");
    expect_pending(start.next());
    drop(start);
    assert_eq!(view.events(), [Open(0), Poll(0), DropOpen(0)]);

    let view = DelayedView {
        pause_second_read: true,
        ..DelayedView::default()
    };
    let mut start = view.query().async_all_nodes();
    expect_pending(start.next());
    assert!(ready(start.next()).unwrap().is_some());
    expect_pending(start.next());
    drop(start);
    assert_eq!(
        view.events(),
        [
            Open(0),
            Poll(0),
            Poll(0),
            DropOpen(0),
            Next(0),
            StartRead(1),
            PollRead(1),
            DropCursor(0),
        ]
    );
}

struct SyncIds<'a>(&'a DelayedView, Option<u8>);

impl Iterator for SyncIds<'_> {
    type Item = u8;

    fn next(&mut self) -> Option<u8> {
        self.0.log(Next(0));
        self.1.take()
    }
}

impl Drop for SyncIds<'_> {
    fn drop(&mut self) {
        self.0.log(DropCursor(0));
    }
}

impl graph_core::NodeIds for DelayedView {
    type NodeIds<'a> = SyncIds<'a>;

    fn node_ids(&self) -> Self::NodeIds<'_> {
        self.log(Open(0));
        SyncIds(self, Some(7))
    }
}

impl graph_core::EdgeSearch<str> for DelayedView {
    type Error = &'static str;
    type Iter<'a> = SyncIds<'a>;

    fn search_edges<'a>(&'a self, query: &'a str) -> Result<Self::Iter<'a>, Self::Error> {
        assert_eq!(query, "match");
        self.log(Open(0));
        if self.fail_open_at == Some(0) {
            return Err("prepare");
        }
        Ok(SyncIds(self, Some(7)))
    }
}

#[test]
fn sync_query_starts_defer_open_and_release_on_end_or_drop() {
    let view = DelayedView::default();
    let mut start = view.query().all_nodes();
    assert!(view.events().is_empty());
    assert_eq!(start.next().unwrap().map(|item| item.position.id), Some(7));
    assert!(start.next().unwrap().is_none());
    assert!(start.next().unwrap().is_none());
    assert_eq!(view.events(), [Open(0), Next(0), Next(0), DropCursor(0)]);

    let view = DelayedView::default();
    let mut start = view.query().edges_by_query("match");
    assert!(view.events().is_empty());
    assert_eq!(start.next().unwrap().map(|item| item.position.id), Some(7));
    drop(start);
    assert_eq!(view.events(), [Open(0), Next(0), DropCursor(0)]);

    let view = DelayedView {
        fail_open_at: Some(0),
        ..DelayedView::default()
    };
    let mut start = view.query().edges_by_query("match");
    assert!(view.events().is_empty());
    assert!(matches!(
        start.next(),
        Err(TraversalError::Execution("prepare"))
    ));
    assert!(start.next().unwrap().is_none());
    assert_eq!(view.events(), [Open(0)]);
}

fn expect_pending<F: Future + Send>(future: F) {
    assert!(std::pin::pin!(future)
        .as_mut()
        .poll(&mut Context::from_waker(Waker::noop()))
        .is_pending());
}

fn delayed_walk<'a>(
    view: &'a DelayedView,
) -> impl AsyncTraversal<
    Position = graph_query::NodePosition<u8>,
    Context = u8,
    Error = TraversalError<&'static str>,
> + graph_query::TraversalView<'a, Graph = DelayedView>
       + 'a {
    view.query()
        .async_nodes_by_id([0, 0])
        .async_detour(|view, parent| {
            graph_query::async_seed(view, parent)
                .async_edges(Outgoing, "follows")
                .async_target()
                .async_detour(|view, author| {
                    graph_query::async_seed(view, author)
                        .async_edges(Outgoing, "created")
                        .limit_per_anchor(1)
                        .async_target()
                        .async_map_context(|project, ()| project.id)
                })
        })
}

#[test]
fn async_walk_resumes_the_same_open_and_drop_releases_active_operations() {
    let view = DelayedView::default();
    let mut walk = delayed_walk(&view);
    expect_pending(walk.next());
    assert_eq!(view.events(), [Open(0), Poll(0)]);
    expect_pending(walk.next());
    assert_eq!(
        view.events(),
        [
            Open(0),
            Poll(0),
            Poll(0),
            DropOpen(0),
            Next(0),
            Open(1),
            Poll(1)
        ]
    );
    let item = ready(walk.next()).unwrap().unwrap();
    assert_eq!((item.position.id, item.context), (0, 2));
    assert_eq!(
        &view.events()[7..],
        [Poll(1), DropOpen(1), Next(1), DropCursor(1)]
    );
    drop(walk);
    assert_eq!(view.events().last(), Some(&DropCursor(0)));

    let view = DelayedView::default();
    let mut walk = delayed_walk(&view);
    expect_pending(walk.next());
    expect_pending(walk.next());
    drop(walk);
    let events = view.events();
    assert_eq!(events.len(), 9);
    assert!(events[7..].contains(&DropOpen(1)));
    assert!(events[7..].contains(&DropCursor(0)));
}

#[test]
fn async_walk_reports_first_prepare_or_cursor_error_and_releases_the_chain() {
    for (fail_open_at, fail_cursor_at, error) in
        [(Some(1), None, "prepare"), (None, Some(1), "cursor")]
    {
        let view = DelayedView {
            fail_open_at,
            fail_cursor_at,
            ..DelayedView::default()
        };
        let mut walk = delayed_walk(&view);
        expect_pending(walk.next());
        expect_pending(walk.next());
        assert_eq!(ready(walk.next()), Err(TraversalError::Execution(error)));
        let events = view.events();
        assert!(events.contains(&DropOpen(1)));
        assert!(events.contains(&DropCursor(0)));
        assert_eq!(events.contains(&DropCursor(1)), fail_cursor_at.is_some());
        assert_eq!(events.iter().filter(|event| **event == Open(0)).count(), 1);
        assert!(ready(walk.next()).unwrap().is_none());
        assert!(ready(walk.next()).unwrap().is_none());
        assert_eq!(view.events(), events);
    }
}

fn poll_stream<S: futures_core::Stream + Unpin>(
    stream: &mut S,
    waker: &Waker,
) -> Poll<Option<S::Item>> {
    std::pin::Pin::new(stream).poll_next(&mut Context::from_waker(waker))
}

struct ObservedWalk<'a, T> {
    walk: T,
    advances: &'a std::sync::atomic::AtomicUsize,
    dropped: &'a std::sync::atomic::AtomicBool,
    _pin: std::marker::PhantomPinned,
}

impl<T: AsyncTraversal> AsyncTraversal for ObservedWalk<'_, T> {
    type Position = T::Position;
    type Context = T::Context;
    type Error = T::Error;

    async fn next(
        &mut self,
    ) -> Result<Option<graph_query::Traverser<Self::Position, Self::Context>>, Self::Error> {
        self.advances
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        self.walk.next().await
    }
}

impl<T> Drop for ObservedWalk<'_, T> {
    fn drop(&mut self) {
        self.dropped
            .store(true, std::sync::atomic::Ordering::Relaxed);
    }
}

#[test]
fn walk_stream_keeps_the_same_advance_and_uses_the_latest_waker() {
    use std::sync::{
        atomic::{AtomicBool, AtomicUsize, Ordering},
        Arc,
    };
    use std::task::Wake;

    #[derive(Default)]
    struct WakeCount(AtomicUsize);
    impl Wake for WakeCount {
        fn wake(self: Arc<Self>) {
            self.0.fetch_add(1, Ordering::Relaxed);
        }
    }

    let view = DelayedView::default();
    let advances = AtomicUsize::new(0);
    let dropped = AtomicBool::new(false);
    let mut stream = graph_query::traversal_stream(ObservedWalk {
        walk: delayed_walk(&view),
        advances: &advances,
        dropped: &dropped,
        _pin: std::marker::PhantomPinned,
    });
    let first = Arc::new(WakeCount::default());
    let second = Arc::new(WakeCount::default());
    let first_waker = Waker::from(first.clone());
    let second_waker = Waker::from(second.clone());
    assert!(view.events().is_empty());
    assert_eq!(advances.load(Ordering::Relaxed), 0);
    assert!(poll_stream(&mut stream, &first_waker).is_pending());
    assert_eq!(view.events(), [Open(0), Poll(0)]);
    assert_eq!(first.0.load(Ordering::Relaxed), 1);
    assert!(poll_stream(&mut stream, &second_waker).is_pending());
    assert_eq!(first.0.load(Ordering::Relaxed), 1);
    assert_eq!(second.0.load(Ordering::Relaxed), 1);
    let Poll::Ready(Some(Ok(item))) = poll_stream(&mut stream, &second_waker) else {
        panic!("expected a complete Walk item");
    };
    assert_eq!((item.position.id, item.context), (0, 2));
    assert_eq!(advances.load(Ordering::Relaxed), 1);
    assert_eq!(
        &view.events()[2..],
        [
            Poll(0),
            DropOpen(0),
            Next(0),
            Open(1),
            Poll(1),
            Poll(1),
            DropOpen(1),
            Next(1),
            DropCursor(1),
        ]
    );
    assert!(!dropped.load(Ordering::Relaxed));
    drop(stream);
    assert!(dropped.load(Ordering::Relaxed));
    assert_eq!(view.events().last(), Some(&DropCursor(0)));
}

#[test]
fn dropping_a_pending_walk_stream_releases_open_and_cursor() {
    let view = DelayedView::default();
    let mut stream = delayed_walk(&view).into_stream();
    let waker = Waker::noop();
    assert!(poll_stream(&mut stream, waker).is_pending());
    assert!(poll_stream(&mut stream, waker).is_pending());
    let before_drop = view.events().len();
    drop(stream);
    let events = view.events();
    let released = &events[before_drop..];
    assert_eq!(released.len(), 2);
    assert!(released.contains(&DropOpen(1)));
    assert!(released.contains(&DropCursor(0)));
}

#[test]
fn walk_stream_yields_first_error_once_and_releases_upstream() {
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

    let view = DelayedView {
        fail_cursor_at: Some(1),
        ..DelayedView::default()
    };
    let advances = AtomicUsize::new(0);
    let dropped = AtomicBool::new(false);
    let mut stream = graph_query::traversal_stream(ObservedWalk {
        walk: delayed_walk(&view),
        advances: &advances,
        dropped: &dropped,
        _pin: std::marker::PhantomPinned,
    });
    let waker = Waker::noop();
    assert!(poll_stream(&mut stream, waker).is_pending());
    assert!(poll_stream(&mut stream, waker).is_pending());
    assert_eq!(
        poll_stream(&mut stream, waker),
        Poll::Ready(Some(Err(TraversalError::Execution("cursor"))))
    );
    assert!(dropped.load(Ordering::Relaxed));
    let events = view.events();
    assert!(events.contains(&DropOpen(1)));
    assert!(events.contains(&DropCursor(1)));
    assert!(events.contains(&DropCursor(0)));
    assert_eq!(poll_stream(&mut stream, waker), Poll::Ready(None));
    assert_eq!(poll_stream(&mut stream, waker), Poll::Ready(None));
    assert_eq!(advances.load(Ordering::Relaxed), 1);
    assert_eq!(view.events(), events);
}

#[test]
fn walk_values_stream_maps_only_delivered_items_and_exhausts() {
    let view = DelayedView::default();
    let tags = [String::from("project")];
    let mut tags = tags.iter();
    let values = graph_query::async_values(delayed_walk(&view), |item| {
        let tag = tags.next().map(String::as_str);
        (item.position.id, item.context, tag)
    });
    let mut stream = graph_query::values_stream(values);
    let waker = Waker::noop();
    assert!(view.events().is_empty());
    for tag in [Some("project"), None] {
        assert!(poll_stream(&mut stream, waker).is_pending());
        assert!(poll_stream(&mut stream, waker).is_pending());
        assert_eq!(
            poll_stream(&mut stream, waker),
            Poll::Ready(Some(Ok((0, 2, tag))))
        );
    }
    assert_eq!(poll_stream(&mut stream, waker), Poll::Ready(None));
    let events = view.events();
    let released_cursors = events.iter().filter(|event| **event == DropCursor(0));
    assert_eq!(released_cursors.count(), 2);
    assert_eq!(poll_stream(&mut stream, waker), Poll::Ready(None));
    assert_eq!(view.events(), events);
}

#[test]
fn try_values_stream_pulls_only_on_demand_and_yields_the_first_error_once() {
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering::Relaxed};

    for mapping_fails in [false, true] {
        let view = DelayedView {
            fail_cursor_at: (!mapping_fails).then_some(1),
            ..DelayedView::default()
        };
        let advances = AtomicUsize::new(0);
        let dropped = AtomicBool::new(false);
        let calls = AtomicUsize::new(0);
        let suffix = String::from("project");
        let values = graph_query::async_try_values(
            ObservedWalk {
                walk: delayed_walk(&view),
                advances: &advances,
                dropped: &dropped,
                _pin: std::marker::PhantomPinned,
            },
            |item| {
                let call = calls.fetch_add(1, Relaxed);
                if call == 1 {
                    Err(TraversalError::Execution("mapping"))
                } else {
                    Ok((item.context, suffix.as_str()))
                }
            },
        );
        let mut stream = graph_query::try_values_stream(values);
        let waker = Waker::noop();
        assert_eq!(advances.load(Relaxed), 0);
        assert!(view.events().is_empty());
        for _ in 0..2 {
            assert!(poll_stream(&mut stream, waker).is_pending());
            assert_eq!(calls.load(Relaxed), 0);
        }
        if mapping_fails {
            assert_eq!(
                poll_stream(&mut stream, waker),
                Poll::Ready(Some(Ok((2, "project"))))
            );
            assert_eq!(advances.load(Relaxed), 1);
            assert_eq!(calls.load(Relaxed), 1);
            for _ in 0..2 {
                assert!(poll_stream(&mut stream, waker).is_pending());
            }
        }
        let error = if mapping_fails { "mapping" } else { "cursor" };
        assert_eq!(
            poll_stream(&mut stream, waker),
            Poll::Ready(Some(Err(TraversalError::Execution(error))))
        );
        assert!(dropped.load(Relaxed));
        assert_eq!(poll_stream(&mut stream, waker), Poll::Ready(None));
        assert_eq!(poll_stream(&mut stream, waker), Poll::Ready(None));
        assert_eq!(advances.load(Relaxed), 1 + usize::from(mapping_fails));
        assert_eq!(calls.load(Relaxed), 2 * usize::from(mapping_fails));
    }
}

#[test]
fn await_values_stream_keeps_pending_business_work_and_releases_it() {
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering::Relaxed};

    for (upstream_fails, mapping_fails, cancel) in [
        (false, false, false),
        (false, false, true),
        (false, true, false),
        (true, false, false),
    ] {
        let view = DelayedView {
            fail_cursor_at: upstream_fails.then_some(1),
            ..DelayedView::default()
        };
        let advances = AtomicUsize::new(0);
        let dropped = AtomicBool::new(false);
        let calls = AtomicUsize::new(0);
        let suffix = String::from("project");
        let values = graph_query::await_values(
            ObservedWalk {
                walk: delayed_walk(&view),
                advances: &advances,
                dropped: &dropped,
                _pin: std::marker::PhantomPinned,
            },
            |item| {
                calls.fetch_add(1, Relaxed);
                let suffix = suffix.as_str();
                view.log(OwnResult(item.context));
                let guard = CollectedResult {
                    view: &view,
                    edge: item.context,
                };
                async move {
                    let mut polls = 0;
                    std::future::poll_fn(|cx| {
                        polls += 1;
                        if polls <= 2 {
                            cx.waker().wake_by_ref();
                            Poll::Pending
                        } else {
                            Poll::Ready(())
                        }
                    })
                    .await;
                    let context = guard.edge;
                    drop(guard);
                    if mapping_fails {
                        Err(TraversalError::Execution("mapping"))
                    } else {
                        Ok((context, suffix))
                    }
                }
            },
        );
        let mut stream = graph_query::await_values_stream(values);
        let waker = Waker::noop();
        assert_eq!(advances.load(Relaxed), 0);
        assert!(view.events().is_empty());
        for _ in 0..2 {
            assert!(poll_stream(&mut stream, waker).is_pending());
            assert_eq!(calls.load(Relaxed), 0);
        }
        if upstream_fails {
            assert_eq!(
                poll_stream(&mut stream, waker),
                Poll::Ready(Some(Err(TraversalError::Execution("cursor"))))
            );
            assert!(dropped.load(Relaxed));
        } else {
            for _ in 0..2 {
                assert!(poll_stream(&mut stream, waker).is_pending());
                assert_eq!(advances.load(Relaxed), 1);
                assert_eq!(calls.load(Relaxed), 1);
                assert!(!view.events().contains(&DropResult(2)));
            }
            if cancel {
                drop(stream);
                assert!(dropped.load(Relaxed));
                assert!(view.events().contains(&DropCursor(0)));
                assert!(view.events().contains(&DropResult(2)));
                continue;
            }
            if mapping_fails {
                assert_eq!(
                    poll_stream(&mut stream, waker),
                    Poll::Ready(Some(Err(TraversalError::Execution("mapping"))))
                );
                assert!(dropped.load(Relaxed));
            } else {
                assert_eq!(
                    poll_stream(&mut stream, waker),
                    Poll::Ready(Some(Ok((2, "project"))))
                );
                assert!(!dropped.load(Relaxed));
            }
            assert!(view.events().contains(&DropResult(2)));
        }
        assert_eq!(advances.load(Relaxed), 1);
        assert_eq!(calls.load(Relaxed), usize::from(!upstream_fails));
        if upstream_fails || mapping_fails {
            assert_eq!(poll_stream(&mut stream, waker), Poll::Ready(None));
            assert_eq!(poll_stream(&mut stream, waker), Poll::Ready(None));
            assert_eq!(advances.load(Relaxed), 1);
        }
    }
}

#[test]
fn async_try_value_next_distinguishes_upstream_and_mapping_errors() {
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering::Relaxed};

    for mapping_fails in [false, true] {
        let view = DelayedView {
            fail_cursor_at: (!mapping_fails).then_some(1),
            ..DelayedView::default()
        };
        let advances = AtomicUsize::new(0);
        let dropped = AtomicBool::new(false);
        let calls = AtomicUsize::new(0);
        let mut values = graph_query::async_try_values(
            ObservedWalk {
                walk: delayed_walk(&view),
                advances: &advances,
                dropped: &dropped,
                _pin: std::marker::PhantomPinned,
            },
            |item| {
                calls.fetch_add(1, Relaxed);
                if mapping_fails {
                    Err(TraversalError::Execution("mapping"))
                } else {
                    Ok(item.context)
                }
            },
        );
        assert_eq!(advances.load(Relaxed), 0);
        assert_eq!(calls.load(Relaxed), 0);
        assert!(view.events().is_empty());
        let mut next = Box::pin(values.next());
        let mut cx = Context::from_waker(Waker::noop());
        for _ in 0..2 {
            assert!(next.as_mut().poll(&mut cx).is_pending());
            assert_eq!(calls.load(Relaxed), 0);
        }
        let error = if mapping_fails { "mapping" } else { "cursor" };
        assert_eq!(ready(next), Err(TraversalError::Execution(error)));
        assert!(dropped.load(Relaxed));
        assert_eq!(ready(values.next()), Ok(None));
        assert_eq!(ready(values.next()), Ok(None));
        assert_eq!(advances.load(Relaxed), 1);
        assert_eq!(calls.load(Relaxed), usize::from(mapping_fails));
    }
}

#[test]
fn async_try_value_collect_discards_partial_collection_on_mapping_error() {
    let view = DelayedView::default();
    let mut calls = 0;
    let values = graph_query::async_try_values(delayed_walk(&view), |item| {
        calls += 1;
        if calls == 2 {
            return Err(TraversalError::Execution("mapping"));
        }
        view.log(OwnResult(item.context));
        Ok(CollectedResult {
            view: &view,
            edge: item.context,
        })
    });
    let mut collect = Box::pin(values.collect_into_async::<Vec<_>>());
    let mut cx = Context::from_waker(Waker::noop());
    for _ in 0..4 {
        assert!(collect.as_mut().poll(&mut cx).is_pending());
    }
    assert!(matches!(
        ready(collect),
        Err(TraversalError::Execution("mapping"))
    ));
    assert_eq!(calls, 2);
    let events = view.events();
    assert!(events.contains(&OwnResult(2)));
    assert!(events.contains(&DropResult(2)));
    assert_eq!(
        events
            .iter()
            .filter(|&&event| event == DropCursor(0))
            .count(),
        2
    );
}

#[test]
fn await_value_next_resumes_after_cancellation_without_prefetch() {
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering::Relaxed};

    let view = DelayedView::default();
    let advances = AtomicUsize::new(0);
    let dropped = AtomicBool::new(false);
    let calls = AtomicUsize::new(0);
    let suffix = String::from("project");
    let mut values = graph_query::await_values(
        ObservedWalk {
            walk: delayed_walk(&view),
            advances: &advances,
            dropped: &dropped,
            _pin: std::marker::PhantomPinned,
        },
        |item| {
            calls.fetch_add(1, Relaxed);
            let suffix = suffix.as_str();
            async move {
                let mut pending = true;
                std::future::poll_fn(|cx| {
                    if std::mem::take(&mut pending) {
                        cx.waker().wake_by_ref();
                        Poll::Pending
                    } else {
                        Poll::Ready(())
                    }
                })
                .await;
                Ok((item.context, suffix))
            }
        },
    );
    assert_eq!(advances.load(Relaxed), 0);
    assert_eq!(calls.load(Relaxed), 0);
    assert!(view.events().is_empty());

    let mut next = Box::pin(values.next());
    let mut cx = Context::from_waker(Waker::noop());
    for _ in 0..3 {
        assert!(next.as_mut().poll(&mut cx).is_pending());
    }
    assert_eq!(calls.load(Relaxed), 1);
    drop(next);
    assert_eq!(ready(values.next()), Ok(Some((2, "project"))));
    assert_eq!(calls.load(Relaxed), 1);
    assert_eq!(advances.load(Relaxed), 1);
    assert!(!dropped.load(Relaxed));
    drop(values);
    assert!(dropped.load(Relaxed));
    assert_eq!(view.events().last(), Some(&DropCursor(0)));
}

#[test]
fn await_value_collect_extends_a_queue_in_order_with_duplicates() {
    let view = DelayedView::default();
    let values = graph_query::await_values(delayed_walk(&view), |item| async move {
        Ok((item.position.id, item.context))
    });
    let collect = values.collect_into_async::<std::collections::VecDeque<_>>();
    assert!(view.events().is_empty());
    let mut collect = Box::pin(collect);
    let mut cx = Context::from_waker(Waker::noop());
    for _ in 0..4 {
        assert!(collect.as_mut().poll(&mut cx).is_pending());
    }
    assert_eq!(ready(collect).unwrap(), [(0, 2), (0, 2)]);
}

#[test]
fn async_select_discards_tentative_winner_on_upstream_error() {
    let view = DelayedView {
        fail_cursor_at: Some(1),
        ..DelayedView::default()
    };
    let mut walk = view
        .query()
        .async_nodes_by_id([0, 1])
        .async_detour(|view, parent| {
            let label = if parent.position.id == 0 {
                "follows"
            } else {
                "created"
            };
            graph_query::async_seed(view, parent)
                .async_edges(Outgoing, label)
                .limit_per_anchor(1)
                .async_target()
                .async_map_context(|_, ()| Box::new(42))
        })
        .async_select_by(|candidate, best| candidate.context.cmp(&best.context));
    expect_pending(walk.next());
    expect_pending(walk.next());
    assert_eq!(ready(walk.next()), Err(TraversalError::Execution("cursor")));
    assert!(ready(walk.next()).unwrap().is_none());
}

#[test]
fn zero_anchor_quota_never_pulls_sync_or_async_input() {
    let Fixture {
        graph,
        authors: [carol, _],
        ..
    } = fixture();
    use std::sync::atomic::{AtomicUsize, Ordering};
    let pulled = AtomicUsize::new(0);
    let ids = || {
        [carol].into_iter().inspect(|_| {
            pulled.fetch_add(1, Ordering::Relaxed);
        })
    };
    let mut sync = graph
        .query()
        .nodes_by_id(ids())
        .edges(Outgoing, &created)
        .limit_per_anchor(0);
    let view = SparseAsyncRead::new(&graph);
    let mut asynchronous = view
        .query()
        .async_nodes_by_id(ids())
        .async_edges(Outgoing, &created)
        .limit_per_anchor(0);
    for _ in 0..2 {
        assert!(sync.next().unwrap().is_none());
        assert!(ready(asynchronous.next()).unwrap().is_none());
        assert_eq!(pulled.load(Ordering::Relaxed), 0);
    }
}

#[test]
fn take_shares_one_quota_across_anchors_while_anchor_limit_resets() {
    let Fixture { graph, authors, projects: [p, q], .. } = fixture();
    let sync = || {
        graph.query().nodes_by_id(authors)
            .map_context(|position, ()| position.id)
            .edges(Outgoing, &created)
    };
    let view = SparseAsyncRead::new(&graph);
    let asynchronous = || {
        view.query().async_nodes_by_id(authors)
            .async_map_context(|position, ()| position.id)
            .async_edges(Outgoing, &created)
    };

    let per_anchor = sync().limit_per_anchor(1).target().collect().unwrap();
    assert_eq!(per_anchor.iter().map(|item| (item.position.id, item.context)).collect::<Vec<_>>(),
        [(p, authors[0]), (q, authors[1])]);
    assert_eq!(ready(asynchronous().limit_per_anchor(1).async_target().collect_async()).unwrap(), per_anchor);

    let total = sync().target().take(1).collect().unwrap();
    assert_eq!(total, per_anchor[..1]);
    assert_eq!(graph_query::take(sync().target(), 1).collect().unwrap(), total);
    assert_eq!(ready(asynchronous().async_target().async_take(1).collect_async()).unwrap(), total);
    assert_eq!(ready(graph_query::async_take(asynchronous().async_target(), 1).collect_async()).unwrap(), total);
}

#[test]
fn downstream_filter_does_not_refill_sync_or_async_anchor_quota() {
    let Fixture {
        graph,
        authors,
        projects: [p, q],
        ..
    } = fixture();
    // Carol's first project is rejected. Her later edge to Q must not replace it;
    // Eve's independent quota still permits Q.
    let sync: Vec<_> = graph
        .query()
        .nodes_by_id(authors)
        .edges(Outgoing, &created)
        .limit_per_anchor(1)
        .target()
        .filter_results(|project, ()| project.id != p)
        .collect()
        .unwrap();
    let view = SparseAsyncRead::new(&graph);
    let asynchronous = ready(
        view.query()
            .async_nodes_by_id(authors)
            .async_edges(Outgoing, &created)
            .limit_per_anchor(1)
            .async_target()
            .async_filter_results(|project, ()| project.id != p)
            .collect_async(),
    )
    .unwrap();
    assert_eq!(sync.len(), 1);
    assert_eq!(sync[0].position.id, q);
    assert_eq!(asynchronous, sync);
}

#[test]
fn async_anchor_resumes_second_cursor_read_without_resetting_quota() {
    let view = DelayedView {
        pause_second_read: true,
        ..DelayedView::default()
    };
    let mut walk = view
        .query()
        .async_nodes_by_id([1])
        .async_edges(Outgoing, "created")
        .limit_per_anchor(2);
    expect_pending(walk.next()); // open
    assert_eq!(ready(walk.next()).unwrap().unwrap().position.id, 1);
    let after_first = view.events().len();
    expect_pending(walk.next()); // read edge 2, then discard only this next
    assert_eq!(&view.events()[after_first..], [StartRead(2), PollRead(2)]);
    assert_eq!(ready(walk.next()).unwrap().unwrap().position.id, 2);
    assert!(ready(walk.next()).unwrap().is_none());
    assert_eq!(
        &view.events()[after_first..],
        [
            StartRead(2),
            PollRead(2),
            PollRead(2),
            Next(1),
            DropCursor(1)
        ]
    );
}

struct CollectedResult<'a> {
    view: &'a DelayedView,
    edge: u8,
}

impl Drop for CollectedResult<'_> {
    fn drop(&mut self) {
        self.view.log(DropResult(self.edge));
    }
}

#[test]
fn dropping_pending_collect_async_releases_cursor_and_partial_result() {
    let view = DelayedView {
        pause_second_read: true,
        ..DelayedView::default()
    };
    let walk = view
        .query()
        .async_nodes_by_id([1])
        .async_edges(Outgoing, "created")
        .async_map_context(|position, ()| {
            view.log(OwnResult(position.id));
            CollectedResult {
                view: &view,
                edge: position.id,
            }
        });
    let mut cx = Context::from_waker(Waker::noop());
    let mut collect = Box::pin(walk.collect_async());
    assert!(collect.as_mut().poll(&mut cx).is_pending()); // open
    assert!(collect.as_mut().poll(&mut cx).is_pending()); // accumulate edge 1, then start reading edge 2
    let before_drop = view.events();
    assert!(before_drop.ends_with(&[OwnResult(1), StartRead(2), PollRead(2)]));
    assert!(!before_drop.contains(&DropResult(1)));
    assert!(!before_drop.contains(&DropCursor(1)));
    drop(collect);
    let after_drop = view.events();
    let released = &after_drop[before_drop.len()..];
    assert_eq!(released.len(), 2);
    assert!(released.contains(&DropResult(1)));
    assert!(released.contains(&DropCursor(1)));
}

#[test]
fn creating_a_walk_iterator_does_not_pull_input() {
    let Fixture { graph, people, .. } = fixture();
    let pulled = std::cell::Cell::new(0);
    let walk = graph.query().nodes_by_id(people.into_iter().inspect(|_| {
        pulled.set(pulled.get() + 1);
    }));
    let iter = walk.into_iter();
    assert_eq!(pulled.get(), 0);
    drop(iter);
    assert_eq!(pulled.get(), 0);
}

#[test]
fn walk_iterator_yields_first_error_once_and_releases_upstream() {
    struct FallibleWalk<'a> {
        terminal: Result<Option<graph_query::Traverser<u8>>, &'static str>,
        pulls: &'a std::cell::Cell<usize>,
        dropped: &'a std::cell::Cell<bool>,
    }
    impl Traversal for FallibleWalk<'_> {
        type Position = u8;
        type Context = ();
        type Error = &'static str;

        fn next(&mut self) -> Result<Option<graph_query::Traverser<u8>>, Self::Error> {
            let previous_pulls = self.pulls.get();
            self.pulls.set(previous_pulls + 1);
            match previous_pulls {
                0 => Ok(Some(graph_query::Traverser {
                    position: 7,
                    context: (),
                })),
                1 => self.terminal.clone(),
                _ => panic!("upstream was polled after termination"),
            }
        }
    }
    impl Drop for FallibleWalk<'_> {
        fn drop(&mut self) {
            self.dropped.set(true);
        }
    }

    for mapping_fails in [false, true] {
        let pulls = std::cell::Cell::new(0);
        let calls = std::cell::Cell::new(0);
        let dropped = std::cell::Cell::new(false);
        let mut values = graph_query::try_values(
            FallibleWalk {
                terminal: Err("upstream"),
                pulls: &pulls,
                dropped: &dropped,
            },
            |item| {
                calls.set(calls.get() + 1);
                if mapping_fails {
                    Err("mapping")
                } else {
                    Ok(item.position)
                }
            },
        );
        assert_eq!((pulls.get(), calls.get()), (0, 0));
        if mapping_fails {
            assert_eq!(values.next(), Some(Err("mapping")));
        } else {
            assert_eq!(values.next(), Some(Ok(7)));
            assert_eq!(pulls.get(), 1);
            assert_eq!(values.next(), Some(Err("upstream")));
        }
        assert!(dropped.get());
        assert_eq!(values.next(), None);
        assert_eq!(values.next(), None);
        assert_eq!(calls.get(), 1);
        assert_eq!(pulls.get(), if mapping_fails { 1 } else { 2 });
    }

    for terminal in [Err("first error"), Ok(None)] {
        let pulls = std::cell::Cell::new(0);
        let dropped = std::cell::Cell::new(false);
        let mut iter = graph_query::traversal_iter(FallibleWalk {
            terminal: terminal.clone(),
            pulls: &pulls,
            dropped: &dropped,
        });
        assert_eq!(iter.next().unwrap().unwrap().position, 7);
        assert_eq!(pulls.get(), 1);
        assert!(!dropped.get());
        assert_eq!(iter.next(), terminal.err().map(Err));
        assert!(dropped.get());
        assert_eq!(iter.next(), None);
        assert_eq!(iter.next(), None);
        assert_eq!(pulls.get(), 2);
    }
}

#[derive(Default)]
struct SyncEdgeChecks(std::cell::RefCell<Vec<u8>>);

impl GraphBase for SyncEdgeChecks {
    type NodeId = u8;
    type EdgeId = u8;
}

impl graph_core::EdgeEndpoints for SyncEdgeChecks {
    fn endpoints(&self, id: u8) -> Option<(u8, u8)> {
        self.0.borrow_mut().push(id);
        Some((10, 20))
    }
}

#[test]
fn sync_edge_id_source_construction_does_not_check_or_pull() {
    let view = SyncEdgeChecks::default();
    let ids = std::iter::from_fn(|| -> Option<u8> { panic!("construction pulled an ID") });
    let walk = view.query().edges_by_id(ids);
    assert!(view.0.borrow().is_empty());
    drop(walk);
    assert!(view.0.borrow().is_empty());
}

fn explicit_edge_fixture() -> (
    SparseGraph<(), ()>,
    [SparseNodeId; 2],
    [graph_storage::SparseEdgeId; 4],
) {
    let mut graph = SparseGraph::new();
    let from = graph.insert_node(()).unwrap();
    let to = graph.insert_node(()).unwrap();
    let stale = graph.insert_edge(to, from, ()).unwrap();
    graph.remove_edge(stale).unwrap();
    let first = graph.insert_edge(from, to, ()).unwrap();
    let second = graph.insert_edge(from, to, ()).unwrap();
    let loop_edge = graph.insert_edge(to, to, ()).unwrap();
    (graph, [from, to], [stale, first, second, loop_edge])
}

#[test]
fn sync_edge_id_source_skips_stale_ids_preserves_identity_and_moves() {
    let (graph, [from, to], [stale, first, second, loop_edge]) = explicit_edge_fixture();
    let q = graph.query();
    let ids = [stale, second, loop_edge, first, stale, second];
    let found: Vec<_> = q
        .edges_by_id(ids)
        .values(|item| item.position.id)
        .collect::<Result<_, _>>()
        .unwrap();
    assert_eq!(found, [second, loop_edge, first, second]);
    let sources: Vec<_> = q
        .edges_by_id(ids)
        .source()
        .values(|item| item.position.id)
        .collect::<Result<_, _>>()
        .unwrap();
    assert_eq!(sources, [from, to, from, from]);
    let targets: Vec<_> = q
        .edges_by_id(ids)
        .target()
        .values(|item| item.position.id)
        .collect::<Result<_, _>>()
        .unwrap();
    assert_eq!(targets, [to, to, to, to]);

    let view = SyncEdgeChecks::default();
    let mut walk = view.query().edges_by_id([7]).target();
    assert!(view.0.borrow().is_empty());
    assert_eq!(walk.next().unwrap().unwrap().position.id, 20);
    assert_eq!(*view.0.borrow(), [7, 7]);
    assert!(walk.next().unwrap().is_none());
    assert!(walk.next().unwrap().is_none());
    assert_eq!(*view.0.borrow(), [7, 7]);
}

#[derive(Debug, PartialEq, Eq, Clone, Copy)]
enum EdgeCheckEvent {
    Start(u8),
    Poll(u8),
    DropCheck(u8),
    Pull(u8),
    DropInput,
}

#[derive(Default)]
struct AsyncEdgeChecks {
    events: Mutex<Vec<EdgeCheckEvent>>,
    pause: bool,
}

impl AsyncEdgeChecks {
    fn log(&self, event: EdgeCheckEvent) {
        self.events.lock().unwrap().push(event);
    }
}

impl GraphBase for AsyncEdgeChecks {
    type NodeId = u8;
    type EdgeId = u8;
}

struct EdgeCheckGuard<'a>(&'a AsyncEdgeChecks, EdgeCheckEvent);

impl Drop for EdgeCheckGuard<'_> {
    fn drop(&mut self) {
        self.0.log(self.1);
    }
}

impl AsyncEdgeEndpoints for AsyncEdgeChecks {
    type Error = &'static str;

    fn endpoints(
        &self,
        id: u8,
    ) -> impl Future<Output = Result<Option<(u8, u8)>, Self::Error>> + Send {
        use EdgeCheckEvent::*;
        self.log(Start(id));
        let check = EdgeCheckGuard(self, DropCheck(id));
        let mut pause = self.pause;
        std::future::poll_fn(move |cx| {
            let check = &check;
            check.0.log(Poll(id));
            if std::mem::take(&mut pause) {
                cx.waker().wake_by_ref();
                return std::task::Poll::Pending;
            }
            std::task::Poll::Ready(match id {
                0 => Ok(None),
                2 => Err("endpoint check"),
                _ => Ok(Some((10, 20))),
            })
        })
    }
}

#[test]
fn async_edge_id_source_construction_does_not_check_or_pull() {
    let view = AsyncEdgeChecks::default();
    let ids = std::iter::from_fn(|| -> Option<u8> { panic!("construction pulled an ID") });
    let walk = view.query().async_edges_by_id(ids);
    assert!(view.events.lock().unwrap().is_empty());
    drop(walk);
    assert!(view.events.lock().unwrap().is_empty());
}

impl AsyncEdgeChecks {
    fn input<const N: usize>(&self, ids: [u8; N]) -> impl Iterator<Item = u8> + Send + '_ {
        use EdgeCheckEvent::*;
        let input = EdgeCheckGuard(self, DropInput);
        ids.into_iter().inspect(move |&id| {
            let input = &input;
            input.0.log(Pull(id));
        })
    }
}

#[test]
fn async_edge_id_source_resumes_checks_skips_missing_and_cleans_up_first_error() {
    use EdgeCheckEvent::*;
    let view = AsyncEdgeChecks {
        pause: true,
        ..Default::default()
    };
    let mut walk = view.query().async_edges_by_id(view.input([0, 1, 2, 3]));
    expect_pending(walk.next());
    assert_eq!(*view.events.lock().unwrap(), [Pull(0), Start(0), Poll(0)]);

    expect_pending(walk.next());
    assert_eq!(
        *view.events.lock().unwrap(),
        [
            Pull(0),
            Start(0),
            Poll(0),
            Poll(0),
            DropCheck(0),
            Pull(1),
            Start(1),
            Poll(1)
        ]
    );
    assert_eq!(ready(walk.next()).unwrap().unwrap().position.id, 1);
    expect_pending(walk.next());
    assert!(matches!(
        ready(walk.next()),
        Err(TraversalError::Execution("endpoint check"))
    ));
    assert_eq!(
        *view.events.lock().unwrap(),
        [
            Pull(0),
            Start(0),
            Poll(0),
            Poll(0),
            DropCheck(0),
            Pull(1),
            Start(1),
            Poll(1),
            Poll(1),
            DropCheck(1),
            Pull(2),
            Start(2),
            Poll(2),
            Poll(2),
            DropCheck(2),
            DropInput,
        ]
    );
    assert!(ready(walk.next()).unwrap().is_none());
    assert!(ready(walk.next()).unwrap().is_none());
}

#[test]
fn async_edge_id_source_drop_releases_the_pending_check_and_input() {
    use EdgeCheckEvent::*;
    let view = AsyncEdgeChecks {
        pause: true,
        ..Default::default()
    };
    let mut walk = view.query().async_edges_by_id(view.input([1, 3]));
    expect_pending(walk.next());
    assert_eq!(*view.events.lock().unwrap(), [Pull(1), Start(1), Poll(1)]);
    drop(walk);
    let events = view.events.lock().unwrap();
    assert_eq!(events.len(), 5);
    assert!(events[3..].contains(&DropCheck(1)));
    assert!(events[3..].contains(&DropInput));
}

#[test]
fn async_edge_id_source_releases_checks_before_moving_and_releases_exhausted_input() {
    use EdgeCheckEvent::*;
    let view = AsyncEdgeChecks::default();
    let mut walk = view
        .query()
        .async_edges_by_id(view.input([1]))
        .async_source();
    assert!(view.events.lock().unwrap().is_empty());
    assert_eq!(ready(walk.next()).unwrap().unwrap().position.id, 10);
    let checks = [
        Pull(1),
        Start(1),
        Poll(1),
        DropCheck(1),
        Start(1),
        Poll(1),
        DropCheck(1),
    ];
    assert_eq!(*view.events.lock().unwrap(), checks);
    assert!(ready(walk.next()).unwrap().is_none());
    assert!(ready(walk.next()).unwrap().is_none());
    let events = view.events.lock().unwrap();
    assert_eq!(&events[..checks.len()], &checks);
    assert_eq!(&events[checks.len()..], &[DropInput]);
}

#[test]
fn async_edge_id_source_skips_stale_ids_preserves_identity_and_moves() {
    let (graph, [from, to], [stale, first, second, loop_edge]) = explicit_edge_fixture();
    let view = SparseAsyncRead::new(&graph);
    let q = view.query();
    let ids = [stale, second, loop_edge, first, stale, second];
    let found: Vec<_> = ready(
        q.async_edges_by_id(ids)
            .async_values(|item| item.position.id)
            .collect_into_async(),
    )
    .unwrap();
    assert_eq!(found, [second, loop_edge, first, second]);
    let sources: Vec<_> = ready(
        q.async_edges_by_id(ids)
            .async_source()
            .async_values(|item| item.position.id)
            .collect_into_async(),
    )
    .unwrap();
    assert_eq!(sources, [from, to, from, from]);
    let targets: Vec<_> = ready(
        q.async_edges_by_id(ids)
            .async_target()
            .async_values(|item| item.position.id)
            .collect_into_async(),
    )
    .unwrap();
    assert_eq!(targets, [to, to, to, to]);
}

#[test]
fn explicit_node_source_is_lazy_and_keeps_duplicates() {
    let mut graph = SparseGraph::<(), ()>::new();
    let live = graph.insert_node(()).unwrap();
    let stale = graph.insert_node(()).unwrap();
    graph.remove_node(stale).unwrap();
    let pulled = std::cell::Cell::new(0);
    let mut walk = graph
        .query()
        .nodes_by_id([stale, live, live].into_iter().inspect(|_| {
            pulled.set(pulled.get() + 1);
        }));
    assert_eq!(pulled.get(), 0);
    assert_eq!(walk.next().unwrap().unwrap().position.id, live);
    assert_eq!(pulled.get(), 2);
    assert_eq!(walk.next().unwrap().unwrap().position.id, live);
    assert!(walk.next().unwrap().is_none());
    assert!(walk.next().unwrap().is_none());
}
