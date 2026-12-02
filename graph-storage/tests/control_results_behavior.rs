use graph_core::{AsyncNodeAccess, GraphBase, GraphInsert, NodeRef};
use graph_query::{
    async_control_results, control_results, AsyncTraversal, AsyncTraversalExt, NodePosition,
    ResultControl, Traversal, TraversalView, Traverser,
};
use graph_storage::{SparseAsyncRead, SparseGraph};
use std::future::Future;
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
use std::task::{Context, Poll, Waker};

type Item<P> = Traverser<P, OwnedContext>;
type Step<P> = Result<Option<Item<P>>, &'static str>;

#[derive(Debug, PartialEq, Eq)]
struct OwnedContext(String);

#[derive(Default)]
struct SourceStats {
    pulls: AtomicUsize,
    drops: AtomicUsize,
}

struct Source<'g, G, P> {
    view: &'g G,
    items: std::vec::IntoIter<Result<Item<P>, &'static str>>,
    stats: &'g SourceStats,
    pause_after: Option<usize>,
}

impl<'g, G, P> Source<'g, G, P> {
    fn new(view: &'g G, stats: &'g SourceStats, items: Vec<Result<Item<P>, &'static str>>) -> Self {
        Self {
            view,
            items: items.into_iter(),
            stats,
            pause_after: None,
        }
    }

    fn pull(&mut self) -> Step<P> {
        self.stats.pulls.fetch_add(1, Relaxed);
        self.items.next().transpose()
    }
}

impl<G, P> Drop for Source<'_, G, P> {
    fn drop(&mut self) {
        self.stats.drops.fetch_add(1, Relaxed);
    }
}

impl<'g, G: GraphBase + 'g, P> TraversalView<'g> for Source<'g, G, P> {
    type Graph = G;

    fn view(&self) -> &'g G {
        self.view
    }
}

impl<G, P> Traversal for Source<'_, G, P> {
    type Position = P;
    type Context = OwnedContext;
    type Error = &'static str;

    fn next(&mut self) -> Step<P> {
        self.pull()
    }
}

impl<G: Sync, P: Send> AsyncTraversal for Source<'_, G, P> {
    type Position = P;
    type Context = OwnedContext;
    type Error = &'static str;

    async fn next(&mut self) -> Step<P> {
        std::future::poll_fn(|cx| {
            if self.pause_after == Some(self.stats.pulls.load(Relaxed)) {
                self.pause_after = None;
                cx.waker().wake_by_ref();
                Poll::Pending
            } else {
                Poll::Ready(self.pull())
            }
        })
        .await
    }
}

fn ready<F: Future>(future: F) -> F::Output {
    let mut future = std::pin::pin!(future);
    let Poll::Ready(output) = future
        .as_mut()
        .poll(&mut Context::from_waker(Waker::noop()))
    else {
        panic!("expected immediate completion");
    };
    output
}

fn item<P>(position: P, context: &str) -> Item<P> {
    Traverser {
        position,
        context: OwnedContext(context.into()),
    }
}

// Public seam: await_control_results and the resulting TraversalView / AsyncTraversal.
#[test]
fn await_control_construction_keeps_the_view_without_pulling_or_deciding() {
    let graph = SparseGraph::<i32, ()>::new();
    let view = SparseAsyncRead::new(&graph);
    let stats = SourceStats::default();
    let query = Source::<_, u32>::new(&view, &stats, vec![])
        .await_control_results(|_, _, _| async { panic!("decided before next") });

    assert!(std::ptr::eq(query.view(), &view));
    assert_eq!(stats.pulls.load(Relaxed), 0);
    assert_eq!(stats.drops.load(Relaxed), 0);
    drop(query);
    assert_eq!(stats.drops.load(Relaxed), 1);
}

// Public seam: control_results and the resulting TraversalView / Traversal.
#[test]
fn sync_control_construction_keeps_the_view_without_pulling_or_deciding() {
    let graph = SparseGraph::<i32, ()>::new();
    let stats = SourceStats::default();
    let query = control_results(Source::<_, u32>::new(&graph, &stats, vec![]), |_, _| {
        panic!("decided before next")
    });

    assert!(std::ptr::eq(query.view(), &graph));
    assert_eq!(stats.pulls.load(Relaxed), 0);
    assert_eq!(stats.drops.load(Relaxed), 0);
    drop(query);
    assert_eq!(stats.drops.load(Relaxed), 1);
}

// Public seam: async_control_results and the resulting TraversalView / AsyncTraversal.
#[test]
fn async_control_construction_keeps_the_view_without_pulling_or_deciding() {
    let graph = SparseGraph::<i32, ()>::new();
    let view = SparseAsyncRead::new(&graph);
    let stats = SourceStats::default();
    let query = async_control_results(Source::<_, u32>::new(&view, &stats, vec![]), |_, _| {
        panic!("decided before next")
    });

    assert!(std::ptr::eq(query.view(), &view));
    assert_eq!(stats.pulls.load(Relaxed), 0);
    assert_eq!(stats.drops.load(Relaxed), 0);
    drop(query);
    assert_eq!(stats.drops.load(Relaxed), 1);
}

fn decide_in_place(position: &u32, context: &mut OwnedContext) -> ResultControl {
    context.0.push('!');
    match position {
        1 => ResultControl::Skip,
        2 => ResultControl::Keep,
        3 => ResultControl::Stop,
        _ => ResultControl::KeepAndStop,
    }
}

fn check_terminal_cases(
    mut run: impl FnMut(Vec<Result<Item<u32>, &'static str>>, Step<u32>, usize),
) {
    run(vec![Ok(item(3, "stop")), Err("too far")], Ok(None), 3);
    run(
        vec![Ok(item(4, "last")), Err("too far")],
        Ok(Some(item(4, "last!"))),
        3,
    );
    run(
        vec![Err("upstream"), Ok(item(2, "too far"))],
        Err("upstream"),
        3,
    );
    run(vec![], Ok(None), 3);
}

fn check_control_progress(
    mut next: impl FnMut() -> Step<u32>,
    stats: &SourceStats,
    terminal: Step<u32>,
    pulls: usize,
) {
    assert_eq!(next(), Ok(Some(item(2, "keep!"))));
    assert_eq!(stats.pulls.load(Relaxed), 2);
    assert_eq!(stats.drops.load(Relaxed), 0);
    assert_eq!(next(), terminal);
    assert_eq!(stats.drops.load(Relaxed), 1);
    assert_eq!(next(), Ok(None));
    assert_eq!(next(), Ok(None));
    assert_eq!(stats.pulls.load(Relaxed), pulls);
}

#[test]
fn sync_control_mutates_context_and_releases_at_the_first_terminal_result() {
    let graph = SparseGraph::<i32, ()>::new();
    check_terminal_cases(|tail, terminal, pulls| {
        let stats = SourceStats::default();
        let mut inputs = vec![Ok(item(1, "skip")), Ok(item(2, "keep"))];
        inputs.extend(tail);
        let mut query = control_results(Source::new(&graph, &stats, inputs), decide_in_place);
        check_control_progress(|| Traversal::next(&mut query), &stats, terminal, pulls);
    });
}

#[test]
fn async_control_mutates_context_and_releases_at_the_first_terminal_result() {
    let graph = SparseGraph::<i32, ()>::new();
    check_terminal_cases(|tail, terminal, pulls| {
        let stats = SourceStats::default();
        let mut inputs = vec![Ok(item(1, "skip")), Ok(item(2, "keep"))];
        inputs.extend(tail);
        let mut query = async_control_results(Source::new(&graph, &stats, inputs), decide_in_place);
        check_control_progress(
            || ready(AsyncTraversal::next(&mut query)),
            &stats,
            terminal,
            pulls,
        );
    });
}

#[test]
fn async_control_resumes_upstream_pending_without_repeating_the_skipped_decision() {
    let graph = SparseGraph::<i32, ()>::new();
    let stats = SourceStats::default();
    let mut source = Source::new(
        &graph,
        &stats,
        vec![Ok(item(1, "skip")), Ok(item(4, "last")), Err("too far")],
    );
    source.pause_after = Some(1);
    let decisions = std::sync::Mutex::new(Vec::new());
    let mut query = async_control_results(source, |position, context| {
        decisions.lock().unwrap().push(*position);
        decide_in_place(position, context)
    });

    {
        let mut next = std::pin::pin!(AsyncTraversal::next(&mut query));
        assert!(next
            .as_mut()
            .poll(&mut Context::from_waker(Waker::noop()))
            .is_pending());
    }
    assert_eq!(*decisions.lock().unwrap(), [1]);
    assert_eq!(stats.pulls.load(Relaxed), 1);
    assert_eq!(stats.drops.load(Relaxed), 0);
    assert_eq!(
        ready(AsyncTraversal::next(&mut query)),
        Ok(Some(item(4, "last!")))
    );
    assert_eq!(stats.drops.load(Relaxed), 1);
    assert_eq!(ready(AsyncTraversal::next(&mut query)), Ok(None));
    assert_eq!(stats.pulls.load(Relaxed), 2);
    assert_eq!(*decisions.lock().unwrap(), [1, 4]);
}

struct DropCount<'a>(&'a AtomicUsize);

impl Drop for DropCount<'_> {
    fn drop(&mut self) {
        self.0.fetch_add(1, Relaxed);
    }
}

#[test]
fn await_control_resumes_the_same_decision_and_releases_on_stop_or_drop() {
    for abandon in [false, true] {
        let mut graph = SparseGraph::<i32, ()>::new();
        let id = graph.insert_node(17).unwrap();
        let view = SparseAsyncRead::new(&graph);
        let position = NodePosition { id };
        let stats = SourceStats::default();
        let calls = AtomicUsize::new(0);
        let future_drops = AtomicUsize::new(0);
        let callback_drops = AtomicUsize::new(0);
        let callback_guard = DropCount(&callback_drops);
        let expected_view = &view;
        let calls_ref = &calls;
        let future_drops_ref = &future_drops;
        let mut query = Source::new(
            &view,
            &stats,
            vec![Ok(item(position, "weight=")), Err("must not pull")],
        )
        .await_control_results(move |view, pos, mut context| {
            assert!(std::ptr::eq(view, expected_view));
            let id = pos.id;
            calls_ref.fetch_add(1, Relaxed);
            let guard = DropCount(future_drops_ref);
            let _ = &callback_guard;
            async move {
                let _guard = guard;
                let mut first_poll = true;
                std::future::poll_fn(|cx| {
                    if std::mem::take(&mut first_poll) {
                        cx.waker().wake_by_ref();
                        Poll::Pending
                    } else {
                        Poll::Ready(())
                    }
                })
                .await;
                let node = view.node(id).await.unwrap().ok_or("missing node")?;
                context.0.push_str(&node.weight().to_string());
                Ok((ResultControl::KeepAndStop, context))
            }
        });

        {
            let mut next = std::pin::pin!(query.next());
            assert!(next
                .as_mut()
                .poll(&mut Context::from_waker(Waker::noop()))
                .is_pending());
        }
        assert_eq!(calls.load(Relaxed), 1);
        assert_eq!(stats.pulls.load(Relaxed), 1);
        assert_eq!(stats.drops.load(Relaxed), 0);
        assert_eq!(future_drops.load(Relaxed), 0);
        if !abandon {
            assert_eq!(ready(query.next()), Ok(Some(item(position, "weight=17"))));
            assert_eq!(stats.drops.load(Relaxed), 1);
            assert_eq!(future_drops.load(Relaxed), 1);
            assert_eq!(callback_drops.load(Relaxed), 1);
            assert_eq!(ready(query.next()), Ok(None));
        }
        drop(query);
        assert_eq!(calls.load(Relaxed), 1);
        assert_eq!(stats.pulls.load(Relaxed), 1);
        assert_eq!(stats.drops.load(Relaxed), 1);
        assert_eq!(future_drops.load(Relaxed), 1);
        assert_eq!(callback_drops.load(Relaxed), 1);
    }
}

#[test]
fn await_control_skips_keeps_and_stops_without_reading_past_stop() {
    let graph = SparseGraph::<i32, ()>::new();
    let stats = SourceStats::default();
    let mut query = Source::new(
        &graph,
        &stats,
        vec![
            Ok(item(1, "skip")),
            Ok(item(2, "keep")),
            Ok(item(3, "stop")),
            Err("too far"),
        ],
    )
    .await_control_results(|_, position, mut context| {
        let action = match position {
            1 => ResultControl::Skip,
            2 => ResultControl::Keep,
            _ => ResultControl::Stop,
        };
        async move {
            context.0.push('!');
            Ok((action, context))
        }
    });
    assert_eq!(ready(query.next()), Ok(Some(item(2, "keep!"))));
    assert_eq!(stats.pulls.load(Relaxed), 2);
    assert_eq!(stats.drops.load(Relaxed), 0);
    assert_eq!(ready(query.next()), Ok(None));
    assert_eq!(stats.drops.load(Relaxed), 1);
    assert_eq!(ready(query.next()), Ok(None));
    assert_eq!(stats.pulls.load(Relaxed), 3);
}

#[test]
fn await_control_releases_and_reports_only_the_first_error() {
    for (input, expected, expected_calls) in [
        (Err("upstream"), "upstream", 0),
        (Ok(item(1, "input")), "decision", 1),
    ] {
        let graph = SparseGraph::<i32, ()>::new();
        let stats = SourceStats::default();
        let calls = AtomicUsize::new(0);
        let mut query = Source::new(&graph, &stats, vec![input, Err("too far")])
            .await_control_results(|_, _, _| {
                calls.fetch_add(1, Relaxed);
                async { Err("decision") }
            });
        assert_eq!(ready(query.next()), Err(expected));
        assert_eq!(stats.drops.load(Relaxed), 1);
        assert_eq!(ready(query.next()), Ok(None));
        assert_eq!(stats.pulls.load(Relaxed), 1);
        assert_eq!(calls.load(Relaxed), expected_calls);
    }
}

// Public seam: AsyncTraversalExt::await_fold on a fixed TraversalView.
#[test]
fn await_fold_reads_nodes_and_consumes_complete_items_in_order() {
    struct Accumulator(String);

    let mut graph = SparseGraph::<i32, ()>::new();
    let first = graph.insert_node(17).unwrap();
    let second = graph.insert_node(23).unwrap();
    let view = SparseAsyncRead::new(&graph);
    let expected_view = &view;
    let stats = SourceStats::default();
    let prefix = String::from("seen:");
    let separator = String::from("=");
    let separator = separator.as_str();
    let fold = Source::new(
        &view,
        &stats,
        vec![
            Ok(item(NodePosition { id: second }, "second")),
            Ok(item(NodePosition { id: first }, "first")),
        ],
    )
    .await_fold(Accumulator(prefix), move |view, mut acc, item| async move {
        assert!(std::ptr::eq(view, expected_view));
        let node = view
            .node(item.position.id)
            .await
            .unwrap()
            .ok_or("missing node")?;
        acc.0
            .push_str(&format!(" {}{separator}{}", item.context.0, node.weight()));
        Ok(acc)
    });

    assert_eq!(stats.pulls.load(Relaxed), 0);
    assert_eq!(ready(fold).unwrap().0, "seen: second=23 first=17");
    assert_eq!(stats.pulls.load(Relaxed), 3);
    assert_eq!(stats.drops.load(Relaxed), 1);
}

#[test]
fn await_fold_returns_the_initial_value_on_empty_input() {
    let graph = SparseGraph::<i32, ()>::new();
    let stats = SourceStats::default();
    let fold = Source::<_, u32>::new(&graph, &stats, vec![])
        .await_fold(OwnedContext("initial".into()), |_, _, _| async {
            panic!("empty input must not call fold")
        });

    assert_eq!(ready(fold), Ok(OwnedContext("initial".into())));
    assert_eq!(stats.pulls.load(Relaxed), 1);
    assert_eq!(stats.drops.load(Relaxed), 1);
}

#[test]
fn await_fold_releases_partial_accumulation_and_stops_at_the_first_error() {
    for (second, expected, expected_calls) in [
        (Err("upstream"), "upstream", vec![1]),
        (Ok(item(2, "fail")), "callback", vec![1, 2]),
    ] {
        let graph = SparseGraph::<i32, ()>::new();
        let stats = SourceStats::default();
        let calls = std::sync::Mutex::new(Vec::new());
        let drops = AtomicUsize::new(0);
        let fold = Source::new(
            &graph,
            &stats,
            vec![Ok(item(1, "ok")), second, Ok(item(3, "too far"))],
        )
        .await_fold(DropCount(&drops), |_, acc, item| {
            calls.lock().unwrap().push(item.position);
            async move {
                if item.position == 2 {
                    Err("callback")
                } else {
                    Ok(acc)
                }
            }
        });
        let mut fold = std::pin::pin!(fold);
        assert!(matches!(
            fold.as_mut().poll(&mut Context::from_waker(Waker::noop())),
            Poll::Ready(Err(error)) if error == expected
        ));
        assert_eq!(*calls.lock().unwrap(), expected_calls);
        assert_eq!(stats.pulls.load(Relaxed), 2);
        assert_eq!(stats.drops.load(Relaxed), 1);
        assert_eq!(drops.load(Relaxed), 1);
    }
}

#[test]
fn dropping_pending_await_fold_releases_query_accumulator_and_operation() {
    let graph = SparseGraph::<i32, ()>::new();
    let stats = SourceStats::default();
    let calls = std::sync::Mutex::new(Vec::new());
    let accumulator_drops = AtomicUsize::new(0);
    let operation_drops = AtomicUsize::new(0);
    {
        let fold = Source::new(
            &graph,
            &stats,
            vec![
                Ok(item(1, "ready")),
                Ok(item(2, "pending")),
                Ok(item(3, "too far")),
            ],
        )
        .await_fold(
            (Vec::new(), DropCount(&accumulator_drops)),
            |_, mut acc, item| {
                calls.lock().unwrap().push(item.position);
                let operation_drops = &operation_drops;
                async move {
                    if item.position == 2 {
                        assert_eq!(acc.0, [1]);
                        let _operation = DropCount(operation_drops);
                        std::future::pending::<()>().await;
                    }
                    acc.0.push(item.position);
                    Ok(acc)
                }
            },
        );
        let mut fold = std::pin::pin!(fold);
        assert!(fold
            .as_mut()
            .poll(&mut Context::from_waker(Waker::noop()))
            .is_pending());
        assert_eq!(stats.pulls.load(Relaxed), 2);
        assert_eq!(stats.drops.load(Relaxed), 0);
        assert_eq!(accumulator_drops.load(Relaxed), 0);
        assert_eq!(operation_drops.load(Relaxed), 0);
    }
    assert_eq!(*calls.lock().unwrap(), [1, 2]);
    assert_eq!(stats.pulls.load(Relaxed), 2);
    assert_eq!(stats.drops.load(Relaxed), 1);
    assert_eq!(accumulator_drops.load(Relaxed), 1);
    assert_eq!(operation_drops.load(Relaxed), 1);
}

// Public seam: AsyncTraversalExt::await_probe and the resulting AsyncTraversal.
#[test]
fn await_probe_resumes_the_same_inspection_and_delivers_the_original_item() {
    let mut graph = SparseGraph::<i32, ()>::new();
    let id = graph.insert_node(17).unwrap();
    let view = SparseAsyncRead::new(&graph);
    let expected_view = &view;
    let stats = SourceStats::default();
    let calls = AtomicUsize::new(0);
    let inspections = AtomicUsize::new(0);
    let future_drops = AtomicUsize::new(0);
    let original = item(NodePosition { id }, "original context");
    let context_allocation = original.context.0.as_ptr();
    let mut probe = Source::new(&view, &stats, vec![Ok(original), Err("next input")]).await_probe(
        |view, position, context| {
            assert!(std::ptr::eq(view, expected_view));
            assert_eq!(context.0, "original context");
            let id = position.id;
            calls.fetch_add(1, Relaxed);
            let guard = DropCount(&future_drops);
            let inspections = &inspections;
            async move {
                let _guard = guard;
                let mut first_poll = true;
                std::future::poll_fn(|cx| {
                    if std::mem::take(&mut first_poll) {
                        cx.waker().wake_by_ref();
                        Poll::Pending
                    } else {
                        Poll::Ready(())
                    }
                })
                .await;
                let node = view.node(id).await.unwrap().ok_or("missing node")?;
                assert_eq!(*node.weight(), 17);
                inspections.fetch_add(1, Relaxed);
                Ok(())
            }
        },
    );

    assert_eq!(stats.pulls.load(Relaxed), 0);
    assert_eq!(calls.load(Relaxed), 0);
    {
        let mut next = std::pin::pin!(probe.next());
        assert!(next
            .as_mut()
            .poll(&mut Context::from_waker(Waker::noop()))
            .is_pending());
    }
    assert_eq!(stats.pulls.load(Relaxed), 1);
    assert_eq!(calls.load(Relaxed), 1);
    assert_eq!(inspections.load(Relaxed), 0);
    assert_eq!(future_drops.load(Relaxed), 0);

    let output = ready(probe.next()).unwrap().unwrap();
    assert_eq!(output.position.id, id);
    assert_eq!(output.context.0, "original context");
    assert_eq!(output.context.0.as_ptr(), context_allocation);
    assert_eq!(stats.pulls.load(Relaxed), 1);
    assert_eq!(calls.load(Relaxed), 1);
    assert_eq!(inspections.load(Relaxed), 1);
    assert_eq!(future_drops.load(Relaxed), 1);
    assert_eq!(ready(probe.next()), Err("next input"));
}

#[test]
fn await_probe_releases_upstream_and_reports_only_the_first_error() {
    for (input, expected, expected_calls) in [
        (Err("upstream"), "upstream", 0),
        (Ok(item(1, "input")), "inspection", 1),
    ] {
        let graph = SparseGraph::<i32, ()>::new();
        let stats = SourceStats::default();
        let calls = AtomicUsize::new(0);
        let mut probe = Source::new(&graph, &stats, vec![input, Ok(item(2, "too far"))])
            .await_probe(|_, _, _| {
                calls.fetch_add(1, Relaxed);
                async { Err("inspection") }
            });
        assert_eq!(ready(probe.next()), Err(expected));
        assert_eq!(stats.drops.load(Relaxed), 1);
        assert_eq!(ready(probe.next()), Ok(None));
        assert_eq!(ready(probe.next()), Ok(None));
        assert_eq!(stats.pulls.load(Relaxed), 1);
        assert_eq!(calls.load(Relaxed), expected_calls);
    }
}

#[test]
fn dropping_await_probe_releases_the_pending_inspection_and_upstream() {
    let graph = SparseGraph::<i32, ()>::new();
    let stats = SourceStats::default();
    let future_drops = AtomicUsize::new(0);
    let callback_drops = AtomicUsize::new(0);
    let callback = DropCount(&callback_drops);
    let future_drops_ref = &future_drops;
    let mut probe = Source::new(
        &graph,
        &stats,
        vec![Ok(item(1, "first")), Ok(item(2, "too far"))],
    )
    .await_probe(move |_, _, _| {
        let _ = &callback;
        let guard = DropCount(future_drops_ref);
        async move {
            let _guard = guard;
            std::future::pending::<Result<(), &'static str>>().await
        }
    });
    {
        let mut next = std::pin::pin!(probe.next());
        assert!(next
            .as_mut()
            .poll(&mut Context::from_waker(Waker::noop()))
            .is_pending());
    }
    assert_eq!(stats.pulls.load(Relaxed), 1);
    assert_eq!(stats.drops.load(Relaxed), 0);
    assert_eq!(future_drops.load(Relaxed), 0);
    assert_eq!(callback_drops.load(Relaxed), 0);
    drop(probe);
    assert_eq!(stats.pulls.load(Relaxed), 1);
    assert_eq!(stats.drops.load(Relaxed), 1);
    assert_eq!(future_drops.load(Relaxed), 1);
    assert_eq!(callback_drops.load(Relaxed), 1);
}
