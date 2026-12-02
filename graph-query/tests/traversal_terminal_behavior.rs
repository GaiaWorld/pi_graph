use graph_core::GraphBase;
use graph_query::{
    count, count_async, AsyncTraversal, AsyncTraversalExt, CountError, Traversal, TraversalExt,
    TraversalView, Traverser,
};
use std::collections::VecDeque;
use std::future::{pending, Future};
use std::pin::Pin;
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
use std::sync::{Arc, Weak};
use std::task::{Context, Poll, Waker};

struct View;

impl GraphBase for View {
    type NodeId = usize;
    type EdgeId = usize;
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct Payload(String, Arc<()>);

fn payload(text: &str) -> Payload {
    Payload(text.into(), Arc::new(()))
}

type Item = Traverser<usize, Payload>;
type Next = Result<Option<Item>, &'static str>;

fn item(position: usize, text: &str) -> Next {
    Ok(Some(Traverser {
        position,
        context: payload(text),
    }))
}

#[derive(Default)]
struct Trace {
    pulls: AtomicUsize,
    drops: AtomicUsize,
    operation_drops: Arc<AtomicUsize>,
    resume: std::sync::atomic::AtomicBool,
}

struct Script {
    steps: VecDeque<Next>,
    suspend_after: Option<usize>,
    in_flight: Option<DropSignal>,
    trace: Arc<Trace>,
}

impl Script {
    fn new(steps: impl IntoIterator<Item = Next>) -> (Self, Arc<Trace>) {
        let trace = Arc::new(Trace::default());
        let query = Self {
            steps: steps.into_iter().collect(),
            suspend_after: None,
            in_flight: None,
            trace: Arc::clone(&trace),
        };
        (query, trace)
    }

    fn read(&mut self) -> Next {
        let result = self.steps.pop_front().unwrap_or(Ok(None));
        if !matches!(result, Ok(Some(_))) {
            self.steps.clear();
        }
        result
    }
}

impl TraversalView<'static> for Script {
    type Graph = View;

    fn view(&self) -> &'static View {
        &View
    }
}

impl Drop for Script {
    fn drop(&mut self) {
        self.trace.drops.fetch_add(1, Relaxed);
    }
}

impl Traversal for Script {
    type Position = usize;
    type Context = Payload;
    type Error = &'static str;

    fn next(&mut self) -> Next {
        self.trace.pulls.fetch_add(1, Relaxed);
        self.read()
    }
}

impl AsyncTraversal for Script {
    type Position = usize;
    type Context = Payload;
    type Error = &'static str;

    async fn next(&mut self) -> Next {
        if self.in_flight.is_none() {
            let previous_pulls = self.trace.pulls.fetch_add(1, Relaxed);
            if self.suspend_after == Some(previous_pulls) {
                self.in_flight = Some(DropSignal(Arc::clone(&self.trace.operation_drops)));
            }
        }
        if self.in_flight.is_some() {
            if !self.trace.resume.load(Relaxed) {
                return pending().await;
            }
            self.in_flight = None;
        }
        self.read()
    }
}

fn poll_once<T>(future: Pin<&mut impl Future<Output = T>>) -> Poll<T> {
    future.poll(&mut Context::from_waker(Waker::noop()))
}

fn ready<T>(future: impl Future<Output = T>) -> T {
    match poll_once(std::pin::pin!(future)) {
        Poll::Ready(value) => value,
        Poll::Pending => panic!("expected a ready result"),
    }
}

#[test]
fn walker_links_only_remaining_progress_and_preserves_first_async_error() {
    use graph_query::{async_walk, walk, AsyncWalker, TraversalError, Walker};
    struct SyncWalker(std::array::IntoIter<usize, 3>);
    impl Walker<View> for SyncWalker {
        fn next(&mut self, _: &View) -> Option<usize> {
            self.0.next()
        }
    }
    let view = View;
    let mut walker = SyncWalker([1, 2, 3].into_iter());
    assert_eq!(walker.next(&view), Some(1));
    let linked = walk(&view, walker);
    assert!(std::ptr::eq(linked.view(), &view));
    assert_eq!(
        linked
            .collect()
            .unwrap()
            .into_iter()
            .map(|item| item.position.id)
            .collect::<Vec<_>>(),
        [2, 3]
    );

    struct RemoteWalker(Script);
    impl TraversalView<'static> for RemoteWalker {
        type Graph = View;
        fn view(&self) -> &'static View {
            self.0.view()
        }
    }
    impl AsyncWalker for RemoteWalker {
        type NodeId = usize;
        type Error = &'static str;
        async fn next(&mut self) -> Result<Option<usize>, Self::Error> {
            Ok(AsyncTraversal::next(&mut self.0)
                .await?
                .map(|item| item.position))
        }
    }
    let (mut source, trace) = Script::new([item(9, "remote"), Err("lost lease")]);
    source.suspend_after = Some(0);
    let mut linked = async_walk(RemoteWalker(source));
    assert!(poll_once(std::pin::pin!(AsyncTraversal::next(&mut linked))).is_pending());
    trace.resume.store(true, Relaxed);
    assert_eq!(
        ready(AsyncTraversal::next(&mut linked))
            .unwrap()
            .unwrap()
            .position
            .id,
        9
    );
    assert!(matches!(
        ready(AsyncTraversal::next(&mut linked)),
        Err(TraversalError::Execution("lost lease"))
    ));
    assert!(ready(AsyncTraversal::next(&mut linked)).unwrap().is_none());
    assert_released(&trace, 2);
}

#[test]
fn boxed_async_preserves_pending_progress_and_releases_on_first_error() {
    let (mut source, trace) = Script::new([item(4, "ready"), Err("read failed")]);
    source.suspend_after = Some(0);
    let mut boxed = source.boxed_async();
    assert_eq!(trace.pulls.load(Relaxed), 0);
    assert!(poll_once(std::pin::pin!(AsyncTraversal::next(&mut boxed))).is_pending());
    trace.resume.store(true, Relaxed);
    assert_eq!(ready(AsyncTraversal::next(&mut boxed)), item(4, "ready"));
    assert_eq!(ready(AsyncTraversal::next(&mut boxed)), Err("read failed"));
    assert_eq!(ready(AsyncTraversal::next(&mut boxed)), Ok(None));
    assert_released(&trace, 2);
}

#[test]
fn boxed_recursion_branches_preserve_context_and_dedup_first_result() {
    use graph_query::{dedup_by, expand, flat_map, ExpandControl};
    let (source, _) = Script::new([item(1, "root"), item(2, "second root")]);
    let mut built = Vec::new();
    let expanded = expand(
        source,
        2,
        |view, parent| {
            built.push(parent.position);
            let steps = match parent.position {
                1 => vec![item(2, "hidden parent"), item(3, "sibling")],
                2 => vec![item(4, "descendant")],
                _ => panic!("pruned node must not open children"),
            };
            let (children, _) = Script::new(steps);
            assert!(std::ptr::eq(view, children.view()));
            children
        },
        |position, _, depth| ExpandControl::Continue {
            emit: !(*position == 2 && depth == 1),
            descend: *position == 1 || *position == 2,
        },
    );
    let branches = flat_map(expanded, |view, parent| {
        let (child, _) = Script::new([Ok(Some(parent))]);
        assert!(std::ptr::eq(view, child.view()));
        child.map_context(|position, original| format!("{position}:{}", original.0))
    });
    let boxed = dedup_by(branches, |position, _| *position).boxed();
    let output: Vec<_> = boxed
        .collect()
        .unwrap()
        .into_iter()
        .map(|item| (item.position, item.context))
        .collect();
    assert_eq!(
        output,
        [
            (1, "1:root".into()),
            (4, "4:descendant".into()),
            (3, "3:sibling".into()),
            (2, "2:second root".into())
        ]
    );
    assert_eq!(built, [1, 2, 2]);
}

#[test]
fn probe_observes_only_delivered_successes_and_releases_on_end_or_error() {
    let mut seen = Vec::new();
    let (query, trace) = Script::new([item(7, "first"), item(7, "first"), Err("must not read")]);
    let probed = query.probe(|position, context| seen.push((*position, context.0.clone())));
    assert_eq!(trace.pulls.load(Relaxed), 0);
    let output = probed.take(2).collect().unwrap();
    let expected = item(7, "first").unwrap().unwrap();
    assert_eq!(output, [expected.clone(), expected]);
    assert_eq!(
        seen,
        [(7, String::from("first")), (7, String::from("first"))]
    );
    assert_released(&trace, 2);

    for error in [None, Some("read failed")] {
        let (query, trace) = Script::new([error.map_or(Ok(None), Err)]);
        let mut probed = query.probe(|_, _| panic!("no successful result"));
        assert_eq!(Traversal::next(&mut probed), error.map_or(Ok(None), Err));
        assert_released(&trace, 1);
        assert_eq!(Traversal::next(&mut probed), Ok(None));
        assert_released(&trace, 1);
    }
}

#[test]
fn async_probe_does_not_observe_until_the_pending_pull_delivers() {
    let calls = AtomicUsize::new(0);
    let (mut query, trace) = Script::new([item(4, "ready"), Err("read failed")]);
    query.suspend_after = Some(0);
    let mut probed = query.async_probe(|position, context| {
        assert_eq!((*position, context.0.as_str()), (4, "ready"));
        calls.fetch_add(1, Relaxed);
    });
    assert_eq!(trace.pulls.load(Relaxed), 0);
    assert!(poll_once(std::pin::pin!(AsyncTraversal::next(&mut probed))).is_pending());
    assert_eq!(calls.load(Relaxed), 0);
    trace.resume.store(true, Relaxed);
    assert_eq!(ready(AsyncTraversal::next(&mut probed)), item(4, "ready"));
    assert_eq!(trace.pulls.load(Relaxed), 1);
    assert_eq!(ready(AsyncTraversal::next(&mut probed)), Err("read failed"));
    assert_released(&trace, 2);
    assert_eq!(ready(AsyncTraversal::next(&mut probed)), Ok(None));
    assert_eq!(calls.load(Relaxed), 1);
}

#[test]
fn debug_steps_forward_success_and_error_without_extra_pulls() {
    let (query, trace) = Script::new([item(2, "visible"), Err("end")]);
    let mut debug = query.debug_results();
    assert_eq!(trace.pulls.load(Relaxed), 0);
    assert_eq!(Traversal::next(&mut debug), item(2, "visible"));
    assert_eq!(Traversal::next(&mut debug), Err("end"));
    assert_eq!(Traversal::next(&mut debug), Ok(None));
    assert_released(&trace, 2);

    let (query, trace) = Script::new([item(2, "visible"), Err("end")]);
    let mut debug = query.async_debug_results();
    assert_eq!(trace.pulls.load(Relaxed), 0);
    assert_eq!(ready(AsyncTraversal::next(&mut debug)), item(2, "visible"));
    assert_eq!(ready(AsyncTraversal::next(&mut debug)), Err("end"));
    assert_eq!(ready(AsyncTraversal::next(&mut debug)), Ok(None));
    assert_released(&trace, 2);
}

#[test]
fn take_releases_at_zero_quota_terminal_and_drop() {
    let (query, trace) = Script::new([Err("must not read")]);
    let mut limited = query.take(0);
    assert_eq!(Traversal::next(&mut limited), Ok(None));
    assert_released(&trace, 0);

    let (query, trace) = Script::new([item(7, "first"), item(8, "last"), Err("must not read")]);
    let mut limited = graph_query::take(query, 2);
    assert_eq!(Traversal::next(&mut limited), item(7, "first"));
    assert_eq!(trace.drops.load(Relaxed), 0);
    assert_eq!(Traversal::next(&mut limited), item(8, "last"));
    assert_released(&trace, 2);
    assert_eq!(Traversal::next(&mut limited), Ok(None));
    assert_released(&trace, 2);

    for error in [None, Some("read failed")] {
        let (query, trace) = Script::new([error.map_or(Ok(None), Err)]);
        let mut limited = query.take(2);
        assert_eq!(Traversal::next(&mut limited), error.map_or(Ok(None), Err));
        assert_released(&trace, 1);
        assert_eq!(Traversal::next(&mut limited), Ok(None));
        assert_released(&trace, 1);
    }

    let (query, trace) = Script::new([item(7, "unread")]);
    drop(query.take(1));
    assert_released(&trace, 0);
}

#[test]
fn async_take_resumes_pending_without_charging_quota() {
    let (mut query, trace) = Script::new([item(7, "first"), item(8, "last"), Err("must not read")]);
    query.suspend_after = Some(0);
    let mut limited = query.async_take(2);
    {
        let mut next = std::pin::pin!(AsyncTraversal::next(&mut limited));
        assert!(poll_once(next.as_mut()).is_pending());
    }
    assert_eq!(trace.pulls.load(Relaxed), 1);
    assert_eq!(trace.drops.load(Relaxed), 0);
    assert_eq!(trace.operation_drops.load(Relaxed), 0);
    trace.resume.store(true, Relaxed);
    assert_eq!(ready(AsyncTraversal::next(&mut limited)), item(7, "first"));
    assert_eq!(trace.operation_drops.load(Relaxed), 1);
    assert_eq!(trace.pulls.load(Relaxed), 1);
    assert_eq!(ready(AsyncTraversal::next(&mut limited)), item(8, "last"));
    assert_released(&trace, 2);
    assert_eq!(ready(AsyncTraversal::next(&mut limited)), Ok(None));
    assert_released(&trace, 2);
}

#[test]
fn async_take_releases_on_terminal_and_drop() {
    let (query, trace) = Script::new([Err("must not read")]);
    let mut limited = graph_query::async_take(query, 0);
    assert_eq!(ready(AsyncTraversal::next(&mut limited)), Ok(None));
    assert_released(&trace, 0);

    for error in [None, Some("read failed")] {
        let (query, trace) = Script::new([error.map_or(Ok(None), Err)]);
        let mut limited = query.async_take(2);
        assert_eq!(
            ready(AsyncTraversal::next(&mut limited)),
            error.map_or(Ok(None), Err)
        );
        assert_released(&trace, 1);
        assert_eq!(ready(AsyncTraversal::next(&mut limited)), Ok(None));
        assert_released(&trace, 1);
    }

    let (mut query, trace) = Script::new([item(1, "unread")]);
    query.suspend_after = Some(0);
    let mut limited = query.async_take(1);
    {
        let mut next = std::pin::pin!(AsyncTraversal::next(&mut limited));
        assert!(poll_once(next.as_mut()).is_pending());
    }
    assert_eq!(trace.operation_drops.load(Relaxed), 0);
    drop(limited);
    assert_released(&trace, 1);
    assert_eq!(trace.operation_drops.load(Relaxed), 1);
}

#[test]
fn async_exists_checks_once_per_parent_and_flat_map_keeps_child_order() {
    let (parents, _) = Script::new([item(1, "left"), item(2, "right"), item(3, "empty")]);
    let checks = Arc::new(std::sync::Mutex::new(Vec::new()));
    let log = Arc::clone(&checks);
    let selected = graph_query::async_where_exists(parents, move |_, parent| {
        let steps =
            (parent.position != 3).then_some([item(10, "match"), Err("must short-circuit")]);
        let (child, trace) = Script::new(steps.into_iter().flatten());
        log.lock().unwrap().push(trace);
        child
    });
    let expanded = graph_query::async_flat_map(selected, |_, parent| {
        let position = parent.position;
        Script::new([Ok(Some(parent)), item(position + 10, "child")]).0
    });
    let output = ready(expanded.collect_async()).unwrap();
    assert_eq!(
        output.iter().map(|item| item.position).collect::<Vec<_>>(),
        [1, 11, 2, 12]
    );
    for trace in checks.lock().unwrap().iter() {
        assert_released(trace, 1);
    }
    assert_eq!(checks.lock().unwrap().len(), 3);
}

#[test]
fn expand_is_preorder_prunes_and_does_not_open_suspended_descent() {
    use graph_query::ExpandControl::Continue;
    let builds = std::cell::RefCell::new(Vec::new());
    let build = |_: &View, parent: Item| {
        builds.borrow_mut().push(parent.position);
        Script::new(match parent.position {
            1 => vec![item(2, "pruned"), item(3, "branch")],
            3 => vec![item(4, "leaf")],
            _ => panic!("build beyond the limit or on a pruned branch"),
        })
        .0
    };
    let decide = |position: &usize, _: &Payload, _: usize| Continue {
        emit: *position != 3,
        descend: *position != 2,
    };
    let roots = || Script::new([item(1, "root")]).0;
    let first = graph_query::expand(roots(), 2, build, decide)
        .take(1)
        .collect()
        .unwrap();
    assert_eq!(first[0].position, 1);
    assert!(builds.borrow().is_empty());

    let full = graph_query::expand(roots(), 2, build, decide)
        .collect()
        .unwrap();
    assert_eq!(
        full.iter().map(|item| item.position).collect::<Vec<_>>(),
        [1, 2, 4]
    );
    assert_eq!(*builds.borrow(), [1, 3]);
}

// Poll exactly once, then discard only this next future, not the traversal.
fn cancel_pending_next<T>(future: impl Future<Output = T>) {
    assert!(poll_once(std::pin::pin!(future)).is_pending());
}

fn suspended_script(steps: impl IntoIterator<Item = Next>) -> (Script, Arc<Trace>) {
    let (mut script, trace) = Script::new(steps);
    script.suspend_after = Some(0);
    (script, trace)
}

fn assert_read_still_pending(trace: &Trace) {
    assert_eq!(trace.pulls.load(Relaxed), 1);
    assert_eq!(trace.drops.load(Relaxed), 0);
    assert_eq!(trace.operation_drops.load(Relaxed), 0);
}

#[test]
fn async_exists_resumes_the_same_child_check_after_cancellation() {
    let (parents, upstream) = Script::new([item(1, "matched"), item(2, "empty"), item(3, "later")]);
    let (child, trace) = suspended_script([item(10, "match"), Err("must short-circuit")]);
    let mut child = Some(child);
    let mut builds = Vec::new();
    {
        let mut query = graph_query::async_where_exists(parents, |_, parent| {
            builds.push(parent.position);
            match parent.position {
                1 => child.take().expect("first child must not be rebuilt"),
                2 => Script::new([]).0,
                3 => Script::new([item(30, "match")]).0,
                _ => unreachable!(),
            }
        });

        for _ in 0..2 {
            cancel_pending_next(AsyncTraversal::next(&mut query));
            assert_read_still_pending(&trace);
            assert_eq!(upstream.pulls.load(Relaxed), 1);
        }
        trace.resume.store(true, Relaxed);
        assert_eq!(ready(AsyncTraversal::next(&mut query)), item(1, "matched"));
        assert_released(&trace, 1);
        assert_eq!(trace.operation_drops.load(Relaxed), 1);
        assert_eq!(ready(AsyncTraversal::next(&mut query)), item(3, "later"));
        assert_eq!(ready(AsyncTraversal::next(&mut query)), Ok(None));
        assert_released(&upstream, 4);
    }
    assert_eq!(builds, [1, 2, 3]);
}

#[test]
fn async_flat_map_resumes_the_same_child_and_delivers_all_items_in_order() {
    let (parents, upstream) = Script::new([item(1, "first"), item(2, "second")]);
    let (child, trace) = suspended_script([item(10, "first child"), item(11, "sibling")]);
    let mut child = Some(child);
    let mut builds = Vec::new();
    {
        let mut query = graph_query::async_flat_map(parents, |_, parent| {
            builds.push(parent.position);
            if parent.position == 1 {
                child.take().expect("first child must not be rebuilt")
            } else {
                Script::new([item(20, "second child")]).0
            }
        });

        for _ in 0..2 {
            cancel_pending_next(AsyncTraversal::next(&mut query));
            assert_read_still_pending(&trace);
            assert_eq!(upstream.pulls.load(Relaxed), 1);
        }
        trace.resume.store(true, Relaxed);
        assert_eq!(
            ready(AsyncTraversal::next(&mut query)),
            item(10, "first child")
        );
        assert_eq!(trace.pulls.load(Relaxed), 1);
        assert_eq!(trace.operation_drops.load(Relaxed), 1);
        assert_eq!(ready(AsyncTraversal::next(&mut query)), item(11, "sibling"));
        assert_eq!(
            ready(AsyncTraversal::next(&mut query)),
            item(20, "second child")
        );
        assert_released(&trace, 3);
        assert_eq!(ready(AsyncTraversal::next(&mut query)), Ok(None));
        assert_released(&upstream, 3);
    }
    assert_eq!(builds, [1, 2]);
}

#[test]
fn await_filter_map_resumes_the_same_operation_and_drops_it_on_abandonment() {
    use graph_query::TraversalError;
    use std::future::poll_fn;

    for abandon in [false, true] {
        let (parents, upstream) = Script::new([item(1, "first"), item(2, "second")]);
        let calls = AtomicUsize::new(0);
        let operation_drops = Arc::new(AtomicUsize::new(0));
        let resume = std::sync::atomic::AtomicBool::new(false);
        let typed = fallible_script(parents);
        let mut query = graph_query::await_filter_map(typed, |_, input| {
            calls.fetch_add(1, Relaxed);
            let guard = DropSignal(Arc::clone(&operation_drops));
            let resume = &resume;
            async move {
                if input.position == 1 {
                    poll_fn(|_| {
                        if resume.load(Relaxed) {
                            Poll::Ready(())
                        } else {
                            Poll::Pending
                        }
                    })
                    .await;
                }
                drop(guard);
                Ok(Some(Traverser {
                    position: input.position + 10,
                    context: input.context,
                }))
            }
        });

        for _ in 0..2 {
            cancel_pending_next(AsyncTraversal::next(&mut query));
            assert_eq!(calls.load(Relaxed), 1);
            assert_eq!(upstream.pulls.load(Relaxed), 1);
            assert_eq!(upstream.drops.load(Relaxed), 0);
            assert_eq!(operation_drops.load(Relaxed), 0);
        }
        if abandon {
            drop(query);
            assert_released(&upstream, 1);
            assert_eq!(calls.load(Relaxed), 1);
            assert_eq!(operation_drops.load(Relaxed), 1);
        } else {
            resume.store(true, Relaxed);
            assert_eq!(
                ready(AsyncTraversal::next(&mut query)),
                item(11, "first").map_err(TraversalError::Execution)
            );
            assert_eq!(calls.load(Relaxed), 1);
            assert_eq!(operation_drops.load(Relaxed), 1);
            assert_eq!(
                ready(AsyncTraversal::next(&mut query)),
                item(12, "second").map_err(TraversalError::Execution)
            );
            assert_eq!(ready(AsyncTraversal::next(&mut query)), Ok(None));
            assert_released(&upstream, 3);
            assert_eq!(calls.load(Relaxed), 2);
            assert_eq!(operation_drops.load(Relaxed), 2);
        }
    }
}

fn fallible_script(
    script: Script,
) -> impl AsyncTraversal<
    Position = usize,
    Context = Payload,
    Error = graph_query::TraversalError<&'static str>,
> + TraversalView<'static, Graph = View> {
    struct FallibleScript(Script);

    impl TraversalView<'static> for FallibleScript {
        type Graph = View;

        fn view(&self) -> &'static View {
            self.0.view()
        }
    }

    impl AsyncTraversal for FallibleScript {
        type Position = usize;
        type Context = Payload;
        type Error = graph_query::TraversalError<&'static str>;

        async fn next(&mut self) -> Result<Option<Item>, Self::Error> {
            AsyncTraversal::next(&mut self.0)
                .await
                .map_err(graph_query::TraversalError::Execution)
        }
    }

    FallibleScript(script)
}

#[test]
fn async_expand_resumes_the_same_frame_and_preserves_preorder() {
    use graph_query::ExpandControl::Continue;
    let (roots, upstream) = Script::new([item(1, "root"), item(5, "next root")]);
    let (child, trace) = suspended_script([item(2, "branch"), item(4, "sibling")]);
    let mut child = Some(child);
    let mut builds = Vec::new();
    let mut decisions = Vec::new();
    {
        let mut query = graph_query::async_expand(
            roots,
            2,
            |_, parent| {
                builds.push(parent.position);
                match parent.position {
                    1 => child.take().expect("root frame must not be reopened"),
                    2 => Script::new([item(3, "grandchild")]).0,
                    _ => unreachable!(),
                }
            },
            |position, _, depth| {
                decisions.push((*position, depth));
                Continue {
                    emit: true,
                    descend: matches!(*position, 1 | 2),
                }
            },
        );
        assert_eq!(ready(AsyncTraversal::next(&mut query)), item(1, "root"));
        for _ in 0..2 {
            cancel_pending_next(AsyncTraversal::next(&mut query));
            assert_read_still_pending(&trace);
            assert_eq!(upstream.pulls.load(Relaxed), 1);
        }
        trace.resume.store(true, Relaxed);
        assert_eq!(ready(AsyncTraversal::next(&mut query)), item(2, "branch"));
        assert_eq!(trace.pulls.load(Relaxed), 1);
        assert_eq!(trace.operation_drops.load(Relaxed), 1);
        assert_eq!(
            ready(AsyncTraversal::next(&mut query)),
            item(3, "grandchild")
        );
        assert_eq!(ready(AsyncTraversal::next(&mut query)), item(4, "sibling"));
        assert_eq!(
            ready(AsyncTraversal::next(&mut query)),
            item(5, "next root")
        );
        assert_released(&trace, 3);
        assert_eq!(ready(AsyncTraversal::next(&mut query)), Ok(None));
        assert_released(&upstream, 3);
    }
    assert_eq!(builds, [1, 2]);
    assert_eq!(decisions, [(1, 0), (2, 1), (3, 2), (4, 1), (5, 0)]);
}

#[test]
fn async_count_is_lazy_and_counts_duplicates_until_error_or_end() {
    let (query, trace) = Script::new([item(2, "a"), item(2, "a")]);
    let result = query.count_async();
    assert_eq!(trace.pulls.load(Relaxed), 0);
    assert_eq!(ready(result), Ok(2));
    assert_released(&trace, 3);

    let (query, trace) = Script::new([item(2, "a"), Err("read failed")]);
    assert_eq!(
        ready(count_async(query)),
        Err(CountError::Query("read failed"))
    );
    assert_released(&trace, 2);

    assert_eq!(ready(count_async(Script::new([]).0)), Ok(0));
}

#[test]
fn sync_first_releases_the_query_after_exactly_one_pull() {
    let (query, trace) = Script::new([item(7, "first"), Err("must not pull")]);
    assert_eq!(query.first(), item(7, "first"));
    assert_released(&trace, 1);

    let (query, trace) = Script::new([Err("first failed")]);
    assert_eq!(graph_query::first(query), Err("first failed"));
    assert_released(&trace, 1);

    let (query, trace) = Script::new([]);
    assert_eq!(graph_query::first(query), Ok(None));
    assert_released(&trace, 1);
}

fn append(mut acc: Payload, item: Item) -> Payload {
    acc.0.push_str(&item.context.0);
    acc
}

#[test]
fn sync_fold_moves_values_in_order_and_stops_on_error() {
    let (query, trace) = Script::new([item(4, "b"), item(2, "a")]);
    assert_eq!(query.fold(payload("!"), append), Ok(payload("!ba")));
    assert_released(&trace, 3);

    let (query, trace) = Script::new([]);
    assert_eq!(
        graph_query::fold(query, payload("seed"), |_, _| panic!("empty")),
        Ok(payload("seed"))
    );
    assert_released(&trace, 1);

    let (query, trace) = Script::new([item(4, "b"), Err("fold failed")]);
    let drops = Arc::new(AtomicUsize::new(0));
    let mut calls = 0;
    let result = graph_query::fold(query, DropSignal(Arc::clone(&drops)), |state, _| {
        calls += 1;
        state
    });
    assert!(matches!(result, Err("fold failed")));
    assert_eq!(calls, 1);
    assert_eq!(drops.load(Relaxed), 1);
    assert_released(&trace, 2);
}

struct DropSignal(Arc<AtomicUsize>);

impl Drop for DropSignal {
    fn drop(&mut self) {
        self.0.fetch_add(1, Relaxed);
    }
}

fn merge(left: Item, right: Item) -> Item {
    Traverser {
        position: left.position * 10 + right.position,
        context: append(left.context, right),
    }
}

#[test]
fn sync_reduce_merges_owned_results_in_order_and_stops_on_error() {
    let (query, trace) = Script::new([item(4, "b"), item(2, "a"), item(3, "c")]);
    assert_eq!(query.reduce(merge), item(423, "bac"));
    assert_released(&trace, 4);

    let (query, trace) = Script::new([]);
    assert_eq!(graph_query::reduce(query, |_, _| panic!("empty")), Ok(None));
    assert_released(&trace, 1);

    let (query, trace) = Script::new([item(4, "b"), item(2, "a"), Err("reduce failed")]);
    let mut calls = 0;
    assert_eq!(
        graph_query::reduce(query, |left, right| {
            calls += 1;
            merge(left, right)
        }),
        Err("reduce failed")
    );
    assert_eq!(calls, 1);
    assert_released(&trace, 3);
}

#[test]
fn async_first_is_lazy_and_releases_the_query_after_one_pull() {
    let (query, trace) = Script::new([item(7, "first"), Err("must not pull")]);
    let result = query.first_async();
    assert_eq!(trace.pulls.load(Relaxed), 0);
    assert_eq!(ready(result), item(7, "first"));
    assert_released(&trace, 1);

    let (query, trace) = Script::new([Err("first failed")]);
    assert_eq!(ready(graph_query::first_async(query)), Err("first failed"));
    assert_released(&trace, 1);

    let (query, trace) = Script::new([]);
    assert_eq!(ready(graph_query::first_async(query)), Ok(None));
    assert_released(&trace, 1);

    let (mut query, trace) = Script::new([item(7, "first")]);
    query.suspend_after = Some(0);
    cancel_pending(query.first_async(), &trace, 1);
}

#[test]
fn async_fold_preserves_order_and_drops_partial_state_on_error_or_cancel() {
    let (query, trace) = Script::new([item(4, "b"), item(2, "a")]);
    let result = query.fold_async(payload("!"), append);
    assert_eq!(trace.pulls.load(Relaxed), 0);
    assert_eq!(ready(result), Ok(payload("!ba")));
    assert_released(&trace, 3);

    let (query, trace) = Script::new([]);
    assert_eq!(
        ready(graph_query::fold_async(
            query,
            payload("seed"),
            |_, _| panic!("empty")
        )),
        Ok(payload("seed"))
    );
    assert_released(&trace, 1);

    let drops = Arc::new(AtomicUsize::new(0));
    let (query, trace) = Script::new([item(4, "b"), Err("fold failed")]);
    let mut calls = 0;
    let result = graph_query::fold_async(query, DropSignal(Arc::clone(&drops)), |state, _| {
        calls += 1;
        state
    });
    assert!(matches!(ready(result), Err("fold failed")));
    assert_eq!(calls, 1);
    assert_eq!(drops.load(Relaxed), 1);
    assert_released(&trace, 2);

    let (mut query, trace) = Script::new([item(4, "b"), item(2, "a")]);
    query.suspend_after = Some(1);
    let mut calls = 0;
    let result = query.fold_async(DropSignal(Arc::clone(&drops)), |state, _| {
        assert_eq!(drops.load(Relaxed), 1);
        calls += 1;
        state
    });
    cancel_pending(result, &trace, 2);
    assert_eq!(calls, 1);
    assert_eq!(drops.load(Relaxed), 2);
}

#[test]
fn async_count_cancels_a_pending_pull_without_resuming_the_query() {
    let (mut query, trace) = Script::new([item(4, "b"), item(2, "a")]);
    query.suspend_after = Some(1);
    cancel_pending(query.count_async(), &trace, 2);
}

#[test]
fn async_reduce_merges_owned_results_and_drops_partial_state_on_error_or_cancel() {
    let (query, trace) = Script::new([item(4, "b"), item(2, "a"), item(3, "c")]);
    let result = query.reduce_async(merge);
    assert_eq!(trace.pulls.load(Relaxed), 0);
    assert_eq!(ready(result), item(423, "bac"));
    assert_released(&trace, 4);

    let (query, trace) = Script::new([]);
    assert_eq!(
        ready(graph_query::reduce_async(query, |_, _| panic!("empty"))),
        Ok(None)
    );
    assert_released(&trace, 1);

    let (seed, lease) = tracked_seed();
    let (query, trace) = Script::new([Ok(Some(seed)), item(2, "a"), Err("reduce failed")]);
    let mut calls = 0;
    let result = graph_query::reduce_async(query, |left, right| {
        calls += 1;
        merge(left, right)
    });
    assert_eq!(ready(result), Err("reduce failed"));
    assert_eq!(calls, 1);
    assert!(lease.upgrade().is_none());
    assert_released(&trace, 3);

    let (seed, lease) = tracked_seed();
    let (mut query, trace) = Script::new([Ok(Some(seed)), item(2, "a"), item(3, "c")]);
    query.suspend_after = Some(2);
    let mut calls = 0;
    let result = query.reduce_async(|left, right| {
        calls += 1;
        merge(left, right)
    });
    cancel_pending(result, &trace, 3);
    assert_eq!(calls, 1);
    assert!(lease.upgrade().is_none());
}

fn tracked_seed() -> (Item, Weak<()>) {
    let context = payload("b");
    let lease = Arc::downgrade(&context.1);
    (
        Traverser {
            position: 4,
            context,
        },
        lease,
    )
}

fn cancel_pending(future: impl Future, trace: &Trace, pulls: usize) {
    assert_eq!(trace.pulls.load(Relaxed), 0);
    {
        let mut future = std::pin::pin!(future);
        assert!(poll_once(future.as_mut()).is_pending());
        assert_eq!(trace.pulls.load(Relaxed), pulls);
        assert_eq!(trace.drops.load(Relaxed), 0);
        assert_eq!(trace.operation_drops.load(Relaxed), 0);
    }
    assert_released(trace, pulls);
    assert_eq!(trace.operation_drops.load(Relaxed), 1);
}

fn assert_released(trace: &Trace, pulls: usize) {
    assert_eq!(trace.pulls.load(Relaxed), pulls);
    assert_eq!(trace.drops.load(Relaxed), 1);
}

#[derive(Debug, PartialEq, Eq)]
struct RecordedItems {
    extend_calls: usize,
    items: VecDeque<Item>,
}

impl Default for RecordedItems {
    fn default() -> Self {
        Self {
            extend_calls: 0,
            items: VecDeque::from([item(0, "default").unwrap().unwrap()]),
        }
    }
}

impl Extend<Item> for RecordedItems {
    fn extend<I: IntoIterator<Item = Item>>(&mut self, items: I) {
        self.extend_calls += 1;
        self.items.extend(items);
    }
}

#[test]
fn sync_collect_into_extends_the_requested_collection_and_stops_on_first_error() {
    let (query, trace) = Script::new([item(4, "b"), item(2, "a"), item(4, "b")]);
    let collected: RecordedItems = query.collect_into().unwrap();
    assert_eq!(collected.extend_calls, 3);
    assert_eq!(
        collected.items,
        VecDeque::from([
            item(0, "default").unwrap().unwrap(),
            item(4, "b").unwrap().unwrap(),
            item(2, "a").unwrap().unwrap(),
            item(4, "b").unwrap().unwrap(),
        ])
    );
    assert_released(&trace, 4);

    let (query, trace) = Script::new([]);
    assert_eq!(
        graph_query::collect_into(query),
        Ok(RecordedItems::default())
    );
    assert_released(&trace, 1);

    let (seed, lease) = tracked_seed();
    let (query, trace) = Script::new([Ok(Some(seed)), Err("collect failed"), Err("later error")]);
    assert_eq!(
        graph_query::collect_into::<_, VecDeque<Item>>(query),
        Err("collect failed")
    );
    assert!(lease.upgrade().is_none());
    assert_released(&trace, 2);
}

#[test]
fn async_collect_into_preserves_order_and_releases_partial_results_on_error_or_cancel() {
    let (query, trace) = Script::new([item(4, "b"), item(2, "a"), item(4, "b")]);
    let future = query.collect_into_async::<VecDeque<Item>>();
    assert_eq!(trace.pulls.load(Relaxed), 0);
    assert_eq!(
        ready(future),
        Ok(VecDeque::from([
            item(4, "b").unwrap().unwrap(),
            item(2, "a").unwrap().unwrap(),
            item(4, "b").unwrap().unwrap(),
        ]))
    );
    assert_released(&trace, 4);

    let (query, trace) = Script::new([]);
    assert_eq!(
        ready(graph_query::collect_into_async(query)),
        Ok(RecordedItems::default())
    );
    assert_released(&trace, 1);

    let (seed, lease) = tracked_seed();
    let (query, trace) = Script::new([Ok(Some(seed)), Err("collect failed"), Err("later error")]);
    assert_eq!(
        ready(graph_query::collect_into_async::<_, VecDeque<Item>>(query)),
        Err("collect failed")
    );
    assert!(lease.upgrade().is_none());
    assert_released(&trace, 2);

    let (seed, lease) = tracked_seed();
    let (mut query, trace) = Script::new([Ok(Some(seed)), item(2, "a")]);
    query.suspend_after = Some(1);
    cancel_pending(query.collect_into_async::<VecDeque<Item>>(), &trace, 2);
    assert!(lease.upgrade().is_none());
}

#[test]
fn sync_count_counts_duplicates_and_preserves_query_errors() {
    let (query, trace) = Script::new([item(2, "a"), item(2, "a")]);
    assert_eq!(query.count(), Ok(2));
    assert_released(&trace, 3);

    let (query, trace) = Script::new([item(2, "a"), Err("read failed")]);
    assert_eq!(count(query), Err(CountError::Query("read failed")));
    assert_released(&trace, 2);

    assert_eq!(count(Script::new([]).0), Ok(0));
}
