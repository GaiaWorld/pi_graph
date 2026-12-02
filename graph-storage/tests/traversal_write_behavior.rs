use graph_core::{GraphInsert, NodeAccess, NodeMut, NodeRef, NodeRefMut};
use graph_query::{async_write_batch, select_and_write, QueryExt, TraversalExt, WriteFailure};
use graph_storage::SparseGraph;
use std::cell::RefCell;

// Public seam: select_and_write reads and then edits the same SparseGraph.
#[test]
fn selects_all_targets_before_writing_and_reports_the_first_write_error() {
    let mut graph = SparseGraph::<i32, ()>::new();
    let first = graph.insert_node(10).unwrap();
    let failing = graph.insert_node(20).unwrap();
    let third = graph.insert_node(30).unwrap();
    let fourth = graph.insert_node(40).unwrap();
    let events = RefCell::new(Vec::new());
    let error = Box::new("write failed after mutation");
    let error_address = std::ptr::from_ref(error.as_ref());
    let mut error = Some(error);

    let report = select_and_write(
        &mut graph,
        |view| {
            let mut targets: Vec<_> = view
                .query()
                .all_nodes()
                .values(|item| {
                    let id = item.position.id;
                    events.borrow_mut().push(("select", id));
                    (id, Box::new(*view.node(id).unwrap().weight()))
                })
                .collect::<Result<_, _>>()?;
            targets.insert(1, (first, Box::new(10)));
            Ok::<_, graph_query::TraversalError<std::convert::Infallible>>(targets)
        },
        |graph, (id, original_weight)| {
            events.borrow_mut().push(("write", *id));
            *graph.node_mut(*id).unwrap().weight_mut() += 1;
            if *id == failing {
                assert_eq!(**original_weight, 20);
                Err(error.take().unwrap())
            } else {
                Ok(())
            }
        },
    )
    .unwrap();

    assert_eq!(
        events.into_inner(),
        [
            ("select", first),
            ("select", failing),
            ("select", third),
            ("select", fourth),
            ("write", first),
            ("write", first),
            ("write", failing),
        ]
    );
    assert_eq!(report.completed, 2);
    let failure = report.failure.unwrap();
    assert_eq!(failure.target, (failing, Box::new(20)));
    assert_eq!(std::ptr::from_ref(failure.error.as_ref()), error_address);
    assert_eq!(
        report.remaining.into_iter().collect::<Vec<_>>(),
        [(third, Box::new(30)), (fourth, Box::new(40))]
    );
    assert_eq!(*graph.node(first).unwrap().weight(), 12);
    assert_eq!(*graph.node(failing).unwrap().weight(), 21);
    assert_eq!(*graph.node(third).unwrap().weight(), 30);
    assert_eq!(*graph.node(fourth).unwrap().weight(), 40);
}

#[test]
fn selection_failure_after_a_candidate_causes_zero_writes() {
    let mut graph = SparseGraph::<i32, ()>::new();
    let first = graph.insert_node(10).unwrap();
    let second = graph.insert_node(20).unwrap();
    let mut selected = Vec::new();
    let mut writes = 0;
    let result = select_and_write(
        &mut graph,
        |view| {
            view.query()
                .all_nodes()
                .values(|item| {
                    let id = item.position.id;
                    if id == second {
                        return Err("selection stopped");
                    }
                    selected.push(id);
                    Ok(id)
                })
                .collect::<Result<Vec<_>, _>>()
                .unwrap()
                .into_iter()
                .collect::<Result<Vec<_>, _>>()
        },
        |graph, id| {
            writes += 1;
            *graph.node_mut(*id).unwrap().weight_mut() += 1;
            Ok::<_, std::convert::Infallible>(())
        },
    );

    assert_eq!(result.unwrap_err(), "selection stopped");
    assert_eq!(selected, [first]);
    assert_eq!(writes, 0);
    assert_eq!(*graph.node(first).unwrap().weight(), 10);
    assert_eq!(*graph.node(second).unwrap().weight(), 20);
}

// Public seam: async_write_batch owns its inputs without starting any writes.
#[test]
fn async_batch_construction_defers_writes_and_owns_inputs() {
    use std::sync::Arc;

    let target = Arc::new(());
    let callback = Arc::new(());
    let target_lifetime = Arc::downgrade(&target);
    let callback_lifetime = Arc::downgrade(&callback);
    let batch = async_write_batch(
        vec![target],
        move |_| -> std::future::Ready<Result<(), WriteFailure<Arc<()>, ()>>> {
            let _ = &callback;
            panic!("construction must not call apply");
        },
    );

    assert!(target_lifetime.upgrade().is_some());
    assert!(callback_lifetime.upgrade().is_some());
    drop(batch);
    assert!(target_lifetime.upgrade().is_none());
    assert!(callback_lifetime.upgrade().is_none());
}

fn poll_once<F: std::future::Future + Send>(future: F) -> std::task::Poll<F::Output> {
    std::pin::pin!(future)
        .as_mut()
        .poll(&mut std::task::Context::from_waker(std::task::Waker::noop()))
}

// Public seam: run resumes one in-flight business future and delivers one report.
#[test]
fn async_run_resumes_pending_write_and_delivers_first_error_once() {
    use std::future::poll_fn;
    use std::rc::Rc;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::{Arc, Mutex};
    use std::task::Poll;

    let started = Mutex::new(Vec::new());
    let gate = AtomicBool::new(false);
    let callback = Arc::new(());
    let callback_lifetime = Arc::downgrade(&callback);
    let original_target = Box::new(2);
    let target_address = std::ptr::from_ref(original_target.as_ref());
    let error = String::from("backend refused the write");
    let error_address = error.as_ptr();
    let mut error = Some(error);

    let mut batch = async_write_batch(
        vec![Box::new(1), original_target, Box::new(3), Box::new(4)],
        {
            let started = &started;
            let gate = &gate;
            move |target| {
                let _ = &callback;
                started.lock().unwrap().push(*target);
                let mut error = if *target == 2 { error.take() } else { None };
                let mut target = Some(target);
                let mut waited = false;
                poll_fn(move |_| {
                    if **target.as_ref().unwrap() == 1 {
                        return Poll::Ready(Ok(()));
                    }
                    if !gate.load(Ordering::Relaxed) {
                        waited = true;
                        return Poll::Pending;
                    }
                    assert!(waited, "must resume the same business future");
                    Poll::Ready(Err(WriteFailure {
                        target: target.take().unwrap(),
                        // A Send future can return a non-Send error.
                        error: Rc::new(error.take().unwrap()),
                    }))
                })
            }
        },
    );

    assert!(poll_once(batch.run()).is_pending());
    assert_eq!(*started.lock().unwrap(), [1, 2]);
    assert!(callback_lifetime.upgrade().is_some());

    gate.store(true, Ordering::Relaxed);
    let Poll::Ready(Some(report)) = poll_once(batch.run()) else {
        panic!("resumed run must deliver the first error immediately");
    };
    assert_eq!(report.completed, 1);
    let failure = report.failure.unwrap();
    assert_eq!(std::ptr::from_ref(failure.target.as_ref()), target_address);
    assert_eq!(*failure.error, "backend refused the write");
    assert_eq!(failure.error.as_ptr(), error_address);
    assert_eq!(
        report
            .remaining
            .into_iter()
            .map(|target| *target)
            .collect::<Vec<_>>(),
        [3, 4]
    );
    assert!(callback_lifetime.upgrade().is_none());
    assert!(matches!(poll_once(batch.run()), Poll::Ready(None)));
    assert!(matches!(poll_once(batch.run()), Poll::Ready(None)));
    assert_eq!(*started.lock().unwrap(), [1, 2]);
}

#[test]
fn dropping_pending_batch_releases_operation_and_unstarted_targets() {
    use std::future::poll_fn;
    use std::sync::Arc;
    use std::task::Poll;

    let in_flight = Arc::new(1);
    let unstarted = Arc::new(2);
    let operation = Arc::new(());
    let in_flight_lifetime = Arc::downgrade(&in_flight);
    let unstarted_lifetime = Arc::downgrade(&unstarted);
    let operation_lifetime = Arc::downgrade(&operation);
    let mut operation = Some(operation);
    let mut batch = async_write_batch(vec![in_flight, unstarted], move |target| {
        let operation = operation.take().expect("must not start a second write");
        poll_fn(move |_| -> Poll<Result<(), WriteFailure<Arc<i32>, ()>>> {
            assert_eq!(*target, 1);
            let _ = &operation;
            Poll::Pending
        })
    });

    assert!(poll_once(batch.run()).is_pending());
    assert!(in_flight_lifetime.upgrade().is_some());
    assert!(unstarted_lifetime.upgrade().is_some());
    assert!(operation_lifetime.upgrade().is_some());
    drop(batch);
    assert!(in_flight_lifetime.upgrade().is_none());
    assert!(unstarted_lifetime.upgrade().is_none());
    assert!(operation_lifetime.upgrade().is_none());
}

#[test]
fn exhausted_async_batch_reports_success_once() {
    use std::future::ready;
    use std::task::Poll;

    for targets in [vec![], vec![1, 2]] {
        let expected = targets.clone();
        let mut started = Vec::new();
        let mut batch = async_write_batch(targets, |target| {
            started.push(target);
            ready(Ok::<(), WriteFailure<i32, ()>>(()))
        });
        let Poll::Ready(Some(report)) = poll_once(batch.run()) else {
            panic!("all writes are ready");
        };
        assert_eq!(report.completed, expected.len());
        assert!(report.failure.is_none());
        assert!(report.remaining.is_empty());
        assert!(matches!(poll_once(batch.run()), Poll::Ready(None)));
        drop(batch);
        assert_eq!(started, expected);
    }
}
