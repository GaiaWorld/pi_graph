use graph_adaptor::{
    AdjacentCandidateError, AsyncMappedSearchError, GraphAdaptExt, SubgraphReadError,
};
use graph_core::{
    AsyncAdjacentEdgeSearch, AsyncCursor, AsyncEdgeAccess, AsyncEdgeEndpoints, AsyncEdgeIds,
    AsyncEdgeSearch, AsyncInEdges, AsyncNodeAccess, AsyncNodeIds, AsyncNodeSearch, AsyncOutEdges,
    EdgeDirection, EdgeReference, GraphBase, NodeReference,
};
use std::{
    future::{poll_fn, ready, Future},
    pin::pin,
    sync::{Arc, Mutex},
    task::{Context, Poll, Waker},
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Event {
    OpenOut,
    PollOut,
    OpenIn,
    Start(u8),
    DropRead(u8),
    DropCursor,
}
#[derive(Clone, Default)]
struct Log(Arc<Mutex<Vec<Event>>>);
impl Log {
    fn record(&self, event: Event) {
        self.0.lock().unwrap().push(event);
    }
    fn events(&self) -> Vec<Event> {
        self.0.lock().unwrap().clone()
    }
}
struct Release(Log, Event);
impl Drop for Release {
    fn drop(&mut self) {
        self.0.record(self.1);
    }
}
struct Cursor {
    items: std::vec::IntoIter<Result<u8, &'static str>>,
    _release: Release,
}
impl AsyncCursor for Cursor {
    type Item = u8;
    type Error = &'static str;
    fn next(&mut self) -> impl Future<Output = Result<Option<u8>, Self::Error>> + Send {
        async { self.items.next().transpose() }
    }
}
#[derive(Default)]
struct Backend {
    log: Log,
    fail_open: bool,
    fail_candidate: bool,
}
impl GraphBase for Backend {
    type NodeId = u8;
    type EdgeId = u8;
}
impl Backend {
    fn cursor(&self) -> Cursor {
        let second = if self.fail_candidate {
            Err("candidate")
        } else {
            Ok(2)
        };
        Cursor {
            items: vec![Ok(1), second, Ok(3)].into_iter(),
            _release: Release(self.log.clone(), Event::DropCursor),
        }
    }
    fn read<T: Send>(
        &self,
        id: u8,
        value: T,
    ) -> impl Future<Output = Result<Option<T>, &'static str>> + Send {
        self.log.record(Event::Start(id));
        let release = Release(self.log.clone(), Event::DropRead(id));
        async move {
            let mut first = true;
            poll_fn(|cx| {
                if std::mem::take(&mut first) {
                    cx.waker().wake_by_ref();
                    Poll::Pending
                } else {
                    Poll::Ready(())
                }
            })
            .await;
            drop(release);
            if id == 2 {
                Err("read")
            } else {
                Ok(Some(value))
            }
        }
    }
}
impl AsyncOutEdges for Backend {
    type Error = &'static str;
    type Cursor<'a> = Cursor;
    fn out_edges(&self, _: u8) -> impl Future<Output = Result<Cursor, Self::Error>> + Send {
        self.log.record(Event::OpenOut);
        let mut first = true;
        poll_fn(move |cx| {
            self.log.record(Event::PollOut);
            if std::mem::take(&mut first) {
                cx.waker().wake_by_ref();
                Poll::Pending
            } else {
                Poll::Ready(if self.fail_open {
                    Err("open out")
                } else {
                    Ok(self.cursor())
                })
            }
        })
    }
}
impl AsyncInEdges for Backend {
    type Error = &'static str;
    type Cursor<'a> = Cursor;
    fn in_edges(&self, _: u8) -> impl Future<Output = Result<Cursor, Self::Error>> + Send {
        self.log.record(Event::OpenIn);
        ready(Ok(self.cursor()))
    }
}
impl AsyncNodeIds for Backend {
    type Error = &'static str;
    type Cursor<'a> = Cursor;
    fn node_ids(&self) -> impl Future<Output = Result<Cursor, Self::Error>> + Send {
        ready(Ok(self.cursor()))
    }
}
impl AsyncEdgeIds for Backend {
    type Error = &'static str;
    type Cursor<'a> = Cursor;
    fn edge_ids(&self) -> impl Future<Output = Result<Cursor, Self::Error>> + Send {
        ready(Ok(self.cursor()))
    }
}
impl AsyncNodeAccess for Backend {
    type Error = &'static str;
    type Node = u8;
    type NodeRef<'a> = NodeReference<u8, Box<u8>>;
    fn node(
        &self,
        id: u8,
    ) -> impl Future<Output = Result<Option<Self::NodeRef<'_>>, Self::Error>> + Send {
        self.read(id, NodeReference::new(id, Box::new(id)))
    }
}
impl AsyncEdgeAccess for Backend {
    type Error = &'static str;
    type Edge = u8;
    type EdgeRef<'a> = EdgeReference<u8, u8, Box<u8>>;
    fn edge(
        &self,
        id: u8,
    ) -> impl Future<Output = Result<Option<Self::EdgeRef<'_>>, Self::Error>> + Send {
        self.read(id, EdgeReference::new(id, 1, 1, Box::new(id)))
    }
}
impl AsyncEdgeEndpoints for Backend {
    type Error = &'static str;
    fn endpoints(
        &self,
        id: u8,
    ) -> impl Future<Output = Result<Option<(u8, u8)>, Self::Error>> + Send {
        self.read(id, (1, 1))
    }
}
fn context() -> Context<'static> {
    Context::from_waker(Waker::noop())
}
fn immediate<F: Future>(future: F) -> F::Output {
    match pin!(future).poll(&mut context()) {
        Poll::Ready(value) => value,
        Poll::Pending => panic!("expected immediate completion"),
    }
}

fn check_both<V>(view: &V, log: &Log, fail: bool)
where
    V: AsyncAdjacentEdgeSearch<
        fn(&u8) -> bool,
        NodeId = u8,
        Error = AsyncMappedSearchError<
            AdjacentCandidateError<&'static str, &'static str>,
            &'static str,
            u8,
        >,
    >,
{
    let predicate: fn(&u8) -> bool = |_| true;
    let mut preparation = pin!(view.search_adjacent_edges(1, EdgeDirection::Both, &predicate));
    assert!(preparation.as_mut().poll(&mut context()).is_pending());
    let while_pending = log.events();
    let result = preparation.as_mut().poll(&mut context());
    if fail {
        assert!(matches!(
            result,
            Poll::Ready(Err(AsyncMappedSearchError::Candidate(
                AdjacentCandidateError::Outgoing("open out")
            )))
        ));
        assert_eq!(
            log.events(),
            [Event::OpenOut, Event::PollOut, Event::PollOut]
        );
    } else {
        assert!(matches!(result, Poll::Ready(Ok(_))));
        assert_eq!(
            log.events(),
            [
                Event::OpenOut,
                Event::PollOut,
                Event::PollOut,
                Event::OpenIn
            ]
        );
    }
    assert_eq!(while_pending, [Event::OpenOut, Event::PollOut]);
}

#[test]
fn both_node_mapping_opens_incoming_after_outgoing_succeeds() {
    let backend = Backend {
        fail_open: false,
        ..Default::default()
    };
    let log = backend.log.clone();
    check_both(&backend.async_map_nodes(|v: &u8| *v), &log, false);
}

#[test]
fn both_node_mapping_does_not_open_incoming_on_outgoing_error() {
    let backend = Backend {
        fail_open: true,
        ..Default::default()
    };
    let log = backend.log.clone();
    check_both(&backend.async_map_nodes(|v: &u8| *v), &log, true);
}

#[test]
fn both_edge_mapping_opens_incoming_after_outgoing_succeeds() {
    let backend = Backend {
        fail_open: false,
        ..Default::default()
    };
    let log = backend.log.clone();
    check_both(&backend.async_map_edges(|v: &u8| *v), &log, false);
}

#[test]
fn both_edge_mapping_does_not_open_incoming_on_outgoing_error() {
    let backend = Backend {
        fail_open: true,
        ..Default::default()
    };
    let log = backend.log.clone();
    check_both(&backend.async_map_edges(|v: &u8| *v), &log, true);
}

fn check_resume<E: std::fmt::Debug + PartialEq>(
    mut cursor: impl AsyncCursor<Item = u8, Error = E>,
    log: &Log,
    error: E,
    fail_candidate: bool,
) {
    assert!(pin!(cursor.next()).poll(&mut context()).is_pending());
    assert_eq!(log.events(), [Event::Start(1)]);
    assert_eq!(immediate(cursor.next()).unwrap(), Some(1));
    let mut expected = vec![Event::Start(1), Event::DropRead(1)];
    if !fail_candidate {
        assert!(pin!(cursor.next()).poll(&mut context()).is_pending());
        expected.push(Event::Start(2));
        assert_eq!(log.events(), expected);
        expected.push(Event::DropRead(2));
    }
    assert_eq!(immediate(cursor.next()), Err(error));
    expected.push(Event::DropCursor);
    assert_eq!(log.events(), expected);
    assert_eq!(immediate(cursor.next()).unwrap(), None);
    assert_eq!(log.events(), expected);
}

#[test]
fn mapped_searches_resume_same_node_and_edge_reads_and_classify_first_error() {
    let predicate = |_: &u8| true;
    for fail_candidate in [false, true] {
        let expected = if fail_candidate {
            AsyncMappedSearchError::Candidate("candidate")
        } else {
            AsyncMappedSearchError::Read("read")
        };
        let backend = Backend {
            fail_candidate,
            ..Default::default()
        };
        let log = backend.log.clone();
        let nodes = backend.async_map_nodes(|v: &u8| *v + 1);
        check_resume(
            immediate(nodes.search_nodes(&predicate)).unwrap(),
            &log,
            expected,
            fail_candidate,
        );
        let expected = if fail_candidate {
            AsyncMappedSearchError::Candidate("candidate")
        } else {
            AsyncMappedSearchError::Read("read")
        };
        let backend = Backend {
            fail_candidate,
            ..Default::default()
        };
        let log = backend.log.clone();
        let edges = backend.async_map_edges(|v: &u8| *v + 1);
        check_resume(
            immediate(edges.search_edges(&predicate)).unwrap(),
            &log,
            expected,
            fail_candidate,
        );
    }
}

#[test]
fn subgraph_resumes_same_endpoint_read_and_classifies_first_error() {
    for fail_candidate in [false, true] {
        let backend = Backend {
            fail_candidate,
            ..Default::default()
        };
        let log = backend.log.clone();
        let view = backend.filter_nodes(|id| id == 1);
        let expected = if fail_candidate {
            SubgraphReadError::Candidate("candidate")
        } else {
            SubgraphReadError::Endpoints("read")
        };
        check_resume(
            immediate(view.edge_ids()).unwrap(),
            &log,
            expected,
            fail_candidate,
        );
    }
}
