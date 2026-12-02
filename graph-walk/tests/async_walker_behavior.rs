use graph_core::{AsyncCursor, AsyncOutNeighbors, GraphBase};
use graph_walk::{AsyncBfs, AsyncDfs, AsyncWalker};
use std::future::{poll_fn, Future};
use std::sync::Mutex;
use std::task::{Context, Poll, Waker};

#[derive(Default)]
struct Backend {
    events: Mutex<Vec<Event>>,
    opening_pending: Option<usize>,
    opening_error: Option<usize>,
    read_pending: Option<(usize, usize)>,
    read_error: Option<(usize, usize)>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Event {
    Open(usize),
    DropOpening(usize),
    Read(usize, usize),
    DropCursor(usize),
}

impl Backend {
    fn record(&self, event: Event) {
        self.events.lock().unwrap().push(event);
    }

    fn take_events(&self) -> Vec<Event> {
        std::mem::take(&mut *self.events.lock().unwrap())
    }
}

impl GraphBase for Backend {
    type NodeId = usize;
    type EdgeId = usize;
}

impl AsyncOutNeighbors for Backend {
    type Error = &'static str;
    type Cursor<'a> = Cursor<'a>;

    async fn out_neighbors(&self, node: usize) -> Result<Cursor<'_>, Self::Error> {
        self.record(Event::Open(node));
        let _opening = Resource(self, Event::DropOpening(node));
        let mut pending = self.opening_pending == Some(node);
        poll_fn(|cx| {
            if std::mem::take(&mut pending) {
                cx.waker().wake_by_ref();
                Poll::Pending
            } else {
                Poll::Ready(())
            }
        })
        .await;
        if self.opening_error == Some(node) {
            return Err("open failed");
        }
        Ok(Cursor {
            backend: self,
            node,
            index: 0,
            request_started: false,
            finished: false,
            _resource: Resource(self, Event::DropCursor(node)),
        })
    }
}

struct Resource<'a>(&'a Backend, Event);

impl Drop for Resource<'_> {
    fn drop(&mut self) {
        self.0.record(self.1);
    }
}

struct Cursor<'a> {
    backend: &'a Backend,
    node: usize,
    index: usize,
    request_started: bool,
    finished: bool,
    _resource: Resource<'a>,
}

impl AsyncCursor for Cursor<'_> {
    type Item = usize;
    type Error = &'static str;

    async fn next(&mut self) -> Result<Option<Self::Item>, Self::Error> {
        if self.finished {
            return Ok(None);
        }
        poll_fn(|cx| {
            if !std::mem::replace(&mut self.request_started, true) {
                self.backend.record(Event::Read(self.node, self.index));
                if self.backend.read_pending == Some((self.node, self.index)) {
                    cx.waker().wake_by_ref();
                    return Poll::Pending;
                }
            }
            Poll::Ready(())
        })
        .await;
        if self.backend.read_error == Some((self.node, self.index)) {
            self.finished = true;
            return Err("read failed");
        }
        let neighbors: &[usize] = match self.node {
            0 => &[1, 2],
            1 => &[3],
            _ => &[],
        };
        let item = neighbors.get(self.index).copied();
        self.index += 1;
        self.request_started = false;
        self.finished = item.is_none();
        Ok(item)
    }
}

// One poll, then drop the caller's Future even when the result is Pending.
fn poll_once<F: Future + Send>(future: F) -> Poll<F::Output> {
    std::pin::pin!(future).poll(&mut Context::from_waker(Waker::noop()))
}

#[test]
fn bfs_constructor_binds_original_view_without_opening() {
    let backend = Backend::default();
    let bfs = AsyncBfs::new(&backend, 0);
    assert!(std::ptr::eq(bfs.view(), &backend));
    assert!(backend.take_events().is_empty());
}

#[test]
fn dfs_constructor_binds_original_view_without_opening() {
    let backend = Backend::default();
    let dfs = AsyncDfs::new(&backend, 0);
    assert!(std::ptr::eq(dfs.view(), &backend));
    assert!(backend.take_events().is_empty());
}

#[test]
fn bfs_resumes_same_opening_and_cursor_and_finishes_expansion_before_delivery() {
    use Event::*;
    let backend = Backend {
        opening_pending: Some(0),
        read_pending: Some((0, 1)),
        ..Backend::default()
    };
    let mut bfs = AsyncBfs::new(&backend, 0);
    assert_eq!(poll_once(bfs.next()), Poll::Pending);
    assert_eq!(backend.take_events(), [Open(0)]);
    assert_eq!(poll_once(bfs.next()), Poll::Pending);
    assert_eq!(
        backend.take_events(),
        [DropOpening(0), Read(0, 0), Read(0, 1)]
    );
    assert_eq!(poll_once(bfs.next()), Poll::Ready(Ok(Some(0))));
    assert_eq!(backend.take_events(), [Read(0, 2), DropCursor(0)]);
    for expected in [Some(1), Some(2), Some(3), None, None] {
        assert_eq!(poll_once(bfs.next()), Poll::Ready(Ok(expected)));
    }
}

#[test]
fn bfs_reports_first_error_once_and_releases_active_resource() {
    use Event::*;
    let cases = [
        (
            Backend {
                opening_error: Some(0),
                ..Backend::default()
            },
            "open failed",
            vec![Open(0), DropOpening(0)],
        ),
        (
            Backend {
                read_error: Some((0, 1)),
                ..Backend::default()
            },
            "read failed",
            vec![
                Open(0),
                DropOpening(0),
                Read(0, 0),
                Read(0, 1),
                DropCursor(0),
            ],
        ),
    ];
    for (backend, error, events) in cases {
        let mut bfs = AsyncBfs::new(&backend, 0);
        assert_eq!(poll_once(bfs.next()), Poll::Ready(Err(error)));
        assert_eq!(backend.take_events(), events);
        assert_eq!(poll_once(bfs.next()), Poll::Ready(Ok(None)));
        assert_eq!(poll_once(bfs.next()), Poll::Ready(Ok(None)));
        assert!(backend.take_events().is_empty());
    }
}

#[test]
fn bfs_drop_releases_pending_opening_or_reading() {
    use Event::*;
    let cases = [
        (
            Backend {
                opening_pending: Some(0),
                ..Backend::default()
            },
            vec![Open(0)],
            DropOpening(0),
        ),
        (
            Backend {
                read_pending: Some((0, 0)),
                ..Backend::default()
            },
            vec![Open(0), DropOpening(0), Read(0, 0)],
            DropCursor(0),
        ),
    ];
    for (backend, before, after) in cases {
        let mut bfs = AsyncBfs::new(&backend, 0);
        assert_eq!(poll_once(bfs.next()), Poll::Pending);
        assert_eq!(backend.take_events(), before);
        drop(bfs);
        assert_eq!(backend.take_events(), [after]);
    }
}

#[test]
fn dfs_resumes_child_opening_and_cursor_without_reading_child_before_delivery() {
    use Event::*;
    let backend = Backend {
        opening_pending: Some(1),
        read_pending: Some((1, 0)),
        ..Backend::default()
    };
    let mut dfs = AsyncDfs::new(&backend, 0);
    assert_eq!(poll_once(dfs.next()), Poll::Ready(Ok(Some(0))));
    assert_eq!(backend.take_events(), [Open(0), DropOpening(0)]);
    assert_eq!(poll_once(dfs.next()), Poll::Pending);
    assert_eq!(backend.take_events(), [Read(0, 0), Open(1)]);
    assert_eq!(poll_once(dfs.next()), Poll::Ready(Ok(Some(1))));
    assert_eq!(backend.take_events(), [DropOpening(1)]);
    assert_eq!(poll_once(dfs.next()), Poll::Pending);
    assert_eq!(backend.take_events(), [Read(1, 0)]);
    assert_eq!(poll_once(dfs.next()), Poll::Ready(Ok(Some(3))));
    assert_eq!(backend.take_events(), [Open(3), DropOpening(3)]);
    assert_eq!(poll_once(dfs.next()), Poll::Ready(Ok(Some(2))));
    assert_eq!(
        backend.take_events(),
        [
            Read(3, 0),
            DropCursor(3),
            Read(1, 1),
            DropCursor(1),
            Read(0, 1),
            Open(2),
            DropOpening(2),
        ]
    );
    assert_eq!(poll_once(dfs.next()), Poll::Ready(Ok(None)));
    assert_eq!(
        backend.take_events(),
        [Read(2, 0), DropCursor(2), Read(0, 2), DropCursor(0)]
    );
    assert_eq!(poll_once(dfs.next()), Poll::Ready(Ok(None)));
    assert!(backend.take_events().is_empty());
}

#[test]
fn dfs_reports_first_error_once_and_releases_all_frames() {
    use Event::*;
    let cases = [
        (
            Backend {
                opening_error: Some(1),
                ..Backend::default()
            },
            "open failed",
            vec![Read(0, 0), Open(1), DropOpening(1)],
            vec![0],
        ),
        (
            Backend {
                read_error: Some((1, 0)),
                ..Backend::default()
            },
            "read failed",
            vec![Read(1, 0)],
            vec![0, 1],
        ),
    ];
    for (backend, error, expected_reads, expected_drops) in cases {
        let mut dfs = AsyncDfs::new(&backend, 0);
        assert_eq!(poll_once(dfs.next()), Poll::Ready(Ok(Some(0))));
        if backend.read_error.is_some() {
            assert_eq!(poll_once(dfs.next()), Poll::Ready(Ok(Some(1))));
        }
        backend.take_events();
        assert_eq!(poll_once(dfs.next()), Poll::Ready(Err(error)));
        let (drops, reads): (Vec<_>, Vec<_>) = backend
            .take_events()
            .into_iter()
            .partition(|event| matches!(event, DropCursor(_)));
        assert_eq!(reads, expected_reads);
        let mut dropped_nodes: Vec<_> = drops
            .into_iter()
            .filter_map(|event| match event {
                DropCursor(node) => Some(node),
                _ => None,
            })
            .collect();
        dropped_nodes.sort_unstable();
        assert_eq!(dropped_nodes, expected_drops);
        assert_eq!(poll_once(dfs.next()), Poll::Ready(Ok(None)));
        assert_eq!(poll_once(dfs.next()), Poll::Ready(Ok(None)));
        assert!(backend.take_events().is_empty());
    }
}

#[test]
fn dfs_drop_releases_pending_child_opening_and_ancestor_cursor() {
    use Event::*;
    let backend = Backend {
        opening_pending: Some(1),
        ..Backend::default()
    };
    let mut dfs = AsyncDfs::new(&backend, 0);
    assert_eq!(poll_once(dfs.next()), Poll::Ready(Ok(Some(0))));
    backend.take_events();
    assert_eq!(poll_once(dfs.next()), Poll::Pending);
    assert_eq!(backend.take_events(), [Read(0, 0), Open(1)]);
    drop(dfs);
    let events = backend.take_events();
    assert_eq!(events.len(), 2);
    assert!(events.contains(&DropCursor(0)));
    assert!(events.contains(&DropOpening(1)));
}
