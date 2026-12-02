//! 异步边过滤搜索设计桩。
use super::*;

impl<'a, R, F> AsyncFilteredEdges<'a, R, F> {
    pub(crate) fn from_candidates(cursor: R, predicate: &'a F) -> Self {
        Self {
            active: Some(cursor),
            predicate,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{
        collections::VecDeque,
        future::poll_fn,
        pin::pin,
        sync::{Arc, Mutex},
        task::{Context, Poll, Waker},
    };

    enum Step {
        Id(u8),
        Pause,
        Error,
    }

    struct ScriptedCursor {
        steps: VecDeque<Step>,
        dropped: Arc<Mutex<bool>>,
    }

    impl Drop for ScriptedCursor {
        fn drop(&mut self) {
            *self.dropped.lock().unwrap() = true;
        }
    }

    impl AsyncCursor for ScriptedCursor {
        type Item = u8;
        type Error = &'static str;

        fn next(&mut self) -> impl Future<Output = Result<Option<u8>, Self::Error>> + Send {
            poll_fn(|cx| match self.steps.pop_front() {
                Some(Step::Id(id)) => Poll::Ready(Ok(Some(id))),
                Some(Step::Pause) => {
                    cx.waker().wake_by_ref();
                    Poll::Pending
                }
                Some(Step::Error) => Poll::Ready(Err("read failed")),
                None => Poll::Ready(Ok(None)),
            })
        }
    }

    #[test]
    fn resumes_after_pending_and_releases_underlying_cursor_on_first_error() {
        let dropped = Arc::new(Mutex::new(false));
        let visited = Mutex::new(Vec::new());
        let predicate = |id| {
            visited.lock().unwrap().push(id);
            id % 2 == 0
        };
        let mut cursor = AsyncFilteredEdges {
            active: Some(ScriptedCursor {
                steps: [
                    Step::Id(1),
                    Step::Pause,
                    Step::Id(2),
                    Step::Error,
                    Step::Id(4),
                ]
                .into(),
                dropped: Arc::clone(&dropped),
            }),
            predicate: &predicate,
        };
        let mut cx = Context::from_waker(Waker::noop());
        {
            let mut pending = pin!(AsyncCursor::next(&mut cursor));
            assert_eq!(pending.as_mut().poll(&mut cx), Poll::Pending);
        }
        assert_eq!(
            pin!(AsyncCursor::next(&mut cursor)).poll(&mut cx),
            Poll::Ready(Ok(Some(2)))
        );
        assert_eq!(
            pin!(AsyncCursor::next(&mut cursor)).poll(&mut cx),
            Poll::Ready(Err("read failed"))
        );
        assert!(*dropped.lock().unwrap());
        assert_eq!(
            pin!(AsyncCursor::next(&mut cursor)).poll(&mut cx),
            Poll::Ready(Ok(None))
        );
        assert_eq!(*visited.lock().unwrap(), [1, 2]);
    }
}
impl<R, F> AsyncFilteredEdges<'_, R, F>
where
    R: AsyncCursor,
    R::Item: Copy + Send,
    F: Fn(R::Item) -> bool + Sync,
{
    pub(super) async fn next_inner(&mut self) -> Result<Option<R::Item>, R::Error> {
        while let Some(cursor) = self.active.as_mut() {
            match cursor.next().await {
                Ok(Some(id)) if (self.predicate)(id) => return Ok(Some(id)),
                Ok(Some(_)) => continue,
                terminal => {
                    self.active = None;
                    return terminal;
                }
            }
        }
        Ok(None)
    }
}
impl<G, F> EdgeFiltered<G, F> {
    pub(super) fn async_filtered_search_nodes_inner<'a, 'q, Q: ?Sized>(
        &'a self,
        condition: &'a SelectionIndependent<'q, Q>,
    ) -> impl Future<Output = Result<G::Cursor<'a>, G::Error>> + Send + 'a
    where
        G: AsyncNodeSearch<Q>,
        F: Fn(G::EdgeId) -> bool + Sync,
        Q: 'a,
        'q: 'a,
    {
        self.filter_parts().0.search_nodes(condition.condition())
    }
}
impl<G, F> EdgeFiltered<G, F> {
    pub(super) fn async_filtered_search_edges_inner<'a, 'q, Q: ?Sized>(
        &'a self,
        condition: &'a SelectionIndependent<'q, Q>,
    ) -> impl Future<Output = Result<AsyncFilteredEdges<'a, G::Cursor<'a>, F>, G::Error>> + Send + 'a
    where
        G: AsyncEdgeSearch<Q>,
        F: Fn(G::EdgeId) -> bool + Sync,
        G::EdgeId: Send,
        Q: 'a,
        'q: 'a,
    {
        let (graph, predicate) = self.filter_parts();
        let pending = graph.search_edges(condition.condition());
        async move {
            Ok(AsyncFilteredEdges::from_candidates(
                pending.await?,
                predicate,
            ))
        }
    }
}
impl<G, F> EdgeFiltered<G, F> {
    pub(super) fn async_filtered_search_adjacent_edges_inner<'a, 'q, Q: ?Sized>(
        &'a self,
        anchor: G::NodeId,
        direction: EdgeDirection,
        condition: &'a SelectionIndependent<'q, Q>,
    ) -> impl Future<Output = Result<AsyncFilteredEdges<'a, G::Cursor<'a>, F>, G::Error>> + Send + 'a
    where
        G: AsyncAdjacentEdgeSearch<Q>,
        F: Fn(G::EdgeId) -> bool + Sync,
        G::EdgeId: Send,
        Q: 'a,
        'q: 'a,
    {
        let (graph, predicate) = self.filter_parts();
        let pending = graph.search_adjacent_edges(anchor, direction, condition.condition());
        async move {
            Ok(AsyncFilteredEdges::from_candidates(
                pending.await?,
                predicate,
            ))
        }
    }
}
