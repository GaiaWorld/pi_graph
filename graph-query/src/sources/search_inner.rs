//! 条件搜索起点的惰性准备、推进和终止。
use super::*;
use graph_core::AsyncCursor;

impl<I: Iterator> SearchStep<I> {
    fn next_id<E>(
        &mut self,
        open: impl FnOnce() -> Result<I, E>,
    ) -> Result<Option<I::Item>, TraversalError<E>> {
        if matches!(self, Self::New) {
            *self = Self::Finished;
            *self = Self::Reading {
                iter: open().map_err(TraversalError::Execution)?,
            };
        }
        let Self::Reading { iter } = self else {
            return Ok(None);
        };
        let item = iter.next();
        if item.is_none() {
            *self = Self::Finished;
        }
        Ok(item)
    }
}

impl<'g, R: AsyncCursor<Error = E>, E> AsyncSearchStep<'g, R, E> {
    async fn next_id<F>(
        &mut self,
        open: impl FnOnce() -> F + Send,
    ) -> Result<Option<R::Item>, TraversalError<E>>
    where
        F: Future<Output = Result<R, E>> + Send + 'g,
    {
        if matches!(self, Self::New) {
            *self = Self::Opening {
                pending: Box::pin(open()),
            };
        }
        if let Self::Opening { pending } = self {
            match pending.as_mut().await {
                Ok(cursor) => *self = Self::Reading { cursor },
                Err(error) => {
                    *self = Self::Finished;
                    return Err(TraversalError::Execution(error));
                }
            }
        }
        let Self::Reading { cursor } = self else {
            return Ok(None);
        };
        let item = cursor.next().await;
        if !matches!(item, Ok(Some(_))) {
            *self = Self::Finished;
        }
        item.map_err(TraversalError::Execution)
    }
}
pub(super) fn nodes_by_query<'g, G, Q>(view: &'g G, query: &'g Q) -> NodeSearchSource<'g, G, Q>
where
    G: NodeSearch<Q> + ?Sized + 'g,
    Q: ?Sized + 'g,
{
    NodeSearchSource {
        view,
        query,
        step: SearchStep::New,
    }
}
impl<'g, G, Q> NodeSearchSource<'g, G, Q>
where
    G: NodeSearch<Q> + ?Sized + 'g,
    Q: ?Sized + 'g,
{
    pub(super) fn next_inner(
        &mut self,
    ) -> Result<Option<Traverser<NodePosition<G::NodeId>>>, TraversalError<G::Error>> {
        self.step
            .next_id(|| self.view.search_nodes(self.query))
            .map(|id| {
                id.map(|id| Traverser {
                    position: NodePosition { id },
                    context: (),
                })
            })
    }
}
pub(super) fn async_nodes_by_query<'g, G, Q>(
    view: &'g G,
    query: &'g Q,
) -> AsyncNodeSearchSource<'g, G, Q>
where
    G: AsyncNodeSearch<Q> + ?Sized + 'g,
    Q: ?Sized + Sync + 'g,
{
    AsyncNodeSearchSource {
        view,
        query,
        step: AsyncSearchStep::New,
    }
}
impl<'g, G, Q> AsyncNodeSearchSource<'g, G, Q>
where
    G: AsyncNodeSearch<Q> + ?Sized + 'g,
    Q: ?Sized + Sync + 'g,
{
    pub(super) async fn next_inner(
        &mut self,
    ) -> Result<Option<Traverser<NodePosition<G::NodeId>>>, TraversalError<G::Error>> {
        self.step
            .next_id(|| self.view.search_nodes(self.query))
            .await
            .map(|id| {
                id.map(|id| Traverser {
                    position: NodePosition { id },
                    context: (),
                })
            })
    }
}
pub(super) fn edges_by_query<'g, G, Q>(view: &'g G, query: &'g Q) -> EdgeSearchSource<'g, G, Q>
where
    G: EdgeSearch<Q> + ?Sized + 'g,
    Q: ?Sized + 'g,
{
    EdgeSearchSource {
        view,
        query,
        step: SearchStep::New,
    }
}
impl<'g, G, Q> EdgeSearchSource<'g, G, Q>
where
    G: EdgeSearch<Q> + ?Sized + 'g,
    Q: ?Sized + 'g,
{
    pub(super) fn next_inner(
        &mut self,
    ) -> Result<Option<Traverser<EdgePosition<G::EdgeId>>>, TraversalError<G::Error>> {
        self.step
            .next_id(|| self.view.search_edges(self.query))
            .map(|id| {
                id.map(|id| Traverser {
                    position: EdgePosition { id },
                    context: (),
                })
            })
    }
}
pub(super) fn async_edges_by_query<'g, G, Q>(
    view: &'g G,
    query: &'g Q,
) -> AsyncEdgeSearchSource<'g, G, Q>
where
    G: AsyncEdgeSearch<Q> + ?Sized + 'g,
    Q: ?Sized + Sync + 'g,
{
    AsyncEdgeSearchSource {
        view,
        query,
        step: AsyncSearchStep::New,
    }
}
impl<'g, G, Q> AsyncEdgeSearchSource<'g, G, Q>
where
    G: AsyncEdgeSearch<Q> + ?Sized + 'g,
    Q: ?Sized + Sync + 'g,
{
    pub(super) async fn next_inner(
        &mut self,
    ) -> Result<Option<Traverser<EdgePosition<G::EdgeId>>>, TraversalError<G::Error>> {
        self.step
            .next_id(|| self.view.search_edges(self.query))
            .await
            .map(|id| {
                id.map(|id| Traverser {
                    position: EdgePosition { id },
                    context: (),
                })
            })
    }
}
