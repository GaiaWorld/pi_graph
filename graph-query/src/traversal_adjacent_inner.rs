//! 逐锚点推进邻接条件搜索。
use super::*;
use graph_core::AsyncCursor;

fn consume_match(remaining: &mut Option<usize>) -> bool {
    if let Some(count) = remaining {
        *count -= 1;
        *count == 0
    } else {
        false
    }
}
impl<'g, G, Q, T, F> AdjacentEdges<'g, G, Q, T, F>
where
    G: AdjacentEdgeSearch<Q> + ?Sized + 'g,
    Q: ?Sized + 'g,
    T: Traversal,
{
    pub(super) fn limit_per_anchor_inner(mut self, limit: usize) -> Self {
        self.limit = Some(limit);
        self
    }
}

impl<'g, G, Q, T, F> AsyncAdjacentEdges<'g, G, Q, T, F>
where
    G: AsyncAdjacentEdgeSearch<Q> + ?Sized + 'g,
    Q: ?Sized + 'g,
    T: AsyncTraversal,
{
    pub(super) fn limit_per_anchor_inner(mut self, limit: usize) -> Self {
        self.limit = Some(limit);
        self
    }
}
pub(super) fn edges<'g, G, Q, T, E>(
    upstream: T,
    direction: EdgeDirection,
    query: &'g Q,
) -> AdjacentEdges<'g, G, Q, T, fn(E) -> E>
where
    G: AdjacentEdgeSearch<Q, Error = E> + ?Sized + 'g,
    Q: ?Sized + 'g,
    T: Traversal<Position = NodePosition<G::NodeId>, Error = TraversalError<E>>
        + TraversalView<'g, Graph = G>,
    T::Context: Clone,
{
    edges_with_error(
        upstream,
        direction,
        query,
        std::convert::identity as fn(E) -> E,
    )
}
pub(super) fn edges_with_error<'g, G, Q, T, F, E>(
    upstream: T,
    direction: EdgeDirection,
    query: &'g Q,
    map_error: F,
) -> AdjacentEdges<'g, G, Q, T, F>
where
    G: AdjacentEdgeSearch<Q> + ?Sized + 'g,
    Q: ?Sized + 'g,
    T: Traversal<Position = NodePosition<G::NodeId>, Error = TraversalError<E>>
        + TraversalView<'g, Graph = G>,
    T::Context: Clone,
    F: FnMut(G::Error) -> E,
{
    AdjacentEdges {
        view: upstream.view(),
        query,
        direction,
        upstream: Some(upstream),
        map_error,
        active: None,
        limit: None,
    }
}
impl<'g, G, Q, T, F, E> AdjacentEdges<'g, G, Q, T, F>
where
    G: AdjacentEdgeSearch<Q> + ?Sized + 'g,
    Q: ?Sized + 'g,
    T: Traversal<Position = NodePosition<G::NodeId>, Error = TraversalError<E>>
        + TraversalView<'g, Graph = G>,
    T::Context: Clone,
    F: FnMut(G::Error) -> E,
{
    pub(super) fn next_inner(
        &mut self,
    ) -> Result<Option<Traverser<EdgePosition<G::EdgeId>, T::Context>>, TraversalError<E>> {
        loop {
            if let Some((context, iter, remaining)) = &mut self.active {
                if let Some(id) = iter.next() {
                    let item = Traverser {
                        position: EdgePosition { id },
                        context: context.clone(),
                    };
                    if consume_match(remaining) {
                        self.active = None;
                    }
                    return Ok(Some(item));
                }
                self.active = None;
            }
            if self.limit == Some(0) {
                self.upstream = None;
            }
            let Some(upstream) = &mut self.upstream else {
                return Ok(None);
            };
            let result = upstream.next().and_then(|item| {
                item.map(|Traverser { position, context }| {
                    self.view
                        .search_adjacent_edges(position.id, self.direction, self.query)
                        .map(|iter| (context, iter, self.limit))
                        .map_err(|error| TraversalError::Execution((self.map_error)(error)))
                })
                .transpose()
            });
            match result {
                Ok(Some(active)) => self.active = Some(active),
                terminal => {
                    self.upstream = None;
                    return terminal.map(|_| None);
                }
            }
        }
    }
}
pub(super) fn async_edges<'g, G, Q, T, E>(
    upstream: T,
    direction: EdgeDirection,
    query: &'g Q,
) -> AsyncAdjacentEdges<'g, G, Q, T, fn(E) -> E>
where
    G: AsyncAdjacentEdgeSearch<Q, Error = E> + ?Sized + 'g,
    Q: ?Sized + Sync + 'g,
    T: AsyncTraversal<Position = NodePosition<G::NodeId>, Error = TraversalError<E>>
        + TraversalView<'g, Graph = G>,
    T::Context: Clone,
    G::NodeId: Send,
    G::EdgeId: Send,
{
    async_edges_with_error(
        upstream,
        direction,
        query,
        std::convert::identity as fn(E) -> E,
    )
}
pub(super) fn async_edges_with_error<'g, G, Q, T, F, E>(
    upstream: T,
    direction: EdgeDirection,
    query: &'g Q,
    map_error: F,
) -> AsyncAdjacentEdges<'g, G, Q, T, F>
where
    G: AsyncAdjacentEdgeSearch<Q> + ?Sized + 'g,
    Q: ?Sized + Sync + 'g,
    T: AsyncTraversal<Position = NodePosition<G::NodeId>, Error = TraversalError<E>>
        + TraversalView<'g, Graph = G>,
    T::Context: Clone,
    F: FnMut(G::Error) -> E + Send,
    G::NodeId: Send,
    G::EdgeId: Send,
{
    AsyncAdjacentEdges {
        view: upstream.view(),
        query,
        direction,
        upstream: Some(upstream),
        map_error,
        step: AdjacentStep::Ready,
        limit: None,
    }
}
impl<'g, G, Q, T, F, E> AsyncAdjacentEdges<'g, G, Q, T, F>
where
    G: AsyncAdjacentEdgeSearch<Q> + ?Sized + 'g,
    Q: ?Sized + Sync + 'g,
    T: AsyncTraversal<Position = NodePosition<G::NodeId>, Error = TraversalError<E>>
        + TraversalView<'g, Graph = G>,
    T::Context: Clone,
    F: FnMut(G::Error) -> E + Send,
    G::NodeId: Send,
    G::EdgeId: Send,
{
    pub(super) async fn next_inner(
        &mut self,
    ) -> Result<Option<Traverser<EdgePosition<G::EdgeId>, T::Context>>, TraversalError<E>> {
        let terminal = loop {
            match &mut self.step {
                AdjacentStep::Ready => {
                    if self.limit == Some(0) {
                        break Ok(None);
                    }
                    let Some(upstream) = &mut self.upstream else {
                        break Ok(None);
                    };
                    match upstream.next().await {
                        Ok(Some(Traverser { position, context })) => {
                            let pending = Box::pin(self.view.search_adjacent_edges(
                                position.id,
                                self.direction,
                                self.query,
                            ));
                            self.step = AdjacentStep::Opening {
                                context,
                                pending,
                                remaining: self.limit,
                            };
                        }
                        terminal => break terminal.map(|_| None),
                    }
                }
                AdjacentStep::Opening { pending, .. } => match pending.as_mut().await {
                    Ok(cursor) => {
                        let AdjacentStep::Opening {
                            context, remaining, ..
                        } = std::mem::replace(&mut self.step, AdjacentStep::Ready)
                        else {
                            unreachable!()
                        };
                        self.step = AdjacentStep::Reading {
                            context,
                            cursor,
                            remaining,
                        };
                    }
                    Err(error) => break Err(TraversalError::Execution((self.map_error)(error))),
                },
                AdjacentStep::Reading {
                    context,
                    cursor,
                    remaining,
                } => match cursor.next().await {
                    Ok(Some(id)) => {
                        let item = Traverser {
                            position: EdgePosition { id },
                            context: context.clone(),
                        };
                        if consume_match(remaining) {
                            self.step = AdjacentStep::Ready;
                        }
                        return Ok(Some(item));
                    }
                    Ok(None) => self.step = AdjacentStep::Ready,
                    Err(error) => break Err(TraversalError::Execution((self.map_error)(error))),
                },
                AdjacentStep::Finished => return Ok(None),
            }
        };
        self.step = AdjacentStep::Finished;
        self.upstream = None;
        terminal
    }
}
