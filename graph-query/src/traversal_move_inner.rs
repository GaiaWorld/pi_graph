//! 出边展开与端点移动的执行芯。
use super::*;

pub(super) fn async_out_edges_with_error<'g, G, T, F, E>(
    upstream: T,
    map_error: F,
) -> AsyncEdges<'g, G, T, G::Cursor<'g>, F>
where
    G: AsyncOutEdges + ?Sized + 'g,
    G::NodeId: Send,
    G::EdgeId: Send,
    T: TraversalView<'g, Graph = G>
        + AsyncTraversal<Position = NodePosition<G::NodeId>, Error = TraversalError<E>>,
    F: FnMut(<G as AsyncOutEdges>::Error) -> E + Send,
    T::Context: Clone,
{
    let view = upstream.view();
    AsyncEdges {
        view,
        upstream: Some(upstream),
        step: EdgeStep::Ready,
        map_error,
        open: Box::new(move |node| Box::pin(view.out_edges(node))),
    }
}
pub(super) fn async_in_edges_with_error<'g, G, T, F, E>(
    upstream: T,
    map_error: F,
) -> AsyncEdges<'g, G, T, G::Cursor<'g>, F>
where
    G: AsyncInEdges + ?Sized + 'g,
    G::NodeId: Send,
    G::EdgeId: Send,
    T: TraversalView<'g, Graph = G>
        + AsyncTraversal<Position = NodePosition<G::NodeId>, Error = TraversalError<E>>,
    F: FnMut(<G as AsyncInEdges>::Error) -> E + Send,
    T::Context: Clone,
{
    let view = upstream.view();
    AsyncEdges {
        view,
        upstream: Some(upstream),
        step: EdgeStep::Ready,
        map_error,
        open: Box::new(move |node| Box::pin(view.in_edges(node))),
    }
}
pub(super) fn async_source_with_error<'g, G, T, F, E>(
    upstream: T,
    map_error: F,
) -> AsyncEndpoint<'g, G, T, F>
where
    G: AsyncEdgeEndpoints + ?Sized + 'g,
    G::NodeId: Send,
    G::EdgeId: Send,
    T: TraversalView<'g, Graph = G>
        + AsyncTraversal<Position = EdgePosition<G::EdgeId>, Error = TraversalError<E>>,
    F: FnMut(<G as AsyncEdgeEndpoints>::Error) -> E + Send,
{
    AsyncEndpoint {
        view: upstream.view(),
        upstream: Some(upstream),
        step: EndpointStep::Ready,
        use_source: true,
        map_error,
    }
}
pub(super) fn async_target_with_error<'g, G, T, F, E>(
    upstream: T,
    map_error: F,
) -> AsyncEndpoint<'g, G, T, F>
where
    G: AsyncEdgeEndpoints + ?Sized + 'g,
    G::NodeId: Send,
    G::EdgeId: Send,
    T: TraversalView<'g, Graph = G>
        + AsyncTraversal<Position = EdgePosition<G::EdgeId>, Error = TraversalError<E>>,
    F: FnMut(<G as AsyncEdgeEndpoints>::Error) -> E + Send,
{
    AsyncEndpoint {
        view: upstream.view(),
        upstream: Some(upstream),
        step: EndpointStep::Ready,
        use_source: false,
        map_error,
    }
}

impl<'g, G, T, J, E> Edges<'g, G, T, J>
where
    G: GraphBase + ?Sized + 'g,
    T: Traversal<Position = NodePosition<G::NodeId>, Error = TraversalError<E>>,
    T::Context: Clone,
    J: Iterator<Item = G::EdgeId>,
{
    pub(super) fn next_inner(
        &mut self,
    ) -> Result<Option<Traverser<EdgePosition<G::EdgeId>, T::Context>>, TraversalError<E>> {
        loop {
            if let Some((context, edges)) = &mut self.active {
                if let Some(id) = edges.next() {
                    return Ok(Some(Traverser {
                        position: EdgePosition { id },
                        context: context.clone(),
                    }));
                }
                self.active = None;
            }
            let Some(upstream) = &mut self.upstream else {
                return Ok(None);
            };
            match upstream.next() {
                Ok(Some(Traverser { position, context })) => {
                    self.active = Some((context, (self.open)(position.id)));
                }
                terminal => {
                    self.upstream = None;
                    return terminal.map(|_| None);
                }
            }
        }
    }
}
impl<'g, G, T, E> Endpoint<'g, G, T>
where
    G: EdgeEndpoints + ?Sized + 'g,
    T: Traversal<Position = EdgePosition<G::EdgeId>, Error = TraversalError<E>>,
{
    pub(super) fn next_inner(
        &mut self,
    ) -> Result<Option<Traverser<NodePosition<G::NodeId>, T::Context>>, TraversalError<E>> {
        let Some(upstream) = &mut self.upstream else {
            return Ok(None);
        };
        let result = upstream.next().and_then(|item| {
            item.map(|Traverser { position, context }| {
                let (source, target) = self
                    .view
                    .endpoints(position.id)
                    .ok_or(TraversalError::MissingEdgeEndpoints)?;
                let id = if self.use_source { source } else { target };
                Ok(Traverser {
                    position: NodePosition { id },
                    context,
                })
            })
            .transpose()
        });
        if !matches!(result, Ok(Some(_))) {
            self.upstream = None;
        }
        result
    }
}
impl<'g, G, T, R, F, E> AsyncEdges<'g, G, T, R, F>
where
    G: GraphBase + Sync + ?Sized + 'g,
    G::NodeId: Send,
    G::EdgeId: Send,
    T: AsyncTraversal<Position = NodePosition<G::NodeId>, Error = TraversalError<E>>,
    F: FnMut(R::Error) -> E + Send,
    T::Context: Clone,
    R: AsyncCursor<Item = G::EdgeId>,
{
    pub(super) async fn next_inner(
        &mut self,
    ) -> Result<Option<Traverser<EdgePosition<G::EdgeId>, T::Context>>, TraversalError<E>> {
        let terminal = loop {
            match &mut self.step {
                EdgeStep::Ready => {
                    let Some(upstream) = &mut self.upstream else {
                        return Ok(None);
                    };
                    match upstream.next().await {
                        Ok(Some(Traverser { position, context })) => {
                            self.step = EdgeStep::Opening {
                                context,
                                pending: (self.open)(position.id),
                            };
                        }
                        terminal => break terminal.map(|_| None),
                    }
                }
                EdgeStep::Opening { pending, .. } => match pending.as_mut().await {
                    Ok(cursor) => {
                        let EdgeStep::Opening { context, .. } =
                            std::mem::replace(&mut self.step, EdgeStep::Ready)
                        else {
                            unreachable!()
                        };
                        self.step = EdgeStep::Reading { context, cursor };
                    }
                    Err(error) => break Err(TraversalError::Execution((self.map_error)(error))),
                },
                EdgeStep::Reading { context, cursor } => match cursor.next().await {
                    Ok(Some(id)) => {
                        return Ok(Some(Traverser {
                            position: EdgePosition { id },
                            context: context.clone(),
                        }));
                    }
                    Ok(None) => self.step = EdgeStep::Ready,
                    Err(error) => break Err(TraversalError::Execution((self.map_error)(error))),
                },
                EdgeStep::Finished => return Ok(None),
            }
        };
        self.step = EdgeStep::Finished;
        self.upstream = None;
        terminal
    }
}
impl<'g, G, T, F, E> AsyncEndpoint<'g, G, T, F>
where
    G: AsyncEdgeEndpoints + ?Sized + 'g,
    G::NodeId: Send,
    G::EdgeId: Send,
    T: AsyncTraversal<Position = EdgePosition<G::EdgeId>, Error = TraversalError<E>>,
    F: FnMut(G::Error) -> E + Send,
{
    pub(super) async fn next_inner(
        &mut self,
    ) -> Result<Option<Traverser<NodePosition<G::NodeId>, T::Context>>, TraversalError<E>> {
        loop {
            let result = match &mut self.step {
                EndpointStep::Ready => {
                    let Some(upstream) = &mut self.upstream else {
                        return Ok(None);
                    };
                    match upstream.next().await {
                        Ok(Some(Traverser { position, context })) => {
                            let pending = Box::pin(self.view.endpoints(position.id));
                            self.step = EndpointStep::Reading { context, pending };
                            continue;
                        }
                        terminal => terminal.map(|_| None),
                    }
                }
                EndpointStep::Reading { pending, .. } => match pending.as_mut().await {
                    Ok(Some((source, target))) => {
                        let EndpointStep::Reading { context, .. } =
                            std::mem::replace(&mut self.step, EndpointStep::Ready)
                        else {
                            unreachable!()
                        };
                        let id = if self.use_source { source } else { target };
                        return Ok(Some(Traverser {
                            position: NodePosition { id },
                            context,
                        }));
                    }
                    Ok(None) => Err(TraversalError::MissingEdgeEndpoints),
                    Err(error) => Err(TraversalError::Execution((self.map_error)(error))),
                },
                EndpointStep::Finished => return Ok(None),
            };
            self.step = EndpointStep::Finished;
            self.upstream = None;
            return result;
        }
    }
}

pub(super) fn out_edges<'g, G, T, E>(upstream: T) -> Edges<'g, G, T, G::OutEdges<'g>>
where
    G: OutEdges + 'g + ?Sized,
    T: TraversalView<'g, Graph = G>
        + Traversal<Position = NodePosition<G::NodeId>, Error = TraversalError<E>>,
    T::Context: Clone,
{
    let view = upstream.view();
    Edges {
        view,
        upstream: Some(upstream),
        active: None,
        open: Box::new(move |node| view.out_edges(node)),
    }
}
pub(super) fn async_out_edges<'g, G, T>(upstream: T) -> AsyncEdges<'g, G, T, G::Cursor<'g>>
where
    G: AsyncOutEdges + 'g + ?Sized,
    G::NodeId: Send,
    G::EdgeId: Send,
    T: TraversalView<'g, Graph = G>
        + AsyncTraversal<
            Position = NodePosition<G::NodeId>,
            Error = TraversalError<<G as AsyncOutEdges>::Error>,
        >,
    T::Context: Clone,
{
    let view = upstream.view();
    AsyncEdges {
        view,
        upstream: Some(upstream),
        step: EdgeStep::Ready,
        map_error: std::convert::identity,
        open: Box::new(move |node| Box::pin(view.out_edges(node))),
    }
}
pub(super) fn in_edges<'g, G, T, E>(upstream: T) -> Edges<'g, G, T, G::InEdges<'g>>
where
    G: InEdges + 'g + ?Sized,
    T: TraversalView<'g, Graph = G>
        + Traversal<Position = NodePosition<G::NodeId>, Error = TraversalError<E>>,
    T::Context: Clone,
{
    let view = upstream.view();
    Edges {
        view,
        upstream: Some(upstream),
        active: None,
        open: Box::new(move |node| view.in_edges(node)),
    }
}
pub(super) fn async_in_edges<'g, G, T>(upstream: T) -> AsyncEdges<'g, G, T, G::Cursor<'g>>
where
    G: AsyncInEdges + 'g + ?Sized,
    G::NodeId: Send,
    G::EdgeId: Send,
    T: TraversalView<'g, Graph = G>
        + AsyncTraversal<
            Position = NodePosition<G::NodeId>,
            Error = TraversalError<<G as AsyncInEdges>::Error>,
        >,
    T::Context: Clone,
{
    let view = upstream.view();
    AsyncEdges {
        view,
        upstream: Some(upstream),
        step: EdgeStep::Ready,
        map_error: std::convert::identity,
        open: Box::new(move |node| Box::pin(view.in_edges(node))),
    }
}
pub(super) fn source<'g, G, T, E>(upstream: T) -> Endpoint<'g, G, T>
where
    G: EdgeEndpoints + 'g + ?Sized,
    T: TraversalView<'g, Graph = G>
        + Traversal<Position = EdgePosition<G::EdgeId>, Error = TraversalError<E>>,
{
    Endpoint {
        view: upstream.view(),
        upstream: Some(upstream),
        use_source: true,
    }
}
pub(super) fn async_source<'g, G, T>(upstream: T) -> AsyncEndpoint<'g, G, T>
where
    G: AsyncEdgeEndpoints + 'g + ?Sized,
    G::NodeId: Send,
    G::EdgeId: Send,
    T: TraversalView<'g, Graph = G>
        + AsyncTraversal<Position = EdgePosition<G::EdgeId>, Error = TraversalError<G::Error>>,
{
    AsyncEndpoint {
        view: upstream.view(),
        upstream: Some(upstream),
        step: EndpointStep::Ready,
        use_source: true,
        map_error: std::convert::identity,
    }
}
pub(super) fn target<'g, G, T, E>(upstream: T) -> Endpoint<'g, G, T>
where
    G: EdgeEndpoints + 'g + ?Sized,
    T: TraversalView<'g, Graph = G>
        + Traversal<Position = EdgePosition<G::EdgeId>, Error = TraversalError<E>>,
{
    Endpoint {
        view: upstream.view(),
        upstream: Some(upstream),
        use_source: false,
    }
}
pub(super) fn async_target<'g, G, T>(upstream: T) -> AsyncEndpoint<'g, G, T>
where
    G: AsyncEdgeEndpoints + 'g + ?Sized,
    G::NodeId: Send,
    G::EdgeId: Send,
    T: TraversalView<'g, Graph = G>
        + AsyncTraversal<Position = EdgePosition<G::EdgeId>, Error = TraversalError<G::Error>>,
{
    AsyncEndpoint {
        view: upstream.view(),
        upstream: Some(upstream),
        step: EndpointStep::Ready,
        use_source: false,
        map_error: std::convert::identity,
    }
}
