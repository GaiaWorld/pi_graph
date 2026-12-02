//! 拥有元素的 await 转换执行。
use super::*;
pub(super) fn await_node_context<'g, G, T, F, M, U, D, E>(
    upstream: T,
    callback: F,
    map_error: M,
) -> AwaitNodeContext<'g, G, T, F, M, U>
where
    G: AsyncNodeAccess + ?Sized + 'g,
    T: AsyncTraversal<Position = NodePosition<G::NodeId>, Error = TraversalError<E>>
        + TraversalView<'g, Graph = G>,
    G::NodeId: Send,
    F: FnMut(G::NodeRef<'g>, T::Context) -> U + Send,
    U: Future<Output = Result<Option<D>, E>> + Send,
    D: Send,
    M: FnMut(G::Error) -> E + Send,
{
    AwaitNodeContext {
        view: upstream.view(),
        active: Some((upstream, callback)),
        map_error,
        step: AwaitReadStep::Ready,
    }
}
impl<'g, G, T, F, M, U, D, E> AwaitNodeContext<'g, G, T, F, M, U>
where
    G: AsyncNodeAccess + ?Sized + 'g,
    T: AsyncTraversal<Position = NodePosition<G::NodeId>, Error = TraversalError<E>>
        + TraversalView<'g, Graph = G>,
    G::NodeId: Send,
    F: FnMut(G::NodeRef<'g>, T::Context) -> U + Send,
    U: Future<Output = Result<Option<D>, E>> + Send,
    D: Send,
    M: FnMut(G::Error) -> E + Send,
{
    pub(super) async fn next_inner(
        &mut self,
    ) -> Result<Option<Traverser<NodePosition<G::NodeId>, D>>, TraversalError<E>> {
        let view = self.view;
        next_await_read(
            &mut self.active,
            &mut self.step,
            &mut self.map_error,
            |position| view.node(position.id),
            || TraversalError::MissingNode,
        )
        .await
    }
}

async fn next_await_read<'g, T, F, M, P, R, B, U, D, E, Read, Pending>(
    active: &mut Option<(T, F)>,
    step: &mut AwaitReadStep<'g, P, T::Context, R, B, U>,
    map_error: &mut M,
    read: Read,
    missing: fn() -> TraversalError<E>,
) -> Result<Option<Traverser<P, D>>, TraversalError<E>>
where
    T: AsyncTraversal<Position = P, Error = TraversalError<E>>,
    F: FnMut(R, T::Context) -> U,
    M: FnMut(B) -> E,
    U: Future<Output = Result<Option<D>, E>>,
    Read: Fn(P) -> Pending,
    P: Copy,
    Pending: Future<Output = Result<Option<R>, B>> + Send + 'g,
{
    let terminal = loop {
        let Some((upstream, callback)) = active else {
            return Ok(None);
        };
        match step {
            AwaitReadStep::Ready => match upstream.next().await {
                Ok(Some(item)) => {
                    let pending = Box::pin(read(item.position));
                    *step = AwaitReadStep::Reading { item, pending };
                }
                terminal => break terminal.map(|_| None),
            },
            AwaitReadStep::Reading { pending, .. } => match pending.as_mut().await {
                Ok(Some(reference)) => {
                    let AwaitReadStep::Reading { item, .. } =
                        std::mem::replace(step, AwaitReadStep::Ready)
                    else {
                        unreachable!()
                    };
                    *step = AwaitReadStep::Applying {
                        position: item.position,
                        operation: Box::pin(callback(reference, item.context)),
                    };
                }
                Ok(None) => break Err(missing()),
                Err(error) => break Err(TraversalError::Execution(map_error(error))),
            },
            AwaitReadStep::Applying {
                position,
                operation,
            } => {
                let result = operation.as_mut().await;
                let position = *position;
                // Drop the completed operation (including any owned guard) before delivery.
                *step = AwaitReadStep::Ready;
                match result {
                    Ok(Some(context)) => return Ok(Some(Traverser { position, context })),
                    Ok(None) => continue,
                    Err(error) => break Err(TraversalError::Execution(error)),
                }
            }
            AwaitReadStep::Finished => return Ok(None),
        }
    };
    *step = AwaitReadStep::Finished;
    *active = None;
    terminal
}
pub(super) fn await_edge_context<'g, G, T, F, M, U, D, E>(
    upstream: T,
    callback: F,
    map_error: M,
) -> AwaitEdgeContext<'g, G, T, F, M, U>
where
    G: AsyncEdgeAccess + ?Sized + 'g,
    T: AsyncTraversal<Position = EdgePosition<G::EdgeId>, Error = TraversalError<E>>
        + TraversalView<'g, Graph = G>,
    G::EdgeId: Send,
    F: FnMut(G::EdgeRef<'g>, T::Context) -> U + Send,
    U: Future<Output = Result<Option<D>, E>> + Send,
    D: Send,
    M: FnMut(G::Error) -> E + Send,
{
    AwaitEdgeContext {
        view: upstream.view(),
        active: Some((upstream, callback)),
        map_error,
        step: AwaitReadStep::Ready,
    }
}
impl<'g, G, T, F, M, U, D, E> AwaitEdgeContext<'g, G, T, F, M, U>
where
    G: AsyncEdgeAccess + ?Sized + 'g,
    T: AsyncTraversal<Position = EdgePosition<G::EdgeId>, Error = TraversalError<E>>
        + TraversalView<'g, Graph = G>,
    G::EdgeId: Send,
    F: FnMut(G::EdgeRef<'g>, T::Context) -> U + Send,
    U: Future<Output = Result<Option<D>, E>> + Send,
    D: Send,
    M: FnMut(G::Error) -> E + Send,
{
    pub(super) async fn next_inner(
        &mut self,
    ) -> Result<Option<Traverser<EdgePosition<G::EdgeId>, D>>, TraversalError<E>> {
        let view = self.view;
        next_await_read(
            &mut self.active,
            &mut self.step,
            &mut self.map_error,
            |position| view.edge(position.id),
            || TraversalError::MissingEdge,
        )
        .await
    }
}
