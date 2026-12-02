//! 元素读取及共用执行步骤。
use super::*;

impl<P, C, R> ReadStep<'_, P, C, R, ()> {
    pub(in crate::elements) fn next_sync<T, F, D, E>(
        active: &mut Option<(T, F)>,
        read: impl Fn(P) -> Option<R>,
        missing: fn() -> TraversalError<E>,
        mut apply: impl FnMut(&mut F, &R, Traverser<P, C>) -> Result<Option<Traverser<P, D>>, E>,
    ) -> Result<Option<Traverser<P, D>>, TraversalError<E>>
    where
        T: Traversal<Position = P, Context = C, Error = TraversalError<E>>,
        P: Copy,
    {
        let Some((upstream, callback)) = active else {
            return Ok(None);
        };
        let terminal = loop {
            let item = match upstream.next() {
                Ok(Some(item)) => item,
                terminal => break terminal.map(|_| None),
            };
            let Some(reference) = read(item.position) else {
                break Err(missing());
            };
            let result = apply(callback, &reference, item);
            drop(reference);
            match result {
                Ok(Some(item)) => return Ok(Some(item)),
                Ok(None) => continue,
                Err(error) => break Err(TraversalError::Execution(error)),
            }
        };
        *active = None;
        terminal
    }
}

impl<'g, P, C, R, B> ReadStep<'g, P, C, R, B> {
    pub(in crate::elements) async fn next_async<T, F, D, E, Pending>(
        &mut self,
        active: &mut Option<(T, F)>,
        map_error: &mut impl FnMut(B) -> E,
        read: impl Fn(P) -> Pending,
        missing: fn() -> TraversalError<E>,
        mut apply: impl FnMut(&mut F, &R, Traverser<P, C>) -> Result<Option<Traverser<P, D>>, E>,
    ) -> Result<Option<Traverser<P, D>>, TraversalError<E>>
    where
        T: AsyncTraversal<Position = P, Context = C, Error = TraversalError<E>>,
        P: Copy,
        Pending: Future<Output = Result<Option<R>, B>> + Send + 'g,
    {
        let terminal = loop {
            let Some((upstream, callback)) = active else {
                return Ok(None);
            };
            match self {
                Self::Ready => match upstream.next().await {
                    Ok(Some(item)) => {
                        let pending = Box::pin(read(item.position));
                        *self = Self::Reading { item, pending };
                    }
                    terminal => break terminal.map(|_| None),
                },
                Self::Reading { pending, .. } => match pending.as_mut().await {
                    Ok(Some(reference)) => {
                        let Self::Reading { item, .. } = std::mem::replace(self, Self::Ready)
                        else {
                            unreachable!()
                        };
                        let result = apply(callback, &reference, item);
                        drop(reference);
                        match result {
                            Ok(Some(item)) => return Ok(Some(item)),
                            Ok(None) => continue,
                            Err(error) => break Err(TraversalError::Execution(error)),
                        }
                    }
                    Ok(None) => break Err(missing()),
                    Err(error) => break Err(TraversalError::Execution(map_error(error))),
                },
                Self::Finished => return Ok(None),
            }
        };
        *self = Self::Finished;
        *active = None;
        terminal
    }
}

fn apply_read<R, P, C, D, E>(
    callback: &mut impl FnMut(&R, C) -> Result<Option<D>, E>,
    reference: &R,
    Traverser { position, context }: Traverser<P, C>,
) -> Result<Option<Traverser<P, D>>, E> {
    callback(reference, context)
        .map(|context| context.map(|context| Traverser { position, context }))
}

pub(super) fn push_node_context<'g, G, T, F, D, E>(
    upstream: T,
    mut callback: F,
) -> crate::NodeReadContext<
    'g,
    G,
    T,
    impl FnMut(
        &<G as graph_core::NodeAccess>::NodeRef<'g>,
        T::Context,
    ) -> Result<Option<(T::Context, D)>, E>,
>
where
    G: graph_core::NodeAccess + ?Sized + 'g,
    T: Traversal<Position = crate::NodePosition<G::NodeId>, Error = crate::TraversalError<E>>
        + TraversalView<'g, Graph = G>,
    F: FnMut(&<G as graph_core::NodeAccess>::NodeRef<'g>, &T::Context) -> Result<D, E>,
{
    super::read_node_context(upstream, move |object, context| {
        let value = callback(object, &context)?;
        Ok(Some((context, value)))
    })
}

pub(super) fn mutate_node_context<'g, G, T, F, E>(
    upstream: T,
    mut callback: F,
) -> crate::NodeReadContext<
    'g,
    G,
    T,
    impl FnMut(&<G as graph_core::NodeAccess>::NodeRef<'g>, T::Context) -> Result<Option<T::Context>, E>,
>
where
    G: graph_core::NodeAccess + ?Sized + 'g,
    T: Traversal<Position = crate::NodePosition<G::NodeId>, Error = crate::TraversalError<E>>
        + TraversalView<'g, Graph = G>,
    F: FnMut(&<G as graph_core::NodeAccess>::NodeRef<'g>, &mut T::Context) -> Result<(), E>,
{
    super::read_node_context(upstream, move |object, mut context| {
        callback(object, &mut context)?;
        Ok(Some(context))
    })
}

pub(super) fn push_edge_context<'g, G, T, F, D, E>(
    upstream: T,
    mut callback: F,
) -> crate::EdgeReadContext<
    'g,
    G,
    T,
    impl FnMut(
        &<G as graph_core::EdgeAccess>::EdgeRef<'g>,
        T::Context,
    ) -> Result<Option<(T::Context, D)>, E>,
>
where
    G: graph_core::EdgeAccess + ?Sized + 'g,
    T: Traversal<Position = crate::EdgePosition<G::EdgeId>, Error = crate::TraversalError<E>>
        + TraversalView<'g, Graph = G>,
    F: FnMut(&<G as graph_core::EdgeAccess>::EdgeRef<'g>, &T::Context) -> Result<D, E>,
{
    super::read_edge_context(upstream, move |object, context| {
        let value = callback(object, &context)?;
        Ok(Some((context, value)))
    })
}

pub(super) fn mutate_edge_context<'g, G, T, F, E>(
    upstream: T,
    mut callback: F,
) -> crate::EdgeReadContext<
    'g,
    G,
    T,
    impl FnMut(&<G as graph_core::EdgeAccess>::EdgeRef<'g>, T::Context) -> Result<Option<T::Context>, E>,
>
where
    G: graph_core::EdgeAccess + ?Sized + 'g,
    T: Traversal<Position = crate::EdgePosition<G::EdgeId>, Error = crate::TraversalError<E>>
        + TraversalView<'g, Graph = G>,
    F: FnMut(&<G as graph_core::EdgeAccess>::EdgeRef<'g>, &mut T::Context) -> Result<(), E>,
{
    super::read_edge_context(upstream, move |object, mut context| {
        callback(object, &mut context)?;
        Ok(Some(context))
    })
}

pub(super) fn async_push_node_context<'g, G, T, F, D, E, M>(
    upstream: T,
    mut callback: F,
    map_error: M,
) -> crate::AsyncNodeReadContext<
    'g,
    G,
    T,
    impl FnMut(
            &<G as graph_core::AsyncNodeAccess>::NodeRef<'g>,
            T::Context,
        ) -> Result<Option<(T::Context, D)>, E>
        + Send,
    M,
>
where
    G: graph_core::AsyncNodeAccess + ?Sized + 'g,
    T: AsyncTraversal<Position = crate::NodePosition<G::NodeId>, Error = crate::TraversalError<E>>
        + TraversalView<'g, Graph = G>,
    F: FnMut(&<G as graph_core::AsyncNodeAccess>::NodeRef<'g>, &T::Context) -> Result<D, E> + Send,
    M: FnMut(<G as graph_core::AsyncNodeAccess>::Error) -> E + Send,
    G::NodeId: Send,
    D: Send,
{
    super::async_read_node_context(
        upstream,
        move |object, context| {
            let value = callback(object, &context)?;
            Ok(Some((context, value)))
        },
        map_error,
    )
}

pub(super) fn async_mutate_node_context<'g, G, T, F, E, M>(
    upstream: T,
    mut callback: F,
    map_error: M,
) -> crate::AsyncNodeReadContext<
    'g,
    G,
    T,
    impl FnMut(
            &<G as graph_core::AsyncNodeAccess>::NodeRef<'g>,
            T::Context,
        ) -> Result<Option<T::Context>, E>
        + Send,
    M,
>
where
    G: graph_core::AsyncNodeAccess + ?Sized + 'g,
    T: AsyncTraversal<Position = crate::NodePosition<G::NodeId>, Error = crate::TraversalError<E>>
        + TraversalView<'g, Graph = G>,
    F: FnMut(&<G as graph_core::AsyncNodeAccess>::NodeRef<'g>, &mut T::Context) -> Result<(), E>
        + Send,
    M: FnMut(<G as graph_core::AsyncNodeAccess>::Error) -> E + Send,
    G::NodeId: Send,
{
    super::async_read_node_context(
        upstream,
        move |object, mut context| {
            callback(object, &mut context)?;
            Ok(Some(context))
        },
        map_error,
    )
}

pub(super) fn async_push_edge_context<'g, G, T, F, D, E, M>(
    upstream: T,
    mut callback: F,
    map_error: M,
) -> crate::AsyncEdgeReadContext<
    'g,
    G,
    T,
    impl FnMut(
            &<G as graph_core::AsyncEdgeAccess>::EdgeRef<'g>,
            T::Context,
        ) -> Result<Option<(T::Context, D)>, E>
        + Send,
    M,
>
where
    G: graph_core::AsyncEdgeAccess + ?Sized + 'g,
    T: AsyncTraversal<Position = crate::EdgePosition<G::EdgeId>, Error = crate::TraversalError<E>>
        + TraversalView<'g, Graph = G>,
    F: FnMut(&<G as graph_core::AsyncEdgeAccess>::EdgeRef<'g>, &T::Context) -> Result<D, E> + Send,
    M: FnMut(<G as graph_core::AsyncEdgeAccess>::Error) -> E + Send,
    G::EdgeId: Send,
    D: Send,
{
    super::async_read_edge_context(
        upstream,
        move |object, context| {
            let value = callback(object, &context)?;
            Ok(Some((context, value)))
        },
        map_error,
    )
}

pub(super) fn async_mutate_edge_context<'g, G, T, F, E, M>(
    upstream: T,
    mut callback: F,
    map_error: M,
) -> crate::AsyncEdgeReadContext<
    'g,
    G,
    T,
    impl FnMut(
            &<G as graph_core::AsyncEdgeAccess>::EdgeRef<'g>,
            T::Context,
        ) -> Result<Option<T::Context>, E>
        + Send,
    M,
>
where
    G: graph_core::AsyncEdgeAccess + ?Sized + 'g,
    T: AsyncTraversal<Position = crate::EdgePosition<G::EdgeId>, Error = crate::TraversalError<E>>
        + TraversalView<'g, Graph = G>,
    F: FnMut(&<G as graph_core::AsyncEdgeAccess>::EdgeRef<'g>, &mut T::Context) -> Result<(), E>
        + Send,
    M: FnMut(<G as graph_core::AsyncEdgeAccess>::Error) -> E + Send,
    G::EdgeId: Send,
{
    super::async_read_edge_context(
        upstream,
        move |object, mut context| {
            callback(object, &mut context)?;
            Ok(Some(context))
        },
        map_error,
    )
}
pub(super) fn read_node_context<'g, G, T, F, D, E>(
    upstream: T,
    callback: F,
) -> NodeReadContext<'g, G, T, F>
where
    G: NodeAccess + ?Sized + 'g,
    T: Traversal<Position = NodePosition<G::NodeId>, Error = TraversalError<E>>
        + TraversalView<'g, Graph = G>,
    F: FnMut(&G::NodeRef<'g>, T::Context) -> Result<Option<D>, E>,
{
    NodeReadContext {
        view: upstream.view(),
        active: Some((upstream, callback)),
    }
}
impl<'g, G, T, F, D, E> NodeReadContext<'g, G, T, F>
where
    G: NodeAccess + ?Sized + 'g,
    T: Traversal<Position = NodePosition<G::NodeId>, Error = TraversalError<E>>
        + TraversalView<'g, Graph = G>,
    F: FnMut(&G::NodeRef<'g>, T::Context) -> Result<Option<D>, E>,
{
    pub(super) fn next_inner(
        &mut self,
    ) -> Result<Option<Traverser<NodePosition<G::NodeId>, D>>, TraversalError<E>> {
        let view = self.view;
        ReadStep::next_sync(
            &mut self.active,
            |position| view.node(position.id),
            || TraversalError::MissingNode,
            apply_read,
        )
    }
}
pub(super) fn async_read_node_context<'g, G, T, F, M, D, E>(
    upstream: T,
    callback: F,
    map_error: M,
) -> AsyncNodeReadContext<'g, G, T, F, M>
where
    G: AsyncNodeAccess + ?Sized + 'g,
    T: AsyncTraversal<Position = NodePosition<G::NodeId>, Error = TraversalError<E>>
        + TraversalView<'g, Graph = G>,
    F: FnMut(&G::NodeRef<'g>, T::Context) -> Result<Option<D>, E> + Send,
    D: Send,
    G::NodeId: Send,
    M: FnMut(<G as AsyncNodeAccess>::Error) -> E + Send,
{
    AsyncNodeReadContext {
        view: upstream.view(),
        active: Some((upstream, callback)),
        map_error,
        step: ReadStep::Ready,
    }
}
impl<'g, G, T, F, M, D, E> AsyncNodeReadContext<'g, G, T, F, M>
where
    G: AsyncNodeAccess + ?Sized + 'g,
    T: AsyncTraversal<Position = NodePosition<G::NodeId>, Error = TraversalError<E>>
        + TraversalView<'g, Graph = G>,
    F: FnMut(&G::NodeRef<'g>, T::Context) -> Result<Option<D>, E> + Send,
    D: Send,
    G::NodeId: Send,
    M: FnMut(<G as AsyncNodeAccess>::Error) -> E + Send,
{
    pub(super) async fn next_inner(
        &mut self,
    ) -> Result<Option<Traverser<NodePosition<G::NodeId>, D>>, TraversalError<E>> {
        let view = self.view;
        self.step
            .next_async(
                &mut self.active,
                &mut self.map_error,
                |position| view.node(position.id),
                || TraversalError::MissingNode,
                apply_read,
            )
            .await
    }
}
pub(super) fn read_edge_context<'g, G, T, F, D, E>(
    upstream: T,
    callback: F,
) -> EdgeReadContext<'g, G, T, F>
where
    G: EdgeAccess + ?Sized + 'g,
    T: Traversal<Position = EdgePosition<G::EdgeId>, Error = TraversalError<E>>
        + TraversalView<'g, Graph = G>,
    F: FnMut(&G::EdgeRef<'g>, T::Context) -> Result<Option<D>, E>,
{
    EdgeReadContext {
        view: upstream.view(),
        active: Some((upstream, callback)),
    }
}
impl<'g, G, T, F, D, E> EdgeReadContext<'g, G, T, F>
where
    G: EdgeAccess + ?Sized + 'g,
    T: Traversal<Position = EdgePosition<G::EdgeId>, Error = TraversalError<E>>
        + TraversalView<'g, Graph = G>,
    F: FnMut(&G::EdgeRef<'g>, T::Context) -> Result<Option<D>, E>,
{
    pub(super) fn next_inner(
        &mut self,
    ) -> Result<Option<Traverser<EdgePosition<G::EdgeId>, D>>, TraversalError<E>> {
        let view = self.view;
        ReadStep::next_sync(
            &mut self.active,
            |position| view.edge(position.id),
            || TraversalError::MissingEdge,
            apply_read,
        )
    }
}
pub(super) fn async_read_edge_context<'g, G, T, F, M, D, E>(
    upstream: T,
    callback: F,
    map_error: M,
) -> AsyncEdgeReadContext<'g, G, T, F, M>
where
    G: AsyncEdgeAccess + ?Sized + 'g,
    T: AsyncTraversal<Position = EdgePosition<G::EdgeId>, Error = TraversalError<E>>
        + TraversalView<'g, Graph = G>,
    F: FnMut(&G::EdgeRef<'g>, T::Context) -> Result<Option<D>, E> + Send,
    D: Send,
    G::EdgeId: Send,
    M: FnMut(<G as AsyncEdgeAccess>::Error) -> E + Send,
{
    AsyncEdgeReadContext {
        view: upstream.view(),
        active: Some((upstream, callback)),
        map_error,
        step: ReadStep::Ready,
    }
}
impl<'g, G, T, F, M, D, E> AsyncEdgeReadContext<'g, G, T, F, M>
where
    G: AsyncEdgeAccess + ?Sized + 'g,
    T: AsyncTraversal<Position = EdgePosition<G::EdgeId>, Error = TraversalError<E>>
        + TraversalView<'g, Graph = G>,
    F: FnMut(&G::EdgeRef<'g>, T::Context) -> Result<Option<D>, E> + Send,
    D: Send,
    G::EdgeId: Send,
    M: FnMut(<G as AsyncEdgeAccess>::Error) -> E + Send,
{
    pub(super) async fn next_inner(
        &mut self,
    ) -> Result<Option<Traverser<EdgePosition<G::EdgeId>, D>>, TraversalError<E>> {
        let view = self.view;
        self.step
            .next_async(
                &mut self.active,
                &mut self.map_error,
                |position| view.edge(position.id),
                || TraversalError::MissingEdge,
                apply_read,
            )
            .await
    }
}
