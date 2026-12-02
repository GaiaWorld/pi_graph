//! 任意值输出设计桩。
use super::*;

pub(super) fn map_node<'g, G, T, F, V, E>(
    upstream: T,
    mut map: F,
) -> impl Iterator<Item = Result<V, crate::TraversalError<E>>> + use<'g, G, T, F, V, E>
where
    G: graph_core::NodeAccess + ?Sized + 'g,
    T: Traversal<Position = crate::NodePosition<G::NodeId>, Error = crate::TraversalError<E>>
        + crate::TraversalView<'g, Graph = G>,
    F: FnMut(&<G as graph_core::NodeAccess>::NodeRef<'g>, T::Context) -> Result<V, E>,
{
    let read = crate::read_node_context(upstream, move |element, context| {
        map(element, context).map(Some)
    });
    values(read, |item| item.context)
}

pub(super) fn async_map_node<'g, G, T, F, V, E, M>(
    upstream: T,
    mut map: F,
    map_error: M,
) -> crate::AsyncValues<
    crate::AsyncNodeReadContext<
        'g,
        G,
        T,
        impl FnMut(
                &<G as graph_core::AsyncNodeAccess>::NodeRef<'g>,
                T::Context,
            ) -> Result<Option<V>, E>
            + Send,
        M,
    >,
    fn(crate::Traverser<crate::NodePosition<G::NodeId>, V>) -> V,
>
where
    G: graph_core::AsyncNodeAccess + ?Sized + 'g,
    T: AsyncTraversal<Position = crate::NodePosition<G::NodeId>, Error = crate::TraversalError<E>>
        + crate::TraversalView<'g, Graph = G>,
    F: FnMut(&<G as graph_core::AsyncNodeAccess>::NodeRef<'g>, T::Context) -> Result<V, E> + Send,
    M: FnMut(<G as graph_core::AsyncNodeAccess>::Error) -> E + Send,
    G::NodeId: Send,
    V: Send,
{
    let read = crate::async_read_node_context(
        upstream,
        move |element, context| map(element, context).map(Some),
        map_error,
    );
    async_values(
        read,
        (|item: crate::Traverser<crate::NodePosition<G::NodeId>, V>| item.context)
            as fn(crate::Traverser<crate::NodePosition<G::NodeId>, V>) -> V,
    )
}

pub(super) fn map_edge<'g, G, T, F, V, E>(
    upstream: T,
    mut map: F,
) -> impl Iterator<Item = Result<V, crate::TraversalError<E>>> + use<'g, G, T, F, V, E>
where
    G: graph_core::EdgeAccess + ?Sized + 'g,
    T: Traversal<Position = crate::EdgePosition<G::EdgeId>, Error = crate::TraversalError<E>>
        + crate::TraversalView<'g, Graph = G>,
    F: FnMut(&<G as graph_core::EdgeAccess>::EdgeRef<'g>, T::Context) -> Result<V, E>,
{
    let read = crate::read_edge_context(upstream, move |element, context| {
        map(element, context).map(Some)
    });
    values(read, |item| item.context)
}

pub(super) fn async_map_edge<'g, G, T, F, V, E, M>(
    upstream: T,
    mut map: F,
    map_error: M,
) -> crate::AsyncValues<
    crate::AsyncEdgeReadContext<
        'g,
        G,
        T,
        impl FnMut(
                &<G as graph_core::AsyncEdgeAccess>::EdgeRef<'g>,
                T::Context,
            ) -> Result<Option<V>, E>
            + Send,
        M,
    >,
    fn(crate::Traverser<crate::EdgePosition<G::EdgeId>, V>) -> V,
>
where
    G: graph_core::AsyncEdgeAccess + ?Sized + 'g,
    T: AsyncTraversal<Position = crate::EdgePosition<G::EdgeId>, Error = crate::TraversalError<E>>
        + crate::TraversalView<'g, Graph = G>,
    F: FnMut(&<G as graph_core::AsyncEdgeAccess>::EdgeRef<'g>, T::Context) -> Result<V, E> + Send,
    M: FnMut(<G as graph_core::AsyncEdgeAccess>::Error) -> E + Send,
    G::EdgeId: Send,
    V: Send,
{
    let read = crate::async_read_edge_context(
        upstream,
        move |element, context| map(element, context).map(Some),
        map_error,
    );
    async_values(
        read,
        (|item: crate::Traverser<crate::EdgePosition<G::EdgeId>, V>| item.context)
            as fn(crate::Traverser<crate::EdgePosition<G::EdgeId>, V>) -> V,
    )
}
pub(super) fn values<T, F, V>(query: T, map: F) -> Values<T, F>
where
    T: Traversal,
    F: FnMut(Traverser<T::Position, T::Context>) -> V,
{
    Values {
        active: Some((query, map)),
    }
}
impl<T, F, V> Values<T, F>
where
    T: Traversal,
    F: FnMut(Traverser<T::Position, T::Context>) -> V,
{
    pub(super) fn next_inner(&mut self) -> Option<Result<V, T::Error>> {
        let (query, map) = self.active.as_mut()?;
        let result = query.next().map(|item| item.map(map));
        if !matches!(result, Ok(Some(_))) {
            self.active = None;
        }
        result.transpose()
    }
}
pub(super) fn async_values<T, F, V>(query: T, map: F) -> AsyncValues<T, F>
where
    T: AsyncTraversal,
    F: FnMut(Traverser<T::Position, T::Context>) -> V + Send,
    V: Send,
{
    AsyncValues {
        active: Some((query, map)),
    }
}
impl<T, F, V> AsyncValues<T, F>
where
    T: AsyncTraversal,
    F: FnMut(Traverser<T::Position, T::Context>) -> V + Send,
    V: Send,
{
    pub(super) async fn next_inner(&mut self) -> Result<Option<V>, T::Error> {
        let Some((query, map)) = &mut self.active else {
            return Ok(None);
        };
        let result = query.next().await.map(|item| item.map(map));
        if !matches!(result, Ok(Some(_))) {
            self.active = None;
        }
        result
    }
    pub(super) async fn collect_into_async_inner<B>(mut self) -> Result<B, T::Error>
    where
        B: Default + Extend<V> + Send,
    {
        let mut values = B::default();
        while let Some(value) = self.next_inner().await? {
            values.extend(std::iter::once(value));
        }
        Ok(values)
    }
}
