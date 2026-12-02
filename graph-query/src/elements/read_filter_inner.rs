//! 直接元素谓词过滤执行。
use super::*;
use crate::elements::read::ReadStep;

fn apply_predicate<R, P, C, E>(
    predicate: &mut impl FnMut(&R, &C) -> Result<bool, E>,
    reference: &R,
    item: Traverser<P, C>,
) -> Result<Option<Traverser<P, C>>, E> {
    predicate(reference, &item.context).map(|keep| keep.then_some(item))
}
pub(super) fn filter_node<'g, G, T, F, E>(upstream: T, predicate: F) -> NodeReadFilter<'g, G, T, F>
where
    G: NodeAccess + ?Sized + 'g,
    T: Traversal<Position = NodePosition<G::NodeId>, Error = TraversalError<E>>
        + TraversalView<'g, Graph = G>,
    F: FnMut(&G::NodeRef<'g>, &T::Context) -> Result<bool, E>,
{
    NodeReadFilter {
        view: upstream.view(),
        active: Some((upstream, predicate)),
    }
}
impl<'g, G, T, F, E> NodeReadFilter<'g, G, T, F>
where
    G: NodeAccess + ?Sized + 'g,
    T: Traversal<Position = NodePosition<G::NodeId>, Error = TraversalError<E>>
        + TraversalView<'g, Graph = G>,
    F: FnMut(&G::NodeRef<'g>, &T::Context) -> Result<bool, E>,
{
    pub(super) fn next_inner(
        &mut self,
    ) -> Result<Option<Traverser<NodePosition<G::NodeId>, T::Context>>, TraversalError<E>> {
        let view = self.view;
        ReadStep::next_sync(
            &mut self.active,
            |position| view.node(position.id),
            || TraversalError::MissingNode,
            apply_predicate,
        )
    }
}
pub(super) fn async_filter_node<'g, G, T, F, M, E>(
    upstream: T,
    predicate: F,
    map_error: M,
) -> AsyncNodeReadFilter<'g, G, T, F, M>
where
    G: AsyncNodeAccess + ?Sized + 'g,
    T: AsyncTraversal<Position = NodePosition<G::NodeId>, Error = TraversalError<E>>
        + TraversalView<'g, Graph = G>,
    F: FnMut(&G::NodeRef<'g>, &T::Context) -> Result<bool, E> + Send,
    G::NodeId: Send,
    M: FnMut(G::Error) -> E + Send,
{
    AsyncNodeReadFilter {
        view: upstream.view(),
        active: Some((upstream, predicate)),
        map_error,
        step: ReadStep::Ready,
    }
}
impl<'g, G, T, F, M, E> AsyncNodeReadFilter<'g, G, T, F, M>
where
    G: AsyncNodeAccess + ?Sized + 'g,
    T: AsyncTraversal<Position = NodePosition<G::NodeId>, Error = TraversalError<E>>
        + TraversalView<'g, Graph = G>,
    F: FnMut(&G::NodeRef<'g>, &T::Context) -> Result<bool, E> + Send,
    G::NodeId: Send,
    M: FnMut(G::Error) -> E + Send,
{
    pub(super) async fn next_inner(
        &mut self,
    ) -> Result<Option<Traverser<NodePosition<G::NodeId>, T::Context>>, TraversalError<E>> {
        let view = self.view;
        self.step
            .next_async(
                &mut self.active,
                &mut self.map_error,
                |position| view.node(position.id),
                || TraversalError::MissingNode,
                apply_predicate,
            )
            .await
    }
}
pub(super) fn filter_edge<'g, G, T, F, E>(upstream: T, predicate: F) -> EdgeReadFilter<'g, G, T, F>
where
    G: EdgeAccess + ?Sized + 'g,
    T: Traversal<Position = EdgePosition<G::EdgeId>, Error = TraversalError<E>>
        + TraversalView<'g, Graph = G>,
    F: FnMut(&G::EdgeRef<'g>, &T::Context) -> Result<bool, E>,
{
    EdgeReadFilter {
        view: upstream.view(),
        active: Some((upstream, predicate)),
    }
}
impl<'g, G, T, F, E> EdgeReadFilter<'g, G, T, F>
where
    G: EdgeAccess + ?Sized + 'g,
    T: Traversal<Position = EdgePosition<G::EdgeId>, Error = TraversalError<E>>
        + TraversalView<'g, Graph = G>,
    F: FnMut(&G::EdgeRef<'g>, &T::Context) -> Result<bool, E>,
{
    pub(super) fn next_inner(
        &mut self,
    ) -> Result<Option<Traverser<EdgePosition<G::EdgeId>, T::Context>>, TraversalError<E>> {
        let view = self.view;
        ReadStep::next_sync(
            &mut self.active,
            |position| view.edge(position.id),
            || TraversalError::MissingEdge,
            apply_predicate,
        )
    }
}
pub(super) fn async_filter_edge<'g, G, T, F, M, E>(
    upstream: T,
    predicate: F,
    map_error: M,
) -> AsyncEdgeReadFilter<'g, G, T, F, M>
where
    G: AsyncEdgeAccess + ?Sized + 'g,
    T: AsyncTraversal<Position = EdgePosition<G::EdgeId>, Error = TraversalError<E>>
        + TraversalView<'g, Graph = G>,
    F: FnMut(&G::EdgeRef<'g>, &T::Context) -> Result<bool, E> + Send,
    G::EdgeId: Send,
    M: FnMut(G::Error) -> E + Send,
{
    AsyncEdgeReadFilter {
        view: upstream.view(),
        active: Some((upstream, predicate)),
        map_error,
        step: ReadStep::Ready,
    }
}
impl<'g, G, T, F, M, E> AsyncEdgeReadFilter<'g, G, T, F, M>
where
    G: AsyncEdgeAccess + ?Sized + 'g,
    T: AsyncTraversal<Position = EdgePosition<G::EdgeId>, Error = TraversalError<E>>
        + TraversalView<'g, Graph = G>,
    F: FnMut(&G::EdgeRef<'g>, &T::Context) -> Result<bool, E> + Send,
    G::EdgeId: Send,
    M: FnMut(G::Error) -> E + Send,
{
    pub(super) async fn next_inner(
        &mut self,
    ) -> Result<Option<Traverser<EdgePosition<G::EdgeId>, T::Context>>, TraversalError<E>> {
        let view = self.view;
        self.step
            .next_async(
                &mut self.active,
                &mut self.map_error,
                |position| view.edge(position.id),
                || TraversalError::MissingEdge,
                apply_predicate,
            )
            .await
    }
}
