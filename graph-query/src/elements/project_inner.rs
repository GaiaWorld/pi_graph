//! 专用投影执行。
use super::*;
use crate::elements::read::ReadStep;

fn apply_projection<R, P, Pos, C, D, E>(
    callback: &mut impl for<'r> FnMut(ProjectionRef<'r, R, P>, C) -> Result<Option<D>, E>,
    reference: &R,
    Traverser { position, context }: Traverser<Pos, C>,
) -> Result<Option<Traverser<Pos, D>>, E>
where
    R: Project<P>,
{
    if reference.project().is_none() {
        return Ok(None);
    }
    let projection = ProjectionRef {
        reference,
        projection: PhantomData,
    };
    callback(projection, context)
        .map(|context| context.map(|context| Traverser { position, context }))
}
pub(super) fn project_node_context<'g, G, T, P, F, D, E>(
    upstream: T,
    callback: F,
) -> NodeProjectContext<'g, G, T, P, F>
where
    G: NodeAccess + ?Sized + 'g,
    T: Traversal<Position = NodePosition<G::NodeId>, Error = TraversalError<E>>
        + TraversalView<'g, Graph = G>,
    G::NodeRef<'g>: Project<P>,
    F: for<'r> FnMut(ProjectionRef<'r, G::NodeRef<'g>, P>, T::Context) -> Result<Option<D>, E>,
{
    NodeProjectContext {
        view: upstream.view(),
        active: Some((upstream, callback)),
        projection: PhantomData,
    }
}
impl<'g, G, T, P, F, D, E> NodeProjectContext<'g, G, T, P, F>
where
    G: NodeAccess + ?Sized + 'g,
    T: Traversal<Position = NodePosition<G::NodeId>, Error = TraversalError<E>>
        + TraversalView<'g, Graph = G>,
    G::NodeRef<'g>: Project<P>,
    F: for<'r> FnMut(ProjectionRef<'r, G::NodeRef<'g>, P>, T::Context) -> Result<Option<D>, E>,
{
    pub(super) fn next_inner(
        &mut self,
    ) -> Result<Option<Traverser<NodePosition<G::NodeId>, D>>, TraversalError<E>> {
        let view = self.view;
        ReadStep::next_sync(
            &mut self.active,
            |position| view.node(position.id),
            || TraversalError::MissingNode,
            apply_projection,
        )
    }
}
pub(super) fn async_project_node_context<'g, G, T, P, F, M, D, E>(
    upstream: T,
    callback: F,
    map_error: M,
) -> AsyncNodeProjectContext<'g, G, T, P, F, M>
where
    G: AsyncNodeAccess + ?Sized + 'g,
    T: AsyncTraversal<Position = NodePosition<G::NodeId>, Error = TraversalError<E>>
        + TraversalView<'g, Graph = G>,
    G::NodeRef<'g>: Project<P>,
    F: for<'r> FnMut(ProjectionRef<'r, G::NodeRef<'g>, P>, T::Context) -> Result<Option<D>, E>
        + Send,
    D: Send,
    G::NodeId: Send,
    M: FnMut(G::Error) -> E + Send,
{
    AsyncNodeProjectContext {
        view: upstream.view(),
        active: Some((upstream, callback)),
        projection: PhantomData,
        map_error,
        step: ReadStep::Ready,
    }
}
impl<'g, G, T, P, F, M, D, E> AsyncNodeProjectContext<'g, G, T, P, F, M>
where
    G: AsyncNodeAccess + ?Sized + 'g,
    T: AsyncTraversal<Position = NodePosition<G::NodeId>, Error = TraversalError<E>>
        + TraversalView<'g, Graph = G>,
    G::NodeRef<'g>: Project<P>,
    F: for<'r> FnMut(ProjectionRef<'r, G::NodeRef<'g>, P>, T::Context) -> Result<Option<D>, E>
        + Send,
    D: Send,
    G::NodeId: Send,
    M: FnMut(G::Error) -> E + Send,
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
                apply_projection,
            )
            .await
    }
}
pub(super) fn project_edge_context<'g, G, T, P, F, D, E>(
    upstream: T,
    callback: F,
) -> EdgeProjectContext<'g, G, T, P, F>
where
    G: EdgeAccess + ?Sized + 'g,
    T: Traversal<Position = EdgePosition<G::EdgeId>, Error = TraversalError<E>>
        + TraversalView<'g, Graph = G>,
    G::EdgeRef<'g>: Project<P>,
    F: for<'r> FnMut(ProjectionRef<'r, G::EdgeRef<'g>, P>, T::Context) -> Result<Option<D>, E>,
{
    EdgeProjectContext {
        view: upstream.view(),
        active: Some((upstream, callback)),
        projection: PhantomData,
    }
}
impl<'g, G, T, P, F, D, E> EdgeProjectContext<'g, G, T, P, F>
where
    G: EdgeAccess + ?Sized + 'g,
    T: Traversal<Position = EdgePosition<G::EdgeId>, Error = TraversalError<E>>
        + TraversalView<'g, Graph = G>,
    G::EdgeRef<'g>: Project<P>,
    F: for<'r> FnMut(ProjectionRef<'r, G::EdgeRef<'g>, P>, T::Context) -> Result<Option<D>, E>,
{
    pub(super) fn next_inner(
        &mut self,
    ) -> Result<Option<Traverser<EdgePosition<G::EdgeId>, D>>, TraversalError<E>> {
        let view = self.view;
        ReadStep::next_sync(
            &mut self.active,
            |position| view.edge(position.id),
            || TraversalError::MissingEdge,
            apply_projection,
        )
    }
}
pub(super) fn async_project_edge_context<'g, G, T, P, F, M, D, E>(
    upstream: T,
    callback: F,
    map_error: M,
) -> AsyncEdgeProjectContext<'g, G, T, P, F, M>
where
    G: AsyncEdgeAccess + ?Sized + 'g,
    T: AsyncTraversal<Position = EdgePosition<G::EdgeId>, Error = TraversalError<E>>
        + TraversalView<'g, Graph = G>,
    G::EdgeRef<'g>: Project<P>,
    F: for<'r> FnMut(ProjectionRef<'r, G::EdgeRef<'g>, P>, T::Context) -> Result<Option<D>, E>
        + Send,
    D: Send,
    G::EdgeId: Send,
    M: FnMut(G::Error) -> E + Send,
{
    AsyncEdgeProjectContext {
        view: upstream.view(),
        active: Some((upstream, callback)),
        projection: PhantomData,
        map_error,
        step: ReadStep::Ready,
    }
}
impl<'g, G, T, P, F, M, D, E> AsyncEdgeProjectContext<'g, G, T, P, F, M>
where
    G: AsyncEdgeAccess + ?Sized + 'g,
    T: AsyncTraversal<Position = EdgePosition<G::EdgeId>, Error = TraversalError<E>>
        + TraversalView<'g, Graph = G>,
    G::EdgeRef<'g>: Project<P>,
    F: for<'r> FnMut(ProjectionRef<'r, G::EdgeRef<'g>, P>, T::Context) -> Result<Option<D>, E>
        + Send,
    D: Send,
    G::EdgeId: Send,
    M: FnMut(G::Error) -> E + Send,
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
                apply_projection,
            )
            .await
    }
}
