//! 查询类型擦除与终止资源清理。
use super::*;
pub(super) fn boxed<'g, 'q, G, T>(
    query: T,
) -> BoxedTraversal<'g, 'q, G, T::Position, T::Context, T::Error>
where
    G: GraphBase + ?Sized + 'g,
    T: Traversal + TraversalView<'g, Graph = G> + 'q,
{
    BoxedTraversal {
        view: query.view(),
        active: Some(Box::new(query)),
    }
}
pub(super) fn boxed_async<'g, 'q, G, T>(
    query: T,
) -> BoxedAsyncTraversal<'g, 'q, G, T::Position, T::Context, T::Error>
where
    G: GraphBase + Sync + ?Sized + 'g,
    T: AsyncTraversal + TraversalView<'g, Graph = G> + 'q,
{
    BoxedAsyncTraversal {
        view: query.view(),
        active: Some(Box::new(query)),
    }
}
impl<T: AsyncTraversal> ErasedAsync<T::Position, T::Context, T::Error> for T {
    fn next_erased(
        &mut self,
    ) -> Pin<
        Box<
            dyn Future<Output = Result<Option<Traverser<T::Position, T::Context>>, T::Error>>
                + Send
                + '_,
        >,
    > {
        Box::pin(self.next())
    }
}
impl<G: GraphBase + ?Sized, P, C, E> BoxedTraversal<'_, '_, G, P, C, E> {
    pub(super) fn next_inner(&mut self) -> Result<Option<Traverser<P, C>>, E> {
        let Some(query) = &mut self.active else {
            return Ok(None);
        };
        let result = query.next();
        if !matches!(result, Ok(Some(_))) {
            self.active = None;
        }
        result
    }
}
impl<G: GraphBase + Sync + ?Sized, P: Send, C: Send, E> BoxedAsyncTraversal<'_, '_, G, P, C, E> {
    pub(super) async fn next_inner(&mut self) -> Result<Option<Traverser<P, C>>, E> {
        let Some(query) = &mut self.active else {
            return Ok(None);
        };
        let result = query.next_erased().await;
        if !matches!(result, Ok(Some(_))) {
            self.active = None;
        }
        result
    }
}
