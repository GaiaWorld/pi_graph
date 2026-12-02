//! 固定视图上的上下文转换、结果过滤和执行错误适配。
use super::*;
pub(super) fn map_context<'g, G, T, F, D>(upstream: T, callback: F) -> ContextMap<'g, G, T, F>
where
    G: GraphBase + ?Sized + 'g,
    T: TraversalView<'g, Graph = G> + Traversal,
    F: FnMut(&T::Position, T::Context) -> D,
    D: Sized,
{
    ContextMap {
        view: upstream.view(),
        active: Some((upstream, callback)),
    }
}
impl<'g, G, T, F, D> ContextMap<'g, G, T, F>
where
    G: GraphBase + ?Sized + 'g,
    T: TraversalView<'g, Graph = G> + Traversal,
    F: FnMut(&T::Position, T::Context) -> D,
    D: Sized,
{
    pub(super) fn next_inner(&mut self) -> Result<Option<Traverser<T::Position, D>>, T::Error> {
        let Some((upstream, callback)) = &mut self.active else {
            return Ok(None);
        };
        let result = upstream.next().map(|item| {
            item.map(|Traverser { position, context }| {
                let context = callback(&position, context);
                Traverser { position, context }
            })
        });
        if !matches!(result, Ok(Some(_))) {
            self.active = None;
        }
        result
    }
}
pub(super) fn async_map_context<'g, G, T, F, D>(upstream: T, callback: F) -> ContextMap<'g, G, T, F>
where
    G: GraphBase + Sync + ?Sized + 'g,
    T: TraversalView<'g, Graph = G> + AsyncTraversal,
    F: FnMut(&T::Position, T::Context) -> D + Send,
    D: Send,
{
    ContextMap {
        view: upstream.view(),
        active: Some((upstream, callback)),
    }
}
impl<'g, G, T, F, D> ContextMap<'g, G, T, F>
where
    G: GraphBase + Sync + ?Sized + 'g,
    T: TraversalView<'g, Graph = G> + AsyncTraversal,
    F: FnMut(&T::Position, T::Context) -> D + Send,
    D: Send,
{
    pub(super) async fn async_next_inner(
        &mut self,
    ) -> Result<Option<Traverser<T::Position, D>>, T::Error> {
        let Some((upstream, callback)) = &mut self.active else {
            return Ok(None);
        };
        let result = upstream.next().await.map(|item| {
            item.map(|Traverser { position, context }| {
                let context = callback(&position, context);
                Traverser { position, context }
            })
        });
        if !matches!(result, Ok(Some(_))) {
            self.active = None;
        }
        result
    }
}
pub(super) fn filter_results<'g, G, T, F>(upstream: T, predicate: F) -> Filter<'g, G, T, F>
where
    G: GraphBase + ?Sized + 'g,
    T: TraversalView<'g, Graph = G> + Traversal,
    F: FnMut(&T::Position, &T::Context) -> bool,
{
    Filter {
        view: upstream.view(),
        active: Some((upstream, predicate)),
    }
}
impl<'g, G, T, F> Filter<'g, G, T, F>
where
    G: GraphBase + ?Sized + 'g,
    T: TraversalView<'g, Graph = G> + Traversal,
    F: FnMut(&T::Position, &T::Context) -> bool,
{
    pub(super) fn next_inner(
        &mut self,
    ) -> Result<Option<Traverser<T::Position, T::Context>>, T::Error> {
        while let Some((upstream, predicate)) = &mut self.active {
            match upstream.next() {
                Ok(Some(item)) if predicate(&item.position, &item.context) => {
                    return Ok(Some(item))
                }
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
pub(super) fn async_filter_results<'g, G, T, F>(upstream: T, predicate: F) -> Filter<'g, G, T, F>
where
    G: GraphBase + Sync + ?Sized + 'g,
    T: TraversalView<'g, Graph = G> + AsyncTraversal,
    F: FnMut(&T::Position, &T::Context) -> bool + Send,
{
    Filter {
        view: upstream.view(),
        active: Some((upstream, predicate)),
    }
}
impl<'g, G, T, F> Filter<'g, G, T, F>
where
    G: GraphBase + Sync + ?Sized + 'g,
    T: TraversalView<'g, Graph = G> + AsyncTraversal,
    F: FnMut(&T::Position, &T::Context) -> bool + Send,
{
    pub(super) async fn async_next_inner(
        &mut self,
    ) -> Result<Option<Traverser<T::Position, T::Context>>, T::Error> {
        while let Some((upstream, predicate)) = &mut self.active {
            match upstream.next().await {
                Ok(Some(item)) if predicate(&item.position, &item.context) => {
                    return Ok(Some(item))
                }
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
pub(super) fn map_execution_error<'g, G, T, F, E, D>(
    upstream: T,
    callback: F,
) -> ErrorMap<'g, G, T, F>
where
    G: GraphBase + ?Sized + 'g,
    T: TraversalView<'g, Graph = G> + Traversal<Error = TraversalError<E>>,
    F: FnMut(E) -> D,
{
    ErrorMap {
        view: upstream.view(),
        active: Some((upstream, callback)),
    }
}
impl<'g, G, T, F, E, D> ErrorMap<'g, G, T, F>
where
    G: GraphBase + ?Sized + 'g,
    T: TraversalView<'g, Graph = G> + Traversal<Error = TraversalError<E>>,
    F: FnMut(E) -> D,
{
    pub(super) fn next_inner(
        &mut self,
    ) -> Result<Option<Traverser<T::Position, T::Context>>, TraversalError<D>> {
        let Some((upstream, callback)) = &mut self.active else {
            return Ok(None);
        };
        let result = upstream.next().map_err(|error| match error {
            TraversalError::Execution(error) => TraversalError::Execution(callback(error)),
            TraversalError::MissingEdgeEndpoints => TraversalError::MissingEdgeEndpoints,
            TraversalError::MissingNode => TraversalError::MissingNode,
            TraversalError::MissingEdge => TraversalError::MissingEdge,
        });
        if !matches!(result, Ok(Some(_))) {
            self.active = None;
        }
        result
    }
}
pub(super) fn async_map_execution_error<'g, G, T, F, E, D>(
    upstream: T,
    callback: F,
) -> ErrorMap<'g, G, T, F>
where
    G: GraphBase + Sync + ?Sized + 'g,
    T: TraversalView<'g, Graph = G> + AsyncTraversal<Error = TraversalError<E>>,
    F: FnMut(E) -> D + Send,
{
    ErrorMap {
        view: upstream.view(),
        active: Some((upstream, callback)),
    }
}
impl<'g, G, T, F, E, D> ErrorMap<'g, G, T, F>
where
    G: GraphBase + Sync + ?Sized + 'g,
    T: TraversalView<'g, Graph = G> + AsyncTraversal<Error = TraversalError<E>>,
    F: FnMut(E) -> D + Send,
{
    pub(super) async fn async_next_inner(
        &mut self,
    ) -> Result<Option<Traverser<T::Position, T::Context>>, TraversalError<D>> {
        let Some((upstream, callback)) = &mut self.active else {
            return Ok(None);
        };
        let result = upstream.next().await.map_err(|error| match error {
            TraversalError::Execution(error) => TraversalError::Execution(callback(error)),
            TraversalError::MissingEdgeEndpoints => TraversalError::MissingEdgeEndpoints,
            TraversalError::MissingNode => TraversalError::MissingNode,
            TraversalError::MissingEdge => TraversalError::MissingEdge,
        });
        if !matches!(result, Ok(Some(_))) {
            self.active = None;
        }
        result
    }
}
