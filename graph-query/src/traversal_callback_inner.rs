//! 可失败业务回调与异步取消恢复。
use super::*;

pub(super) fn try_filter_map<'g, G, T, F, D, E>(
    upstream: T,
    callback: F,
) -> TryFilterMap<'g, G, T, F>
where
    G: GraphBase + ?Sized + 'g,
    T: Traversal<Error = TraversalError<E>> + TraversalView<'g, Graph = G>,
    F: FnMut(
        &'g G,
        Traverser<T::Position, T::Context>,
    ) -> Result<Option<Traverser<T::Position, D>>, E>,
{
    TryFilterMap {
        view: upstream.view(),
        active: Some((upstream, callback)),
    }
}

pub(super) fn await_filter_map<'g, G, T, F, U, D, E>(
    upstream: T,
    callback: F,
) -> AwaitFilterMap<'g, G, T, F, U>
where
    G: GraphBase + Sync + ?Sized + 'g,
    T: AsyncTraversal<Error = TraversalError<E>> + TraversalView<'g, Graph = G>,
    F: FnMut(&'g G, Traverser<T::Position, T::Context>) -> U + Send,
    U: Future<Output = Result<Option<Traverser<T::Position, D>>, E>> + Send,
    D: Send,
{
    AwaitFilterMap {
        view: upstream.view(),
        active: Some((upstream, callback)),
        step: CallbackStep::Ready,
    }
}

impl<'g, G, T, F, D, E> TryFilterMap<'g, G, T, F>
where
    G: GraphBase + ?Sized + 'g,
    T: Traversal<Error = TraversalError<E>> + TraversalView<'g, Graph = G>,
    F: FnMut(
        &'g G,
        Traverser<T::Position, T::Context>,
    ) -> Result<Option<Traverser<T::Position, D>>, E>,
{
    pub(super) fn next_inner(
        &mut self,
    ) -> Result<Option<Traverser<T::Position, D>>, TraversalError<E>> {
        while let Some((upstream, callback)) = &mut self.active {
            let terminal = match upstream.next() {
                Ok(Some(item)) => match callback(self.view, item) {
                    Ok(Some(output)) => return Ok(Some(output)),
                    Ok(None) => continue,
                    Err(error) => Err(TraversalError::Execution(error)),
                },
                Ok(None) => Ok(None),
                Err(error) => Err(error),
            };
            self.active = None;
            return terminal;
        }
        Ok(None)
    }
}

impl<'g, G, T, F, U, D, E> AwaitFilterMap<'g, G, T, F, U>
where
    G: GraphBase + Sync + ?Sized + 'g,
    T: AsyncTraversal<Error = TraversalError<E>> + TraversalView<'g, Graph = G>,
    F: FnMut(&'g G, Traverser<T::Position, T::Context>) -> U + Send,
    U: Future<Output = Result<Option<Traverser<T::Position, D>>, E>> + Send,
    D: Send,
{
    pub(super) async fn next_inner(
        &mut self,
    ) -> Result<Option<Traverser<T::Position, D>>, TraversalError<E>> {
        loop {
            match &mut self.step {
                CallbackStep::Ready => {
                    let Some((upstream, callback)) = &mut self.active else {
                        return Ok(None);
                    };
                    match upstream.next().await {
                        Ok(Some(item)) => {
                            self.step = CallbackStep::Pending {
                                operation: Box::pin(callback(self.view, item)),
                            };
                        }
                        terminal => {
                            self.step = CallbackStep::Finished;
                            self.active = None;
                            return terminal.map(|_| None);
                        }
                    }
                }
                CallbackStep::Pending { operation } => {
                    let result = operation.as_mut().await;
                    self.step = CallbackStep::Ready;
                    match result {
                        Ok(Some(output)) => return Ok(Some(output)),
                        Ok(None) => continue,
                        Err(error) => {
                            self.step = CallbackStep::Finished;
                            self.active = None;
                            return Err(TraversalError::Execution(error));
                        }
                    }
                }
                CallbackStep::Finished => return Ok(None),
            }
        }
    }
}
