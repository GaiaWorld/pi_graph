//! 结果流控制的推进与资源清理。
use super::*;
use std::ops::ControlFlow;

fn apply_control<T, P, C>(
    active: &mut Option<T>,
    action: ResultControl,
    item: Traverser<P, C>,
) -> ControlFlow<Option<Traverser<P, C>>> {
    match action {
        ResultControl::Keep => ControlFlow::Break(Some(item)),
        ResultControl::Skip => ControlFlow::Continue(()),
        ResultControl::Stop => {
            *active = None;
            ControlFlow::Break(None)
        }
        ResultControl::KeepAndStop => {
            *active = None;
            ControlFlow::Break(Some(item))
        }
    }
}

pub(super) fn await_control_results<'g, G, T, F, U>(
    upstream: T,
    decide: F,
) -> AwaitControlled<'g, G, T, F, U>
where
    G: GraphBase + Sync + ?Sized + 'g,
    T: AsyncTraversal + TraversalView<'g, Graph = G>,
    F: FnMut(&'g G, &T::Position, T::Context) -> U + Send,
    U: Future<Output = Result<(ResultControl, T::Context), T::Error>> + Send,
{
    AwaitControlled {
        view: upstream.view(),
        active: Some((upstream, decide)),
        pending: None,
    }
}
impl<'g, G, T, F, U> AwaitControlled<'g, G, T, F, U>
where
    G: GraphBase + Sync + ?Sized + 'g,
    T: AsyncTraversal + TraversalView<'g, Graph = G>,
    F: FnMut(&'g G, &T::Position, T::Context) -> U + Send,
    U: Future<Output = Result<(ResultControl, T::Context), T::Error>> + Send,
{
    pub(super) async fn await_next_inner(
        &mut self,
    ) -> Result<Option<Traverser<T::Position, T::Context>>, T::Error> {
        loop {
            if let Some((_, future)) = &mut self.pending {
                let decision = future.as_mut().await;
                let (position, _) = self
                    .pending
                    .take()
                    .expect("awaited decision remains pending in state");
                let (action, context) = match decision {
                    Ok(decision) => decision,
                    Err(error) => {
                        self.active = None;
                        return Err(error);
                    }
                };
                if let ControlFlow::Break(output) =
                    apply_control(&mut self.active, action, Traverser { position, context })
                {
                    return Ok(output);
                }
            }

            let Some((upstream, decide)) = &mut self.active else {
                return Ok(None);
            };
            match upstream.next().await {
                Ok(Some(Traverser { position, context })) => {
                    let future = decide(self.view, &position, context);
                    self.pending = Some((position, Box::pin(future)));
                }
                Ok(None) => {
                    self.active = None;
                    return Ok(None);
                }
                Err(error) => {
                    self.active = None;
                    return Err(error);
                }
            }
        }
    }
}
impl<'g, G, T, F> Controlled<'g, G, T, F>
where
    G: GraphBase + ?Sized + 'g,
    T: TraversalView<'g, Graph = G>,
{
    fn new_inner(upstream: T, decide: F) -> Self {
        Self {
            view: upstream.view(),
            active: Some((upstream, decide)),
        }
    }
}

pub(super) fn control_results<'g, G, T, F>(upstream: T, decide: F) -> Controlled<'g, G, T, F>
where
    G: GraphBase + ?Sized + 'g,
    T: Traversal + TraversalView<'g, Graph = G>,
    F: FnMut(&T::Position, &mut T::Context) -> ResultControl,
{
    Controlled::new_inner(upstream, decide)
}
impl<'g, G, T, F> Controlled<'g, G, T, F>
where
    G: GraphBase + ?Sized + 'g,
    T: Traversal + TraversalView<'g, Graph = G>,
    F: FnMut(&T::Position, &mut T::Context) -> ResultControl,
{
    pub(super) fn next_inner(
        &mut self,
    ) -> Result<Option<Traverser<T::Position, T::Context>>, T::Error> {
        while let Some((upstream, decide)) = &mut self.active {
            let mut item = match upstream.next() {
                Ok(Some(item)) => item,
                terminal => {
                    self.active = None;
                    return terminal;
                }
            };
            let action = decide(&item.position, &mut item.context);
            if let ControlFlow::Break(output) = apply_control(&mut self.active, action, item) {
                return Ok(output);
            }
        }
        Ok(None)
    }
}
pub(super) fn async_control_results<'g, G, T, F>(upstream: T, decide: F) -> Controlled<'g, G, T, F>
where
    G: GraphBase + Sync + ?Sized + 'g,
    T: AsyncTraversal + TraversalView<'g, Graph = G>,
    F: FnMut(&T::Position, &mut T::Context) -> ResultControl + Send,
{
    Controlled::new_inner(upstream, decide)
}
impl<'g, G, T, F> Controlled<'g, G, T, F>
where
    G: GraphBase + Sync + ?Sized + 'g,
    T: AsyncTraversal + TraversalView<'g, Graph = G>,
    F: FnMut(&T::Position, &mut T::Context) -> ResultControl + Send,
{
    pub(super) async fn async_next_inner(
        &mut self,
    ) -> Result<Option<Traverser<T::Position, T::Context>>, T::Error> {
        while let Some((upstream, decide)) = &mut self.active {
            let mut item = match upstream.next().await {
                Ok(Some(item)) => item,
                terminal => {
                    self.active = None;
                    return terminal;
                }
            };
            let action = decide(&item.position, &mut item.context);
            if let ControlFlow::Break(output) = apply_control(&mut self.active, action, item) {
                return Ok(output);
            }
        }
        Ok(None)
    }
}
