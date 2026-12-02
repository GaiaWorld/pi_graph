//! 逐项结果检查与调试输出。
use super::*;

fn debug_item<P: Debug, C: Debug>(position: &P, context: &C) {
    eprintln!("position: {position:?}, context: {context:?}");
}

pub(super) fn await_probe<'g, G, T, F, U>(
    upstream: T,
    mut inspect: F,
) -> impl AsyncTraversal<Position = T::Position, Context = T::Context, Error = T::Error>
       + TraversalView<'g, Graph = G>
where
    G: GraphBase + Sync + ?Sized + 'g,
    T: AsyncTraversal + TraversalView<'g, Graph = G>,
    F: FnMut(&'g G, &T::Position, &T::Context) -> U + Send,
    U: Future<Output = Result<(), T::Error>> + Send,
{
    crate::traversal_control::await_control_results(upstream, move |view, position, context| {
        let inspection = inspect(view, position, &context);
        async move {
            inspection.await?;
            Ok((crate::ResultControl::Keep, context))
        }
    })
}
pub(super) fn probe<'g, G, T, F>(upstream: T, inspect: F) -> Probe<'g, G, T, F>
where
    G: GraphBase + ?Sized + 'g,
    T: Traversal + TraversalView<'g, Graph = G>,
    F: FnMut(&T::Position, &T::Context),
{
    Probe {
        view: upstream.view(),
        active: Some((upstream, inspect)),
    }
}
impl<'g, G, T, F> Probe<'g, G, T, F>
where
    G: GraphBase + ?Sized + 'g,
    T: Traversal + TraversalView<'g, Graph = G>,
    F: FnMut(&T::Position, &T::Context),
{
    pub(super) fn next_inner(
        &mut self,
    ) -> Result<Option<Traverser<T::Position, T::Context>>, T::Error> {
        let Some((upstream, inspect)) = &mut self.active else {
            return Ok(None);
        };
        let result = upstream.next();
        if let Ok(Some(item)) = &result {
            inspect(&item.position, &item.context);
        } else {
            self.active = None;
        }
        result
    }
}
pub(super) fn debug_results<'g, G, T>(upstream: T) -> Probe<'g, G, T, fn(&T::Position, &T::Context)>
where
    G: GraphBase + ?Sized + 'g,
    T: Traversal + TraversalView<'g, Graph = G>,
    T::Position: Debug,
    T::Context: Debug,
{
    probe(
        upstream,
        debug_item::<T::Position, T::Context> as fn(&T::Position, &T::Context),
    )
}
pub(super) fn async_probe<'g, G, T, F>(upstream: T, inspect: F) -> Probe<'g, G, T, F>
where
    G: GraphBase + Sync + ?Sized + 'g,
    T: AsyncTraversal + TraversalView<'g, Graph = G>,
    F: FnMut(&T::Position, &T::Context) + Send,
{
    Probe {
        view: upstream.view(),
        active: Some((upstream, inspect)),
    }
}
impl<'g, G, T, F> Probe<'g, G, T, F>
where
    G: GraphBase + Sync + ?Sized + 'g,
    T: AsyncTraversal + TraversalView<'g, Graph = G>,
    F: FnMut(&T::Position, &T::Context) + Send,
{
    pub(super) async fn async_next_inner(
        &mut self,
    ) -> Result<Option<Traverser<T::Position, T::Context>>, T::Error> {
        let Some((upstream, inspect)) = &mut self.active else {
            return Ok(None);
        };
        let result = upstream.next().await;
        if let Ok(Some(item)) = &result {
            inspect(&item.position, &item.context);
        } else {
            self.active = None;
        }
        result
    }
}
pub(super) fn async_debug_results<'g, G, T>(
    upstream: T,
) -> Probe<'g, G, T, fn(&T::Position, &T::Context)>
where
    G: GraphBase + Sync + ?Sized + 'g,
    T: AsyncTraversal + TraversalView<'g, Graph = G>,
    T::Position: Debug,
    T::Context: Debug,
{
    async_probe(
        upstream,
        debug_item::<T::Position, T::Context> as fn(&T::Position, &T::Context),
    )
}
