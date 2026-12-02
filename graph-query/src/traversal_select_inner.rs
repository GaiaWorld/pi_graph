//! 从有限上游选择原结果并保留其位置。
use super::*;

fn retain_best<P, C>(
    best: &mut Option<Traverser<P, C>>,
    compare: &mut impl FnMut(&Traverser<P, C>, &Traverser<P, C>) -> Ordering,
    candidate: Traverser<P, C>,
) {
    if best
        .as_ref()
        .is_none_or(|current| compare(&candidate, current) == Ordering::Greater)
    {
        *best = Some(candidate);
    }
}

pub(super) fn select_by<'g, G, T, F, P, C>(upstream: T, compare: F) -> Selected<'g, G, T, F, P, C>
where
    G: GraphBase + ?Sized + 'g,
    T: Traversal<Position = P, Context = C> + TraversalView<'g, Graph = G>,
    F: FnMut(&Traverser<P, C>, &Traverser<P, C>) -> Ordering,
{
    Selected {
        view: upstream.view(),
        active: Some((upstream, compare)),
        best: None,
    }
}
impl<'g, G, T, F, P, C> Selected<'g, G, T, F, P, C>
where
    G: GraphBase + ?Sized + 'g,
    T: Traversal<Position = P, Context = C> + TraversalView<'g, Graph = G>,
    F: FnMut(&Traverser<P, C>, &Traverser<P, C>) -> Ordering,
{
    pub(super) fn select_by_next_inner(&mut self) -> Result<Option<Traverser<P, C>>, T::Error> {
        while let Some((upstream, compare)) = &mut self.active {
            match upstream.next() {
                Ok(Some(candidate)) => retain_best(&mut self.best, compare, candidate),
                terminal => {
                    self.active = None;
                    let best = self.best.take();
                    return terminal.map(|_| best);
                }
            }
        }
        Ok(None)
    }
}

pub(super) fn async_select_by<'g, G, T, F, P, C>(
    upstream: T,
    compare: F,
) -> Selected<'g, G, T, F, P, C>
where
    G: GraphBase + Sync + ?Sized + 'g,
    T: AsyncTraversal<Position = P, Context = C> + TraversalView<'g, Graph = G>,
    F: FnMut(&Traverser<P, C>, &Traverser<P, C>) -> Ordering + Send,
    P: Send,
    C: Send,
{
    Selected {
        view: upstream.view(),
        active: Some((upstream, compare)),
        best: None,
    }
}
impl<'g, G, T, F, P, C> Selected<'g, G, T, F, P, C>
where
    G: GraphBase + Sync + ?Sized + 'g,
    T: AsyncTraversal<Position = P, Context = C> + TraversalView<'g, Graph = G>,
    F: FnMut(&Traverser<P, C>, &Traverser<P, C>) -> Ordering + Send,
    P: Send,
    C: Send,
{
    pub(super) async fn async_select_by_next_inner(
        &mut self,
    ) -> Result<Option<Traverser<P, C>>, T::Error> {
        while let Some((upstream, compare)) = &mut self.active {
            match upstream.next().await {
                Ok(Some(candidate)) => retain_best(&mut self.best, compare, candidate),
                terminal => {
                    self.active = None;
                    let best = self.best.take();
                    return terminal.map(|_| best);
                }
            }
        }
        Ok(None)
    }
}
