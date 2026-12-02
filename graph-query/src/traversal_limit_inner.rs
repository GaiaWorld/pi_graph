//! 单结果源、迭代适配与整流限量。
use super::*;
pub(super) fn traversal_iter<T: Traversal>(upstream: T) -> TraversalIter<T> {
    TraversalIter {
        upstream: Some(upstream),
    }
}
impl<T: Traversal> TraversalIter<T> {
    pub(super) fn next_inner(
        &mut self,
    ) -> Option<Result<Traverser<T::Position, T::Context>, T::Error>> {
        let result = self.upstream.as_mut()?.next();
        if !matches!(result, Ok(Some(_))) {
            self.upstream = None;
        }
        result.transpose()
    }
}
pub(super) fn seed<'g, G, P, C, E>(view: &'g G, item: Traverser<P, C>) -> Seed<'g, G, P, C, E>
where
    G: GraphBase + ?Sized + 'g,
{
    Seed {
        view,
        item: Some(item),
        error: PhantomData,
    }
}
impl<'g, G, P, C, E> Seed<'g, G, P, C, E>
where
    G: GraphBase + ?Sized + 'g,
{
    pub(super) fn next_inner(&mut self) -> Result<Option<Traverser<P, C>>, TraversalError<E>> {
        Ok(self.item.take())
    }
}
impl<'g, G: GraphBase + ?Sized, T> Take<'g, G, T> {
    fn record_result<A, E>(&mut self, result: &Result<Option<A>, E>) {
        if matches!(result, Ok(Some(_))) {
            self.remaining -= 1;
        } else {
            self.remaining = 0;
        }
        if self.remaining == 0 {
            self.upstream = None;
        }
    }

    fn new(view: &'g G, upstream: T, remaining: usize) -> Self {
        Self {
            view,
            upstream: (remaining != 0).then_some(upstream),
            remaining,
        }
    }
}

pub(super) fn take<'g, G, T>(upstream: T, limit: usize) -> Take<'g, G, T>
where
    G: GraphBase + ?Sized + 'g,
    T: Traversal + TraversalView<'g, Graph = G>,
{
    Take::new(upstream.view(), upstream, limit)
}
impl<'g, G, T> Take<'g, G, T>
where
    G: GraphBase + ?Sized + 'g,
    T: Traversal + TraversalView<'g, Graph = G>,
{
    pub(super) fn next_inner(
        &mut self,
    ) -> Result<Option<Traverser<T::Position, T::Context>>, T::Error> {
        let Some(upstream) = &mut self.upstream else {
            return Ok(None);
        };
        let result = upstream.next();
        self.record_result(&result);
        result
    }
}
pub(super) fn async_seed<'g, G, P, C, E>(view: &'g G, item: Traverser<P, C>) -> Seed<'g, G, P, C, E>
where
    G: GraphBase + Sync + ?Sized + 'g,
    P: Send,
    C: Send,
{
    seed(view, item)
}
impl<'g, G, P, C, E> Seed<'g, G, P, C, E>
where
    G: GraphBase + Sync + ?Sized + 'g,
    P: Send,
    C: Send,
{
    pub(super) async fn async_next_inner(
        &mut self,
    ) -> Result<Option<Traverser<P, C>>, TraversalError<E>> {
        self.next_inner()
    }
}
pub(super) fn async_take<'g, G, T>(upstream: T, limit: usize) -> Take<'g, G, T>
where
    G: GraphBase + Sync + ?Sized + 'g,
    T: AsyncTraversal + TraversalView<'g, Graph = G>,
{
    Take::new(upstream.view(), upstream, limit)
}
impl<'g, G, T> Take<'g, G, T>
where
    G: GraphBase + Sync + ?Sized + 'g,
    T: AsyncTraversal + TraversalView<'g, Graph = G>,
{
    pub(super) async fn async_next_inner(
        &mut self,
    ) -> Result<Option<Traverser<T::Position, T::Context>>, T::Error> {
        let Some(upstream) = &mut self.upstream else {
            return Ok(None);
        };
        let result = upstream.next().await;
        self.record_result(&result);
        result
    }
}
