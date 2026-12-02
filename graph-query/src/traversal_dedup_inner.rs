//! 按显式键保留首个结果。
use super::*;
pub(super) fn dedup_by<'g, G, T, F, K>(upstream: T, key: F) -> DedupBy<'g, G, T, F, K>
where
    G: GraphBase + ?Sized + 'g,
    T: Traversal + TraversalView<'g, Graph = G>,
    F: FnMut(&T::Position, &T::Context) -> K,
    K: Eq + Hash,
{
    DedupBy {
        view: upstream.view(),
        active: Some((upstream, key, HashSet::new())),
    }
}
impl<'g, G, T, F, K> DedupBy<'g, G, T, F, K>
where
    G: GraphBase + ?Sized + 'g,
    T: Traversal + TraversalView<'g, Graph = G>,
    F: FnMut(&T::Position, &T::Context) -> K,
    K: Eq + Hash,
{
    pub(super) fn next_inner(
        &mut self,
    ) -> Result<Option<Traverser<T::Position, T::Context>>, T::Error> {
        while let Some((upstream, key, seen)) = &mut self.active {
            match upstream.next() {
                Ok(Some(item)) => {
                    if seen.insert(key(&item.position, &item.context)) {
                        return Ok(Some(item));
                    }
                }
                terminal => {
                    self.active = None;
                    return terminal;
                }
            }
        }
        Ok(None)
    }
}
pub(super) fn async_dedup_by<'g, G, T, F, K>(upstream: T, key: F) -> DedupBy<'g, G, T, F, K>
where
    G: GraphBase + Sync + ?Sized + 'g,
    T: AsyncTraversal + TraversalView<'g, Graph = G>,
    F: FnMut(&T::Position, &T::Context) -> K + Send,
    K: Eq + Hash + Send,
{
    DedupBy {
        view: upstream.view(),
        active: Some((upstream, key, HashSet::new())),
    }
}
impl<'g, G, T, F, K> DedupBy<'g, G, T, F, K>
where
    G: GraphBase + Sync + ?Sized + 'g,
    T: AsyncTraversal + TraversalView<'g, Graph = G>,
    F: FnMut(&T::Position, &T::Context) -> K + Send,
    K: Eq + Hash + Send,
{
    pub(super) async fn async_next_inner(
        &mut self,
    ) -> Result<Option<Traverser<T::Position, T::Context>>, T::Error> {
        while let Some((upstream, key, seen)) = &mut self.active {
            match upstream.next().await {
                Ok(Some(item)) => {
                    if seen.insert(key(&item.position, &item.context)) {
                        return Ok(Some(item));
                    }
                }
                terminal => {
                    self.active = None;
                    return terminal;
                }
            }
        }
        Ok(None)
    }
}
