//! 可失败值输出设计桩。
use super::*;
impl<T, F, V> TryValues<T, F>
where
    T: Traversal,
    F: FnMut(Traverser<T::Position, T::Context>) -> Result<V, T::Error>,
{
    pub(super) fn next_inner(&mut self) -> Option<Result<V, T::Error>> {
        let (query, map) = self.active.as_mut()?;
        let result = query.next().and_then(|item| item.map(map).transpose());
        if !matches!(result, Ok(Some(_))) {
            self.active = None;
        }
        result.transpose()
    }
}
pub(super) fn try_values<T, F, V>(query: T, map: F) -> TryValues<T, F>
where
    T: Traversal,
    F: FnMut(Traverser<T::Position, T::Context>) -> Result<V, T::Error>,
{
    TryValues {
        active: Some((query, map)),
    }
}
impl<T, F, V> AsyncTryValues<T, F>
where
    T: AsyncTraversal,
    F: FnMut(Traverser<T::Position, T::Context>) -> Result<V, T::Error> + Send,
    V: Send,
{
    pub(super) async fn next_inner(&mut self) -> Result<Option<V>, T::Error> {
        let Some((query, map)) = &mut self.active else {
            return Ok(None);
        };
        let result = query
            .next()
            .await
            .and_then(|item| item.map(map).transpose());
        if !matches!(result, Ok(Some(_))) {
            self.active = None;
        }
        result
    }
    pub(super) async fn collect_into_async_inner<B>(mut self) -> Result<B, T::Error>
    where
        B: Default + Extend<V> + Send,
    {
        let mut values = B::default();
        while let Some(value) = self.next_inner().await? {
            values.extend(std::iter::once(value));
        }
        Ok(values)
    }
}
pub(super) fn async_try_values<T, F, V>(query: T, map: F) -> AsyncTryValues<T, F>
where
    T: AsyncTraversal,
    F: FnMut(Traverser<T::Position, T::Context>) -> Result<V, T::Error> + Send,
    V: Send,
{
    AsyncTryValues {
        active: Some((query, map)),
    }
}
