//! await 值输出设计桩。
use super::*;
pub(super) fn await_values<T, F, U, V>(query: T, map: F) -> AwaitValues<T, F, U>
where
    T: AsyncTraversal,
    F: FnMut(Traverser<T::Position, T::Context>) -> U + Send,
    U: Future<Output = Result<V, T::Error>> + Send,
    V: Send,
{
    AwaitValues {
        active: Some((query, map)),
        step: ValueStep::Ready,
    }
}
impl<T, F, U, V> AwaitValues<T, F, U>
where
    T: AsyncTraversal,
    F: FnMut(Traverser<T::Position, T::Context>) -> U + Send,
    U: Future<Output = Result<V, T::Error>> + Send,
    V: Send,
{
    pub(super) async fn next_inner(&mut self) -> Result<Option<V>, T::Error> {
        if let ValueStep::Ready = self.step {
            let (query, map) = self.active.as_mut().expect("Ready owns the active query");
            match query.next().await {
                Ok(Some(item)) => self.step = ValueStep::Applying(Box::pin(map(item))),
                Ok(None) => {
                    self.finish();
                    return Ok(None);
                }
                Err(error) => {
                    self.finish();
                    return Err(error);
                }
            }
        }

        let ValueStep::Applying(future) = &mut self.step else {
            return Ok(None);
        };
        match future.as_mut().await {
            Ok(value) => {
                self.step = ValueStep::Ready;
                Ok(Some(value))
            }
            Err(error) => {
                self.finish();
                Err(error)
            }
        }
    }

    fn finish(&mut self) {
        self.step = ValueStep::Finished;
        self.active = None;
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
