//! 消费式终结操作的执行芯。
use super::*;
pub(super) async fn await_fold<'g, G, T, A, F, U>(
    mut query: T,
    mut accumulator: A,
    mut fold: F,
) -> Result<A, T::Error>
where
    G: graph_core::GraphBase + Sync + ?Sized + 'g,
    T: AsyncTraversal + crate::TraversalView<'g, Graph = G>,
    A: Send,
    F: FnMut(&'g G, A, Traverser<T::Position, T::Context>) -> U + Send,
    U: Future<Output = Result<A, T::Error>> + Send,
{
    let view = query.view();
    loop {
        let next = query.next().await?;
        let Some(item) = next else {
            return Ok(accumulator);
        };
        accumulator = fold(view, accumulator, item).await?;
    }
}
pub(super) fn collect_into<T, B>(mut query: T) -> Result<B, T::Error>
where
    T: Traversal,
    B: Default + Extend<Traverser<T::Position, T::Context>>,
{
    let mut items = B::default();
    while let Some(item) = query.next()? {
        items.extend(std::iter::once(item));
    }
    Ok(items)
}
pub(super) async fn collect_into_async<T, B>(mut query: T) -> Result<B, T::Error>
where
    T: AsyncTraversal,
    B: Default + Extend<Traverser<T::Position, T::Context>> + Send,
{
    let mut items = B::default();
    while let Some(item) = query.next().await? {
        items.extend(std::iter::once(item));
    }
    Ok(items)
}
pub(super) fn count<T: Traversal>(mut query: T) -> Result<usize, CountError<T::Error>> {
    let mut count = 0;
    while let Some(next_count) = count_next(count, query.next())? {
        count = next_count;
    }
    Ok(count)
}

fn count_next<I, E>(
    count: usize,
    next: Result<Option<I>, E>,
) -> Result<Option<usize>, CountError<E>> {
    match next {
        Ok(Some(_)) => count.checked_add(1).map(Some).ok_or(CountError::Overflow),
        Ok(None) => Ok(None),
        Err(error) => Err(CountError::Query(error)),
    }
}

#[cfg(test)]
mod tests {
    use super::{CountError, count_next};

    #[test]
    fn count_distinguishes_the_three_outcomes_at_usize_max() {
        let item = Ok::<_, &str>(Some(()));
        assert_eq!(count_next(usize::MAX - 1, item), Ok(Some(usize::MAX)));
        assert_eq!(count_next(usize::MAX, item), Err(CountError::Overflow));
        assert_eq!(count_next::<(), &str>(usize::MAX, Ok(None)), Ok(None));
        assert_eq!(
            count_next::<(), _>(usize::MAX, Err("read failed")),
            Err(CountError::Query("read failed"))
        );
    }
}
pub(super) async fn count_async<T: AsyncTraversal>(
    mut query: T,
) -> Result<usize, CountError<T::Error>> {
    let mut count = 0;
    while let Some(next_count) = count_next(count, query.next().await)? {
        count = next_count;
    }
    Ok(count)
}
pub(super) fn collect<T>(mut query: T) -> Result<Vec<Traverser<T::Position, T::Context>>, T::Error>
where
    T: Traversal,
{
    let mut items = Vec::new();
    while let Some(item) = query.next()? {
        items.push(item);
    }
    Ok(items)
}
pub(super) fn first<T>(mut query: T) -> Result<Option<Traverser<T::Position, T::Context>>, T::Error>
where
    T: Traversal,
{
    query.next()
}
pub(super) fn fold<T, A, F>(mut query: T, mut accumulator: A, mut fold: F) -> Result<A, T::Error>
where
    T: Traversal,
    F: FnMut(A, Traverser<T::Position, T::Context>) -> A,
{
    while let Some(item) = query.next()? {
        accumulator = fold(accumulator, item);
    }
    Ok(accumulator)
}
pub(super) fn reduce<T, F>(
    mut query: T,
    reduce: F,
) -> Result<Option<Traverser<T::Position, T::Context>>, T::Error>
where
    T: Traversal,
    F: FnMut(
        Traverser<T::Position, T::Context>,
        Traverser<T::Position, T::Context>,
    ) -> Traverser<T::Position, T::Context>,
{
    let Some(first) = query.next()? else {
        return Ok(None);
    };
    fold(query, first, reduce).map(Some)
}
pub(super) async fn collect_async<T>(
    mut query: T,
) -> Result<Vec<Traverser<T::Position, T::Context>>, T::Error>
where
    T: AsyncTraversal,
{
    let mut items = Vec::new();
    while let Some(item) = query.next().await? {
        items.push(item);
    }
    Ok(items)
}
pub(super) async fn first_async<T>(
    mut query: T,
) -> Result<Option<Traverser<T::Position, T::Context>>, T::Error>
where
    T: AsyncTraversal,
{
    query.next().await
}
pub(super) async fn fold_async<T, A, F>(
    mut query: T,
    mut accumulator: A,
    mut fold: F,
) -> Result<A, T::Error>
where
    T: AsyncTraversal,
    F: FnMut(A, Traverser<T::Position, T::Context>) -> A + Send,
    A: Send,
{
    while let Some(item) = query.next().await? {
        accumulator = fold(accumulator, item);
    }
    Ok(accumulator)
}
pub(super) async fn reduce_async<T, F>(
    mut query: T,
    reduce: F,
) -> Result<Option<Traverser<T::Position, T::Context>>, T::Error>
where
    T: AsyncTraversal,
    F: FnMut(
            Traverser<T::Position, T::Context>,
            Traverser<T::Position, T::Context>,
        ) -> Traverser<T::Position, T::Context>
        + Send,
{
    let Some(first) = query.next().await? else {
        return Ok(None);
    };
    fold_async(query, first, reduce).await.map(Some)
}
