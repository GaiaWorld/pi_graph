//! 标准 Stream 桥接设计桩。
use super::*;
impl<'q, Q, V, E> QueryStream<'q, Q, V, E>
where
    Q: Send + 'q,
    V: Send + 'q,
    E: 'q,
{
    pub(super) fn poll_next_inner(
        self: Pin<&mut Self>,
        cx: &mut Context<'_>,
    ) -> Poll<Option<Result<V, E>>> {
        let this = self.get_mut();
        if matches!(this.step, StreamStep::Ready(_)) {
            if let StreamStep::Ready(query) =
                std::mem::replace(&mut this.step, StreamStep::Finished)
            {
                this.step = StreamStep::Polling((this.advance)(query));
            }
        }
        let StreamStep::Polling(advance) = &mut this.step else {
            return Poll::Ready(None);
        };
        let (query, result) = match advance.as_mut().poll(cx) {
            Poll::Pending => return Poll::Pending,
            Poll::Ready(output) => output,
        };
        this.step = match result {
            Ok(Some(_)) => StreamStep::Ready(query),
            Ok(None) | Err(_) => StreamStep::Finished,
        };
        Poll::Ready(result.transpose())
    }
}
pub(super) fn traversal_stream<'q, T>(
    query: T,
) -> QueryStream<'q, T, Traverser<T::Position, T::Context>, T::Error>
where
    T: AsyncTraversal + 'q,
    T::Error: 'q,
{
    QueryStream {
        step: StreamStep::Ready(query),
        advance: |mut query| {
            Box::pin(async move {
                let result = query.next().await;
                (query, result)
            })
        },
    }
}
pub(super) fn values_stream<'q, T, F, V>(
    query: AsyncValues<T, F>,
) -> QueryStream<'q, AsyncValues<T, F>, V, T::Error>
where
    T: AsyncTraversal + 'q,
    F: FnMut(Traverser<T::Position, T::Context>) -> V + Send + 'q,
    V: Send + 'q,
    T::Error: 'q,
{
    QueryStream {
        step: StreamStep::Ready(query),
        advance: |mut query| {
            Box::pin(async move {
                let result = query.next().await;
                (query, result)
            })
        },
    }
}
pub(super) fn try_values_stream<'q, T, F, V>(
    query: AsyncTryValues<T, F>,
) -> QueryStream<'q, AsyncTryValues<T, F>, V, T::Error>
where
    T: AsyncTraversal + 'q,
    F: FnMut(Traverser<T::Position, T::Context>) -> Result<V, T::Error> + Send + 'q,
    V: Send + 'q,
    T::Error: 'q,
{
    QueryStream {
        step: StreamStep::Ready(query),
        advance: |mut query| {
            Box::pin(async move {
                let result = query.next().await;
                (query, result)
            })
        },
    }
}
pub(super) fn await_values_stream<'q, T, F, U, V>(
    query: AwaitValues<T, F, U>,
) -> QueryStream<'q, AwaitValues<T, F, U>, V, T::Error>
where
    T: AsyncTraversal + 'q,
    F: FnMut(Traverser<T::Position, T::Context>) -> U + Send + 'q,
    U: Future<Output = Result<V, T::Error>> + Send + 'q,
    V: Send + 'q,
    T::Error: 'q,
{
    QueryStream {
        step: StreamStep::Ready(query),
        advance: |mut query| {
            Box::pin(async move {
                let result = query.next().await;
                (query, result)
            })
        },
    }
}
