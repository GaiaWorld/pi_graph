//! 异步全图身份起点的惰性执行。
use super::*;

impl<'g, R: AsyncCursor<Error = E>, E> AllStep<'g, R, E> {
    async fn next_id<F>(
        &mut self,
        open: impl FnOnce() -> F + Send,
    ) -> Result<Option<R::Item>, TraversalError<E>>
    where
        F: Future<Output = Result<R, E>> + Send + 'g,
    {
        if matches!(self, Self::New) {
            *self = Self::Opening(Box::pin(open()));
        }
        if let Self::Opening(pending) = self {
            match pending.as_mut().await {
                Ok(cursor) => *self = Self::Reading(cursor),
                Err(error) => {
                    *self = Self::Finished;
                    return Err(TraversalError::Execution(error));
                }
            }
        }
        let Self::Reading(cursor) = self else {
            return Ok(None);
        };
        let item = cursor.next().await;
        if !matches!(item, Ok(Some(_))) {
            *self = Self::Finished;
        }
        item.map_err(TraversalError::Execution)
    }
}
pub(super) fn async_all_nodes<G: AsyncNodeIds + ?Sized>(view: &G) -> AsyncAllNodes<'_, G>
where
    G::NodeId: Send,
{
    AsyncAllNodes {
        view,
        step: AllStep::New,
    }
}
impl<'g, G: AsyncNodeIds + ?Sized + 'g> AsyncAllNodes<'g, G>
where
    G::NodeId: Send,
{
    pub(super) async fn next_inner(
        &mut self,
    ) -> Result<Option<Traverser<NodePosition<G::NodeId>>>, TraversalError<G::Error>> {
        self.step.next_id(|| self.view.node_ids()).await.map(|id| {
            id.map(|id| Traverser {
                position: NodePosition { id },
                context: (),
            })
        })
    }
}
pub(super) fn async_all_edges<G: AsyncEdgeIds + ?Sized>(view: &G) -> AsyncAllEdges<'_, G>
where
    G::EdgeId: Send,
{
    AsyncAllEdges {
        view,
        step: AllStep::New,
    }
}
impl<'g, G: AsyncEdgeIds + ?Sized + 'g> AsyncAllEdges<'g, G>
where
    G::EdgeId: Send,
{
    pub(super) async fn next_inner(
        &mut self,
    ) -> Result<Option<Traverser<EdgePosition<G::EdgeId>>>, TraversalError<G::Error>> {
        self.step.next_id(|| self.view.edge_ids()).await.map(|id| {
            id.map(|id| Traverser {
                position: EdgePosition { id },
                context: (),
            })
        })
    }
}
