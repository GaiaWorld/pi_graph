//! Walker 到固定视图查询的桥接。
use super::*;
pub(super) fn walk<'g, G: GraphBase + ?Sized, W: Walker<G>>(
    view: &'g G,
    walker: W,
) -> WalkSource<'g, G, W> {
    WalkSource {
        view,
        walker: Some(walker),
    }
}
pub(super) fn async_walk<'g, G, W>(walker: W) -> AsyncWalkSource<'g, G, W>
where
    G: GraphBase + Sync + ?Sized + 'g,
    W: AsyncWalker<NodeId = G::NodeId> + TraversalView<'g, Graph = G>,
    G::NodeId: Send,
{
    AsyncWalkSource {
        view: walker.view(),
        walker: Some(walker),
    }
}
impl<G: GraphBase + ?Sized, W: Walker<G>> WalkSource<'_, G, W> {
    pub(super) fn next_inner(
        &mut self,
    ) -> Result<Option<Traverser<NodePosition<G::NodeId>>>, TraversalError<Infallible>> {
        let Some(walker) = &mut self.walker else {
            return Ok(None);
        };
        let result = walker.next(self.view);
        if result.is_none() {
            self.walker = None;
        }
        Ok(result.map(|id| Traverser {
            position: NodePosition { id },
            context: (),
        }))
    }
}
impl<G, W> AsyncWalkSource<'_, G, W>
where
    G: GraphBase + Sync + ?Sized,
    W: AsyncWalker<NodeId = G::NodeId>,
    G::NodeId: Send,
{
    pub(super) async fn next_inner(
        &mut self,
    ) -> Result<Option<Traverser<NodePosition<G::NodeId>>>, TraversalError<W::Error>> {
        let Some(walker) = &mut self.walker else {
            return Ok(None);
        };
        let result = walker.next().await;
        if !matches!(result, Ok(Some(_))) {
            self.walker = None;
        }
        result
            .map(|id| {
                id.map(|id| Traverser {
                    position: NodePosition { id },
                    context: (),
                })
            })
            .map_err(TraversalError::Execution)
    }
}
