//! 指定边身份起点的惰性执行。
use super::*;

pub(super) fn edges_by_id<'g, G, I>(view: &'g G, ids: I) -> EdgesById<'g, G, I::IntoIter>
where
    G: EdgeEndpoints + ?Sized + 'g,
    I: IntoIterator<Item = G::EdgeId>,
{
    EdgesById {
        view,
        ids: Some(ids.into_iter()),
    }
}
impl<'g, G, I> EdgesById<'g, G, I>
where
    G: EdgeEndpoints + ?Sized + 'g,
    I: Iterator<Item = G::EdgeId>,
{
    pub(super) fn next_inner(
        &mut self,
    ) -> Result<Option<Traverser<EdgePosition<G::EdgeId>>>, TraversalError<Infallible>> {
        if let Some(ids) = &mut self.ids {
            for id in ids {
                if self.view.endpoints(id).is_some() {
                    return Ok(Some(Traverser {
                        position: EdgePosition { id },
                        context: (),
                    }));
                }
            }
        }
        self.ids = None;
        Ok(None)
    }
}

pub(super) fn async_edges_by_id<'g, G, I>(view: &'g G, ids: I) -> AsyncEdgesById<'g, G, I::IntoIter>
where
    G: AsyncEdgeEndpoints + ?Sized + 'g,
    I: IntoIterator<Item = G::EdgeId>,
    I::IntoIter: Send,
    G::EdgeId: Send,
{
    AsyncEdgesById {
        view,
        ids: Some(ids.into_iter()),
        step: EdgeSourceStep::Ready,
    }
}
impl<'g, G, I> AsyncEdgesById<'g, G, I>
where
    G: AsyncEdgeEndpoints + ?Sized + 'g,
    I: Iterator<Item = G::EdgeId> + Send,
    G::EdgeId: Send,
{
    pub(super) async fn next_inner(
        &mut self,
    ) -> Result<Option<Traverser<EdgePosition<G::EdgeId>>>, TraversalError<G::Error>> {
        loop {
            match &mut self.step {
                EdgeSourceStep::Ready => {
                    let Some(edge) = self.ids.as_mut().and_then(Iterator::next) else {
                        self.ids = None;
                        self.step = EdgeSourceStep::Finished;
                        return Ok(None);
                    };
                    let pending = Box::pin(self.view.endpoints(edge));
                    self.step = EdgeSourceStep::Checking { edge, pending };
                }
                EdgeSourceStep::Checking { edge, pending } => {
                    let id = *edge;
                    match pending.as_mut().await {
                        Ok(endpoints) => {
                            self.step = EdgeSourceStep::Ready;
                            if endpoints.is_some() {
                                return Ok(Some(Traverser {
                                    position: EdgePosition { id },
                                    context: (),
                                }));
                            }
                        }
                        Err(error) => {
                            self.step = EdgeSourceStep::Finished;
                            self.ids = None;
                            return Err(TraversalError::Execution(error));
                        }
                    }
                }
                EdgeSourceStep::Finished => return Ok(None),
            }
        }
    }
}
