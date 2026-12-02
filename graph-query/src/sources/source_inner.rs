//! 指定身份起点的惰性执行。
use super::{AsyncNodesById, NodeSourceStep, NodesById};
use crate::{NodePosition, TraversalError, Traverser};
use graph_core::{AsyncNodePresence, NodePresence};
use std::convert::Infallible;

pub(super) fn nodes_by_id<G, I>(view: &G, ids: I) -> NodesById<'_, G, I::IntoIter>
where
    G: NodePresence + ?Sized,
    I: IntoIterator<Item = G::NodeId>,
{
    NodesById {
        view,
        ids: Some(ids.into_iter()),
    }
}

impl<G, I> NodesById<'_, G, I>
where
    G: NodePresence + ?Sized,
    I: Iterator<Item = G::NodeId>,
{
    pub(super) fn next_inner(
        &mut self,
    ) -> Result<Option<Traverser<NodePosition<G::NodeId>>>, TraversalError<Infallible>> {
        if let Some(ids) = &mut self.ids {
            for id in ids {
                if self.view.contains_node(id) {
                    return Ok(Some(Traverser {
                        position: NodePosition { id },
                        context: (),
                    }));
                }
            }
        }
        self.ids = None;
        Ok(None)
    }
}

pub(super) fn async_nodes_by_id<G, I>(view: &G, ids: I) -> AsyncNodesById<'_, G, I::IntoIter>
where
    G: AsyncNodePresence + ?Sized,
    G::NodeId: Send,
    I: IntoIterator<Item = G::NodeId>,
    I::IntoIter: Send,
{
    AsyncNodesById {
        view,
        ids: Some(ids.into_iter()),
        step: NodeSourceStep::Ready,
    }
}

impl<G, I> AsyncNodesById<'_, G, I>
where
    G: AsyncNodePresence + ?Sized,
    G::NodeId: Send,
    I: Iterator<Item = G::NodeId> + Send,
{
    pub(super) async fn next_inner(
        &mut self,
    ) -> Result<Option<Traverser<NodePosition<G::NodeId>>>, TraversalError<G::Error>> {
        loop {
            match &mut self.step {
                NodeSourceStep::Ready => {
                    let Some(node) = self.ids.as_mut().and_then(Iterator::next) else {
                        self.ids = None;
                        self.step = NodeSourceStep::Finished;
                        return Ok(None);
                    };
                    let pending = Box::pin(self.view.contains_node(node));
                    self.step = NodeSourceStep::Checking { node, pending };
                }
                NodeSourceStep::Checking { node, pending } => {
                    let id = *node;
                    match pending.as_mut().await {
                        Ok(present) => {
                            self.step = NodeSourceStep::Ready;
                            if present {
                                return Ok(Some(Traverser {
                                    position: NodePosition { id },
                                    context: (),
                                }));
                            }
                        }
                        Err(error) => {
                            self.step = NodeSourceStep::Finished;
                            self.ids = None;
                            return Err(TraversalError::Execution(error));
                        }
                    }
                }
                NodeSourceStep::Finished => return Ok(None),
            }
        }
    }
}
