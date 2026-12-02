//! 全图身份起点的惰性枚举。
use super::*;

fn next_id<I: Iterator>(
    unopened: &mut bool,
    ids: &mut Option<I>,
    open: impl FnOnce() -> I,
) -> Option<I::Item> {
    if std::mem::take(unopened) {
        *ids = Some(open());
    }
    let item = ids.as_mut().and_then(Iterator::next);
    if item.is_none() {
        *ids = None;
    }
    item
}
pub(super) fn all_nodes<G: NodeIds + ?Sized>(view: &G) -> AllNodes<'_, G> {
    AllNodes {
        view,
        unopened: true,
        ids: None,
    }
}
impl<'g, G: NodeIds + ?Sized + 'g> AllNodes<'g, G> {
    pub(super) fn next_inner(
        &mut self,
    ) -> Result<Option<Traverser<NodePosition<G::NodeId>>>, TraversalError<Infallible>> {
        Ok(
            next_id(&mut self.unopened, &mut self.ids, || self.view.node_ids()).map(|id| {
                Traverser {
                    position: NodePosition { id },
                    context: (),
                }
            }),
        )
    }
}
pub(super) fn all_edges<G: EdgeIds + ?Sized>(view: &G) -> AllEdges<'_, G> {
    AllEdges {
        view,
        unopened: true,
        ids: None,
    }
}
impl<'g, G: EdgeIds + ?Sized + 'g> AllEdges<'g, G> {
    pub(super) fn next_inner(
        &mut self,
    ) -> Result<Option<Traverser<EdgePosition<G::EdgeId>>>, TraversalError<Infallible>> {
        Ok(
            next_id(&mut self.unopened, &mut self.ids, || self.view.edge_ids()).map(|id| {
                Traverser {
                    position: EdgePosition { id },
                    context: (),
                }
            }),
        )
    }
}
