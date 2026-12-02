//! Sparse 邻接权重谓词的惰性扫描。
use super::*;
use graph_core::{EdgeAccess, EdgeEndpoints, EdgeRef, InEdges, OutEdges};
impl<N, E, Q: Fn(&E) -> bool + ?Sized> SparseAdjacentMatches<'_, N, E, Q> {
    pub(super) fn next_inner(&mut self) -> Option<SparseEdgeId> {
        loop {
            let id = if let Some(id) = self.outgoing.as_mut().and_then(Iterator::next) {
                id
            } else {
                self.outgoing = None;
                let Some(id) = self.incoming.as_mut().and_then(Iterator::next) else {
                    self.incoming = None;
                    return None;
                };
                if self.skip_incoming_loops
                    && self.graph.endpoints(id) == Some((self.anchor, self.anchor))
                {
                    continue;
                }
                id
            };
            let edge = self
                .graph
                .edge(id)
                .expect("stable adjacency references a live edge");
            if (self.query)(edge.weight()) {
                return Some(id);
            }
        }
    }
}
impl<N, E> SparseGraph<N, E> {
    pub(super) fn search_adjacent_edges_inner<'a, Q: Fn(&E) -> bool + ?Sized>(
        &'a self,
        anchor: SparseNodeId,
        direction: EdgeDirection,
        query: &'a Q,
    ) -> Result<SparseAdjacentMatches<'a, N, E, Q>, Infallible> {
        Ok(SparseAdjacentMatches {
            graph: self,
            anchor,
            outgoing: (direction != EdgeDirection::Incoming).then(|| self.out_edges(anchor)),
            incoming: (direction != EdgeDirection::Outgoing).then(|| self.in_edges(anchor)),
            skip_incoming_loops: direction == EdgeDirection::Both,
            query,
        })
    }
}
