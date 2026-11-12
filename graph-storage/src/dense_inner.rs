//! 稠密存储的配对实现；状态和契约均由父模块真实声明。
use super::*;

#[cfg(test)]
mod ordered_tests {
    use super::*;
    use graph_core::*;

    #[test]
    fn complete_order_at_exhausted_version() {
        let mut graph = DenseGraph::<(), ()>::new();
        let a = graph.insert_node(()).unwrap();
        let empty = graph.insert_node(()).unwrap();
        let missing = graph.insert_node(()).unwrap();
        graph.remove_node(missing).unwrap();
        let x = graph.insert_edge(a, a, ()).unwrap();
        let y = graph.insert_edge(a, empty, ()).unwrap();
        let stale = graph.insert_edge(a, a, ()).unwrap();
        graph.remove_edge(stale).unwrap();
        graph.version = u64::MAX;
        assert_eq!(
            graph.reorder_out_edges(missing, &[stale]),
            Err(DenseOrderError::MissingNode)
        );
        for invalid in [vec![x], vec![x, x], vec![x, stale]] {
            assert_eq!(
                graph.reorder_out_edges(a, &invalid),
                Err(DenseOrderError::InvalidPermutation)
            );
        }
        assert_eq!(graph.reorder_out_edges(a, &[x, y]), Ok(false));
        assert_eq!(graph.reorder_out_edges(empty, &[]), Ok(false));
        assert_eq!(
            graph.reorder_out_edges(a, &[y, x]),
            Err(DenseOrderError::VersionExhausted)
        );
        assert_eq!(graph.out_edges(a).collect::<Vec<_>>(), vec![x, y]);
        assert_eq!(graph.in_edges(a).collect::<Vec<_>>(), vec![x]);
        assert_eq!(graph.version(), u64::MAX);
        assert_eq!(
            graph.move_out_edge_before(missing, stale, None),
            Err(DenseOrderError::MissingNode)
        );
        assert_eq!(
            graph.move_out_edge_before(a, stale, Some(stale)),
            Err(DenseOrderError::InvalidOutEdge)
        );
        assert_eq!(
            graph.move_out_edge_before(a, x, Some(stale)),
            Err(DenseOrderError::InvalidOutEdge)
        );
        assert_eq!(graph.move_out_edge_before(a, x, Some(x)), Ok(false));
        assert_eq!(graph.move_out_edge_before(a, x, Some(y)), Ok(false));
        assert_eq!(graph.move_out_edge_before(a, y, None), Ok(false));
        assert_eq!(
            graph.move_out_edge_before(a, y, Some(x)),
            Err(DenseOrderError::VersionExhausted)
        );
        assert_eq!(graph.out_edges(a).collect::<Vec<_>>(), vec![x, y]);
        assert_eq!(graph.version(), u64::MAX);
    }
}

impl<N, E> DenseGraph<N, E> {
    pub(super) fn reorder_out_edges_inner(
        &mut self,
        node: DenseNodeId,
        edges: &[DenseEdgeId],
    ) -> Result<bool, DenseOrderError> {
        if !self.valid_node(node) {
            return Err(DenseOrderError::MissingNode);
        }
        let current = &self.nodes[node.index].outgoing;
        if edges.len() != current.len() {
            return Err(DenseOrderError::InvalidPermutation);
        }
        let mut seen = std::collections::HashSet::with_capacity(edges.len());
        for &edge in edges {
            if !self.valid_edge(edge) || self.edges[edge.index].source != node || !seen.insert(edge)
            {
                return Err(DenseOrderError::InvalidPermutation);
            }
        }
        if edges == current.as_slice() {
            return Ok(false);
        }
        let version = self
            .next_version()
            .map_err(|_| DenseOrderError::VersionExhausted)?;
        let outgoing = edges.to_vec();
        self.nodes[node.index].outgoing = outgoing;
        self.version = version;
        Ok(true)
    }

    pub(super) fn move_out_edge_before_inner(
        &mut self,
        node: DenseNodeId,
        edge: DenseEdgeId,
        before: Option<DenseEdgeId>,
    ) -> Result<bool, DenseOrderError> {
        if !self.valid_node(node) {
            return Err(DenseOrderError::MissingNode);
        }
        for candidate in std::iter::once(edge).chain(before) {
            if !self.valid_edge(candidate) || self.edges[candidate.index].source != node {
                return Err(DenseOrderError::InvalidOutEdge);
            }
        }
        let mut outgoing = self.nodes[node.index].outgoing.clone();
        if before != Some(edge) {
            outgoing.retain(|&id| id != edge);
            let position = before
                .and_then(|target| outgoing.iter().position(|&id| id == target))
                .unwrap_or(outgoing.len());
            outgoing.insert(position, edge);
        }
        graph_core::ReorderOutEdges::reorder_out_edges(self, node, &outgoing)
    }
}

impl<N, E> DenseGraph<N, E> {
    pub(super) fn batch_delete_node_inner(
        &mut self,
        id: DenseNodeId,
        ids: &mut crate::common::BatchIds<DenseNodeId, DenseEdgeId>,
    ) -> Result<bool, GraphError> {
        self.delete_node_tracked(id, Some(ids))
    }
}

impl<N, E> DenseGraph<N, E> {
    pub(super) fn batch_delete_edge_inner(
        &mut self,
        id: DenseEdgeId,
        ids: &mut crate::common::BatchIds<DenseNodeId, DenseEdgeId>,
    ) -> Result<bool, GraphError> {
        if !self.valid_edge(id) {
            return Ok(false);
        }
        let moved = DenseEdgeId {
            index: self.edges.len() - 1,
            generation: self.edges.last().expect("nonempty edges").generation,
        };
        let result = self.delete_edge(id)?;
        ids.remove_edge(id);
        if moved != id {
            ids.relocate_edge(
                moved,
                DenseEdgeId {
                    index: id.index,
                    generation: moved.generation,
                },
            );
        }
        Ok(result)
    }
}

impl<N, E> DenseGraph<N, E> {
    pub(super) fn delete_node_tracked_inner(
        &mut self,
        id: DenseNodeId,
        mut ids: Option<&mut crate::common::BatchIds<DenseNodeId, DenseEdgeId>>,
    ) -> Result<bool, GraphError> {
        if !self.valid_node(id) {
            return Ok(false);
        }
        let version = self.next_version()?;
        let mut removed_edges = Vec::with_capacity(
            self.nodes[id.index].outgoing.len() + self.nodes[id.index].incoming.len(),
        );
        while let Some(edge) = self.nodes[id.index]
            .outgoing
            .last()
            .copied()
            .or_else(|| self.nodes[id.index].incoming.last().copied())
        {
            let moved = DenseEdgeId {
                index: self.edges.len() - 1,
                generation: self.edges.last().expect("nonempty edges").generation,
            };
            removed_edges.push(self.unlink_edge(edge));
            if let Some(ids) = ids.as_deref_mut() {
                ids.remove_edge(edge);
                if moved != edge {
                    ids.relocate_edge(
                        moved,
                        DenseEdgeId {
                            index: edge.index,
                            generation: moved.generation,
                        },
                    );
                }
            }
        }
        let last = self.nodes.len() - 1;
        let removed = self.nodes.swap_remove(id.index);
        if id.index != last {
            let node = &self.nodes[id.index];
            let from = DenseNodeId {
                index: last,
                generation: node.generation,
            };
            let to = DenseNodeId {
                index: id.index,
                generation: node.generation,
            };
            for edge in &node.outgoing {
                self.edges[edge.index].source = to;
            }
            for edge in &node.incoming {
                self.edges[edge.index].target = to;
            }
            if let Some(ids) = ids.as_deref_mut() {
                ids.relocate_node(from, to);
            }
        }
        if let Some(ids) = ids {
            ids.remove_node(id);
        }
        self.version = version;
        drop(removed_edges);
        drop(removed);
        Ok(true)
    }
}

impl<N, E> DenseGraph<N, E> {
    pub(super) fn delete_node_inner(&mut self, id: DenseNodeId) -> Result<bool, GraphError> {
        self.delete_node_tracked(id, None)
    }
}

impl<N, E> DenseGraph<N, E> {
    pub(super) fn unlink_edge_inner(&mut self, id: DenseEdgeId) -> Edge<E> {
        let last = self.edges.len() - 1;
        let removed = self.edges.swap_remove(id.index);
        self.nodes[removed.source.index]
            .outgoing
            .retain(|edge| *edge != id);
        self.nodes[removed.target.index]
            .incoming
            .retain(|edge| *edge != id);
        if id.index != last {
            let moved = &self.edges[id.index];
            let from = DenseEdgeId {
                index: last,
                generation: moved.generation,
            };
            let to = DenseEdgeId {
                index: id.index,
                generation: moved.generation,
            };
            for edge in &mut self.nodes[moved.source.index].outgoing {
                if *edge == from {
                    *edge = to;
                }
            }
            for edge in &mut self.nodes[moved.target.index].incoming {
                if *edge == from {
                    *edge = to;
                }
            }
        }
        removed
    }
}

impl<N, E> DenseGraph<N, E> {
    pub(super) fn delete_edge_inner(&mut self, id: DenseEdgeId) -> Result<bool, GraphError> {
        if !self.valid_edge(id) {
            return Ok(false);
        }
        let version = self.next_version()?;
        let removed = self.unlink_edge(id);
        self.version = version;
        drop(removed);
        Ok(true)
    }
}

impl<N, E> DenseGraph<N, E> {
    pub(super) fn add_edge_inner(
        &mut self,
        source: DenseNodeId,
        target: DenseNodeId,
        weight: E,
    ) -> Result<DenseEdgeId, GraphError> {
        if !self.valid_node(source) || !self.valid_node(target) {
            return Err(GraphError::MissingEndpoint);
        }
        let generation = self.next_version()?;
        let id = DenseEdgeId {
            index: self.edges.len(),
            generation,
        };
        self.edges.reserve(1);
        self.nodes[source.index].outgoing.reserve(1);
        self.nodes[target.index].incoming.reserve(1);
        self.edges.push(Edge {
            weight,
            generation,
            source,
            target,
        });
        self.nodes[source.index].outgoing.push(id);
        self.nodes[target.index].incoming.push(id);
        self.version = generation;
        Ok(id)
    }
}

impl<N, E> DenseGraph<N, E> {
    pub(super) fn add_node_inner(&mut self, weight: N) -> Result<DenseNodeId, GraphError> {
        let generation = self.next_version()?;
        let id = DenseNodeId {
            index: self.nodes.len(),
            generation,
        };
        self.nodes.push(Node {
            weight,
            generation,
            outgoing: Vec::new(),
            incoming: Vec::new(),
        });
        self.version = generation;
        Ok(id)
    }
}

impl<N, E> DenseGraph<N, E> {
    pub(super) fn adjacent_inner(
        &self,
        id: DenseNodeId,
        outgoing: bool,
    ) -> std::iter::Copied<std::slice::Iter<'_, DenseEdgeId>> {
        let edges = if self.valid_node(id) {
            let n = &self.nodes[id.index];
            if outgoing {
                n.outgoing.as_slice()
            } else {
                n.incoming.as_slice()
            }
        } else {
            &[]
        };
        edges.iter().copied()
    }
}

impl<N, E> DenseGraph<N, E> {
    pub(super) fn edge_data_mut_inner(
        &mut self,
        id: DenseEdgeId,
    ) -> Option<(DenseNodeId, DenseNodeId, &mut E)> {
        if !self.valid_edge(id) {
            return None;
        }
        let e = &mut self.edges[id.index];
        Some((e.source, e.target, &mut e.weight))
    }
}

impl<N, E> DenseGraph<N, E> {
    pub(super) fn edge_data_inner(
        &self,
        id: DenseEdgeId,
    ) -> Option<(DenseNodeId, DenseNodeId, &E)> {
        if !self.valid_edge(id) {
            return None;
        }
        let e = &self.edges[id.index];
        Some((e.source, e.target, &e.weight))
    }
}

impl<N, E> DenseGraph<N, E> {
    pub(super) fn node_weight_mut_inner(&mut self, id: DenseNodeId) -> Option<&mut N> {
        if !self.valid_node(id) {
            return None;
        }
        Some(&mut self.nodes[id.index].weight)
    }
}

impl<N, E> DenseGraph<N, E> {
    pub(super) fn node_weight_inner(&self, id: DenseNodeId) -> Option<&N> {
        self.valid_node(id).then(|| &self.nodes[id.index].weight)
    }
}

impl<N, E> DenseGraph<N, E> {
    pub(super) fn edge_keys_inner(&self) -> DenseEdges<'_, E> {
        DenseEdges {
            edges: self.edges.iter().enumerate(),
        }
    }
}

impl<N, E> DenseGraph<N, E> {
    pub(super) fn node_keys_inner(&self) -> DenseNodes<'_, N> {
        DenseNodes {
            nodes: self.nodes.iter().enumerate(),
        }
    }
}

impl<N, E> DenseGraph<N, E> {
    pub(super) fn valid_edge_inner(&self, id: DenseEdgeId) -> bool {
        self.edges
            .get(id.index)
            .is_some_and(|e| e.generation == id.generation)
    }
}

impl<N, E> DenseGraph<N, E> {
    pub(super) fn valid_node_inner(&self, id: DenseNodeId) -> bool {
        self.nodes
            .get(id.index)
            .is_some_and(|n| n.generation == id.generation)
    }
}

impl<N, E> DenseGraph<N, E> {
    pub(super) fn next_version_inner(&self) -> Result<u64, GraphError> {
        self.version
            .checked_add(1)
            .ok_or(GraphError::VersionExhausted)
    }
}

impl<N, E> DenseGraph<N, E> {
    pub(super) fn edge_count_inner(&self) -> usize {
        self.edges.len()
    }
}

impl<N, E> DenseGraph<N, E> {
    pub(super) fn node_count_inner(&self) -> usize {
        self.nodes.len()
    }
}

impl<N, E> DenseGraph<N, E> {
    pub(super) fn with_capacity_inner(nodes: usize, edges: usize) -> DenseGraph<N, E> {
        DenseGraph {
            nodes: Vec::with_capacity(nodes),
            edges: Vec::with_capacity(edges),
            version: 0,
        }
    }
}

impl<N, E> DenseGraph<N, E> {
    pub(super) fn new_inner() -> DenseGraph<N, E> {
        DenseGraph::with_capacity(0, 0)
    }
}

impl<N, E> DenseGraph<N, E> {
    pub(super) fn index_node_at_index_inner(&self, index: usize) -> Option<DenseNodeId> {
        self.nodes.get(index).map(|node| DenseNodeId {
            index,
            generation: node.generation,
        })
    }
}

impl<N, E> DenseGraph<N, E> {
    pub(super) fn index_to_index_inner(&self, id: DenseNodeId) -> usize {
        assert!(self.valid_node(id));
        id.index
    }
}

impl<N, E> DenseGraph<N, E> {
    pub(super) fn index_node_bound_inner(&self) -> usize {
        self.nodes.len()
    }
}

impl<N, E> DenseGraph<N, E> {
    pub(super) fn dense_node_at_dense_inner(&self, index: usize) -> Option<DenseNodeId> {
        self.node_at_index(index)
    }
}

impl<N, E> DenseGraph<N, E> {
    pub(super) fn dense_to_dense_inner(&self, id: DenseNodeId) -> Option<usize> {
        self.valid_node(id).then_some(id.index)
    }
}

impl<N, E> DenseGraph<N, E> {
    pub(super) fn dense_node_count_inner(&self) -> usize {
        self.nodes.len()
    }
}

impl_graph_inner!(
    DenseGraph,
    DenseNodeId,
    DenseEdgeId,
    DenseNodes<'a, N>,
    DenseEdges<'a, E>,
    std::iter::Copied<std::slice::Iter<'a, DenseEdgeId>>,
    VecVisitMap
);
