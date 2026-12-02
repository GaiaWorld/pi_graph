//! 稀疏存储的配对实现；状态和契约均由父模块真实声明。
use super::*;

#[cfg(test)]
mod ordered_tests {
    use super::*;
    use graph_core::*;

    #[test]
    fn complete_order_at_exhausted_version() {
        let mut graph = SparseGraph::<(), ()>::new();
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
            Err(SparseOrderError::MissingNode)
        );
        for invalid in [vec![x], vec![x, x], vec![x, stale]] {
            assert_eq!(
                graph.reorder_out_edges(a, &invalid),
                Err(SparseOrderError::InvalidPermutation)
            );
        }
        assert_eq!(graph.reorder_out_edges(a, &[x, y]), Ok(false));
        assert_eq!(graph.reorder_out_edges(empty, &[]), Ok(false));
        assert_eq!(
            graph.reorder_out_edges(a, &[y, x]),
            Err(SparseOrderError::VersionExhausted)
        );
        assert_eq!(graph.out_edges(a).collect::<Vec<_>>(), vec![x, y]);
        assert_eq!(graph.in_edges(a).collect::<Vec<_>>(), vec![x]);
        assert_eq!(graph.version(), u64::MAX);
        assert_eq!(
            graph.move_out_edge_before(missing, stale, None),
            Err(SparseOrderError::MissingNode)
        );
        assert_eq!(
            graph.move_out_edge_before(a, stale, Some(stale)),
            Err(SparseOrderError::InvalidOutEdge)
        );
        assert_eq!(
            graph.move_out_edge_before(a, x, Some(stale)),
            Err(SparseOrderError::InvalidOutEdge)
        );
        assert_eq!(graph.move_out_edge_before(a, x, Some(x)), Ok(false));
        assert_eq!(graph.move_out_edge_before(a, x, Some(y)), Ok(false));
        assert_eq!(graph.move_out_edge_before(a, y, None), Ok(false));
        assert_eq!(
            graph.move_out_edge_before(a, y, Some(x)),
            Err(SparseOrderError::VersionExhausted)
        );
        assert_eq!(graph.out_edges(a).collect::<Vec<_>>(), vec![x, y]);
        assert_eq!(graph.version(), u64::MAX);
    }
}

impl<N, E> SparseGraph<N, E> {
    pub(super) fn reorder_out_edges_inner(
        &mut self,
        node: SparseNodeId,
        edges: &[SparseEdgeId],
    ) -> Result<bool, SparseOrderError> {
        let current = &self
            .nodes
            .get(node)
            .ok_or(SparseOrderError::MissingNode)?
            .outgoing;
        if edges.len() != current.len() {
            return Err(SparseOrderError::InvalidPermutation);
        }
        let mut seen = std::collections::HashSet::with_capacity(edges.len());
        for &edge in edges {
            if !self
                .edges
                .get(edge)
                .is_some_and(|entry| entry.source == node)
                || !seen.insert(edge)
            {
                return Err(SparseOrderError::InvalidPermutation);
            }
        }
        if current.iter(&self.links).copied().eq(edges.iter().copied()) {
            return Ok(false);
        }
        let version = self
            .next_version()
            .map_err(|_| SparseOrderError::VersionExhausted)?;
        // 保留队列链接结构，只替换出向链接载荷及每条边的反查。
        // 在提交前收集全部链接，提交阶段不分配、不触碰入向链接。
        let links = current
            .iter(&self.links)
            .map(|edge| self.edges[*edge].out_link)
            .collect::<Vec<_>>();
        for (link, &edge) in links.into_iter().zip(edges) {
            self.links[link] = edge;
            self.edges[edge].out_link = link;
        }
        self.version = version;
        Ok(true)
    }

    pub(super) fn move_out_edge_before_inner(
        &mut self,
        node: SparseNodeId,
        edge: SparseEdgeId,
        before: Option<SparseEdgeId>,
    ) -> Result<bool, SparseOrderError> {
        let current = &self
            .nodes
            .get(node)
            .ok_or(SparseOrderError::MissingNode)?
            .outgoing;
        for candidate in std::iter::once(edge).chain(before) {
            if !self
                .edges
                .get(candidate)
                .is_some_and(|entry| entry.source == node)
            {
                return Err(SparseOrderError::InvalidOutEdge);
            }
        }
        let mut outgoing = current.iter(&self.links).copied().collect::<Vec<_>>();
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

impl<N, E> SparseGraph<N, E> {
    pub(super) fn batch_delete_node_inner(
        &mut self,
        id: SparseNodeId,
        ids: &mut crate::common::BatchIds<SparseNodeId, SparseEdgeId>,
    ) -> Result<bool, GraphError> {
        let incident: Vec<_> = self
            .adjacent(id, true)
            .chain(self.adjacent(id, false))
            .collect();
        let result = self.delete_node(id)?;
        if result {
            ids.remove_node(id);
            for edge in incident {
                ids.remove_edge(edge);
            }
        }
        Ok(result)
    }
}

impl<N, E> SparseGraph<N, E> {
    pub(super) fn batch_delete_edge_inner(
        &mut self,
        id: SparseEdgeId,
        ids: &mut crate::common::BatchIds<SparseNodeId, SparseEdgeId>,
    ) -> Result<bool, GraphError> {
        let result = self.delete_edge(id)?;
        if result {
            ids.remove_edge(id);
        }
        Ok(result)
    }
}

impl<N, E> SparseGraph<N, E> {
    pub(super) fn delete_node_inner(&mut self, id: SparseNodeId) -> Result<bool, GraphError> {
        let Some(node) = self.nodes.get(id) else {
            return Ok(false);
        };
        let version = self.next_version()?;
        let mut removed_edges = Vec::with_capacity(node.outgoing.len() + node.incoming.len());
        loop {
            let node = &self.nodes[id];
            let edge = node
                .outgoing
                .iter(&self.links)
                .next()
                .or_else(|| node.incoming.iter(&self.links).next())
                .copied();
            let Some(edge) = edge else {
                break;
            };
            removed_edges.push(self.unlink_edge(edge));
        }
        let removed = self.nodes.remove(id).expect("live node");
        self.node_ids.swap_remove(removed.dense);
        if let Some(moved) = self.node_ids.get(removed.dense) {
            self.nodes[*moved].dense = removed.dense;
        }
        self.slots[id.data().index() as usize] = None;
        self.version = version;
        drop(removed_edges);
        drop(removed);
        Ok(true)
    }
}

impl<N, E> SparseGraph<N, E> {
    pub(super) fn delete_edge_inner(&mut self, id: SparseEdgeId) -> Result<bool, GraphError> {
        if !self.edges.contains_key(id) {
            return Ok(false);
        }
        let version = self.next_version()?;
        let removed = self.unlink_edge(id);
        self.version = version;
        drop(removed);
        Ok(true)
    }
}

impl<N, E> SparseGraph<N, E> {
    pub(super) fn unlink_edge_inner(&mut self, id: SparseEdgeId) -> Edge<E> {
        let removed = self.edges.remove(id).expect("live edge");
        self.nodes[removed.source]
            .outgoing
            .ops(&mut self.links)
            .remove(removed.out_link);
        self.nodes[removed.target]
            .incoming
            .ops(&mut self.links)
            .remove(removed.in_link);
        self.edge_ids.swap_remove(removed.dense);
        if let Some(moved) = self.edge_ids.get(removed.dense) {
            self.edges[*moved].dense = removed.dense;
        }
        removed
    }
}

impl<N, E> SparseGraph<N, E> {
    pub(super) fn add_edge_inner(
        &mut self,
        source: SparseNodeId,
        target: SparseNodeId,
        weight: E,
    ) -> Result<SparseEdgeId, GraphError> {
        if !self.nodes.contains_key(source) || !self.nodes.contains_key(target) {
            return Err(GraphError::MissingEndpoint);
        }
        let version = self.next_version()?;
        self.edge_ids.reserve(1);
        let id = self.edges.insert(Edge {
            weight,
            source,
            target,
            dense: self.edge_ids.len(),
            out_link: LinkId::default(),
            in_link: LinkId::default(),
        });
        let out_link = self.nodes[source]
            .outgoing
            .ops(&mut self.links)
            .push_back(id);
        let in_link = self.nodes[target]
            .incoming
            .ops(&mut self.links)
            .push_back(id);
        self.edges[id].out_link = out_link;
        self.edges[id].in_link = in_link;
        self.edge_ids.push(id);
        self.version = version;
        Ok(id)
    }
}

impl<N, E> SparseGraph<N, E> {
    pub(super) fn add_node_inner(&mut self, weight: N) -> Result<SparseNodeId, GraphError> {
        let version = self.next_version()?;
        self.node_ids.reserve(1);
        let id = self.nodes.insert(Node {
            weight,
            dense: self.node_ids.len(),
            outgoing: Deque::new(),
            incoming: Deque::new(),
        });
        let slot = id.data().index() as usize;
        if self.slots.len() <= slot {
            self.slots.resize(slot + 1, None);
        }
        self.slots[slot] = Some(id);
        self.node_ids.push(id);
        self.version = version;
        Ok(id)
    }
}

impl<N, E> SparseGraph<N, E> {
    pub(super) fn adjacent_inner(&self, id: SparseNodeId, outgoing: bool) -> SparseEdges<'_> {
        SparseEdges {
            inner: self.nodes.get(id).map(|n| {
                if outgoing {
                    n.outgoing.iter(&self.links)
                } else {
                    n.incoming.iter(&self.links)
                }
            }),
        }
    }
}

impl<N, E> SparseGraph<N, E> {
    pub(super) fn edge_data_mut_inner(
        &mut self,
        id: SparseEdgeId,
    ) -> Option<(SparseNodeId, SparseNodeId, &mut E)> {
        self.edges
            .get_mut(id)
            .map(|e| (e.source, e.target, &mut e.weight))
    }
}

impl<N, E> SparseGraph<N, E> {
    pub(super) fn edge_data_inner(
        &self,
        id: SparseEdgeId,
    ) -> Option<(SparseNodeId, SparseNodeId, &E)> {
        self.edges.get(id).map(|e| (e.source, e.target, &e.weight))
    }
}

impl<N, E> SparseGraph<N, E> {
    pub(super) fn node_weight_mut_inner(&mut self, id: SparseNodeId) -> Option<&mut N> {
        self.nodes.get_mut(id).map(|n| &mut n.weight)
    }
}

impl<N, E> SparseGraph<N, E> {
    pub(super) fn node_weight_inner(&self, id: SparseNodeId) -> Option<&N> {
        self.nodes.get(id).map(|n| &n.weight)
    }
}

impl<N, E> SparseGraph<N, E> {
    pub(super) fn edge_keys_inner(&self) -> std::iter::Copied<std::slice::Iter<'_, SparseEdgeId>> {
        self.edge_ids.iter().copied()
    }
}

impl<N, E> SparseGraph<N, E> {
    pub(super) fn node_keys_inner(&self) -> std::iter::Copied<std::slice::Iter<'_, SparseNodeId>> {
        self.node_ids.iter().copied()
    }
}

impl<N, E> SparseGraph<N, E> {
    pub(super) fn next_version_inner(&self) -> Result<u64, GraphError> {
        self.version
            .checked_add(1)
            .ok_or(GraphError::VersionExhausted)
    }
}

impl<N, E> SparseGraph<N, E> {
    pub(super) fn edge_count_inner(&self) -> usize {
        self.edges.len()
    }
}

impl<N, E> SparseGraph<N, E> {
    pub(super) fn node_count_inner(&self) -> usize {
        self.nodes.len()
    }
}

impl<N, E> SparseGraph<N, E> {
    pub(super) fn with_capacity_inner(nodes: usize, edges: usize) -> SparseGraph<N, E> {
        SparseGraph {
            nodes: SlotMap::with_capacity_and_key(nodes),
            edges: SlotMap::with_capacity_and_key(edges),
            links: DequeStorage::with_capacity(edges.saturating_mul(2)),
            node_ids: Vec::with_capacity(nodes),
            edge_ids: Vec::with_capacity(edges),
            slots: Vec::new(),
            version: 0,
        }
    }
}

impl<N, E> SparseGraph<N, E> {
    pub(super) fn new_inner() -> SparseGraph<N, E> {
        SparseGraph::with_capacity(0, 0)
    }
}

/// 克隆实现仅由 SparseGraph::clone 壳调用；链接池与源图隔离。
impl<N: Clone, E: Clone> SparseGraph<N, E> {
    pub(super) fn clone_graph_inner(&self) -> SparseGraph<N, E> {
        let mut nodes = self.nodes.clone();
        let mut edges = self.edges.clone();
        let mut links = DequeStorage::with_capacity(self.edge_ids.len().saturating_mul(2));
        for (id, node) in self.nodes.iter() {
            for edge in node.outgoing.iter(&self.links) {
                let link = nodes[id].outgoing.ops(&mut links).push_back(*edge);
                edges[*edge].out_link = link;
            }
            for edge in node.incoming.iter(&self.links) {
                let link = nodes[id].incoming.ops(&mut links).push_back(*edge);
                edges[*edge].in_link = link;
            }
        }
        SparseGraph {
            nodes,
            edges,
            links,
            node_ids: self.node_ids.clone(),
            edge_ids: self.edge_ids.clone(),
            slots: self.slots.clone(),
            version: self.version,
        }
    }
}

impl<N, E> SparseGraph<N, E> {
    pub(super) fn index_node_at_index_inner(&self, index: usize) -> Option<SparseNodeId> {
        self.slots.get(index).copied().flatten()
    }
}

impl<N, E> SparseGraph<N, E> {
    pub(super) fn index_to_index_inner(&self, id: SparseNodeId) -> usize {
        assert!(self.nodes.contains_key(id));
        id.data().index() as usize
    }
}

impl<N, E> SparseGraph<N, E> {
    pub(super) fn index_node_bound_inner(&self) -> usize {
        self.slots.len()
    }
}

impl<N, E> SparseGraph<N, E> {
    pub(super) fn dense_node_at_dense_inner(&self, index: usize) -> Option<SparseNodeId> {
        self.node_ids.get(index).copied()
    }
}

impl<N, E> SparseGraph<N, E> {
    pub(super) fn dense_to_dense_inner(&self, id: SparseNodeId) -> Option<usize> {
        self.nodes.get(id).map(|node| node.dense)
    }
}

impl<N, E> SparseGraph<N, E> {
    pub(super) fn dense_node_count_inner(&self) -> usize {
        self.node_ids.len()
    }
}

impl_graph_inner!(
    SparseGraph,
    SparseNodeId,
    SparseEdgeId,
    std::iter::Copied<std::slice::Iter<'a, SparseNodeId>>,
    std::iter::Copied<std::slice::Iter<'a, SparseEdgeId>>,
    SparseEdges<'a>,
    SlotVisitMap<SparseNodeId>
);
impl<N, E> super::SparseGraph<N, E> {
    pub(super) fn contains_node_inner(&self, id: super::SparseNodeId) -> bool {
        self.nodes.contains_key(id)
    }
}
impl super::SparseEdges<'_> {
    pub(super) fn next_inner(&mut self) -> Option<super::SparseEdgeId> {
        self.inner.as_mut()?.next().copied()
    }
}
impl<N: Clone> super::Node<N> {
    pub(super) fn clone_node_inner(&self) -> Self {
        Self {
            weight: self.weight.clone(),
            dense: self.dense,
            outgoing: pi_slot_deque::Deque::new(),
            incoming: pi_slot_deque::Deque::new(),
        }
    }
}
impl<E: Clone> super::Edge<E> {
    pub(super) fn clone_edge_inner(&self) -> Self {
        Self {
            weight: self.weight.clone(),
            source: self.source,
            target: self.target,
            dense: self.dense,
            out_link: self.out_link,
            in_link: self.in_link,
        }
    }
}
