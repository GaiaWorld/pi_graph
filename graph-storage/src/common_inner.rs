//! 公共批前映射实现及存储协议方法生成；宏只由各存储配对芯调用。
use super::*;

macro_rules! impl_graph_inner {
    ($graph:ident, $node:ty, $edge:ty, $nodes:ty, $edges:ty, $adj:ty, $map:ty) => {
        impl<N, E> $graph<N, E> {
            pub(super) fn protocol_batch_storage_add_node_inner(
                &mut self,
                weight: N,
            ) -> Result<$node, $crate::GraphError> {
                self.add_node(weight)
            }
        }
        impl<N, E> $graph<N, E> {
            pub(super) fn protocol_batch_storage_add_edge_inner(
                &mut self,
                source: $node,
                target: $node,
                weight: E,
            ) -> Result<$edge, $crate::GraphError> {
                self.add_edge(source, target, weight)
            }
        }
        impl<N, E> $graph<N, E> {
            pub(super) fn protocol_batch_storage_batch_delete_node_inner(
                &mut self,
                id: $node,
                ids: &mut $crate::common::BatchIds<$node, $edge>,
            ) -> Result<bool, $crate::GraphError> {
                self.batch_delete_node(id, ids)
            }
        }
        impl<N, E> $graph<N, E> {
            pub(super) fn protocol_batch_storage_batch_delete_edge_inner(
                &mut self,
                id: $edge,
                ids: &mut $crate::common::BatchIds<$node, $edge>,
            ) -> Result<bool, $crate::GraphError> {
                self.batch_delete_edge(id, ids)
            }
        }
        impl<N, E> $graph<N, E> {
            pub(super) fn protocol_default_default_inner() -> Self {
                Self::new()
            }
        }
        impl<N, E> $graph<N, E> {
            pub(super) fn protocol_node_ids_node_ids_inner(
                &self,
            ) -> <Self as graph_core::NodeIds>::NodeIds<'_> {
                self.node_keys()
            }
        }
        impl<N, E> $graph<N, E> {
            pub(super) fn protocol_edge_ids_edge_ids_inner(
                &self,
            ) -> <Self as graph_core::EdgeIds>::EdgeIds<'_> {
                self.edge_keys()
            }
        }
        impl<N, E> $graph<N, E> {
            pub(super) fn protocol_node_access_node_inner(
                &self,
                id: $node,
            ) -> Option<<Self as graph_core::NodeAccess>::NodeRef<'_>> {
                self.node_weight(id)
                    .map(|weight| graph_core::NodeReference::new(id, weight))
            }
        }
        impl<N, E> $graph<N, E> {
            pub(super) fn protocol_node_mut_node_mut_inner(
                &mut self,
                id: $node,
            ) -> Option<<Self as graph_core::NodeMut>::NodeRefMut<'_>> {
                self.node_weight_mut(id)
                    .map(|weight| graph_core::NodeReference::new(id, weight))
            }
        }
        impl<N, E> $graph<N, E> {
            pub(super) fn protocol_edge_access_edge_inner(
                &self,
                id: $edge,
            ) -> Option<<Self as graph_core::EdgeAccess>::EdgeRef<'_>> {
                self.edge_data(id).map(|(source, target, weight)| {
                    graph_core::EdgeReference::new(id, source, target, weight)
                })
            }
        }
        impl<N, E> $graph<N, E> {
            pub(super) fn protocol_edge_mut_edge_mut_inner(
                &mut self,
                id: $edge,
            ) -> Option<<Self as graph_core::EdgeMut>::EdgeRefMut<'_>> {
                self.edge_data_mut(id).map(|(source, target, weight)| {
                    graph_core::EdgeReference::new(id, source, target, weight)
                })
            }
        }
        impl<N, E> $graph<N, E> {
            pub(super) fn protocol_edge_endpoints_endpoints_inner(
                &self,
                id: $edge,
            ) -> Option<($node, $node)> {
                self.edge_data(id)
                    .map(|(source, target, _)| (source, target))
            }
        }
        impl<N, E> $graph<N, E> {
            pub(super) fn protocol_out_edges_out_edges_inner(
                &self,
                node: $node,
            ) -> <Self as graph_core::OutEdges>::OutEdges<'_> {
                self.adjacent(node, true)
            }
        }
        impl<N, E> $graph<N, E> {
            pub(super) fn protocol_in_edges_in_edges_inner(
                &self,
                node: $node,
            ) -> <Self as graph_core::InEdges>::InEdges<'_> {
                self.adjacent(node, false)
            }
        }
        impl<N, E> $graph<N, E> {
            pub(super) fn protocol_out_neighbors_out_neighbors_inner(
                &self,
                node: $node,
            ) -> <Self as graph_core::OutNeighbors>::OutNeighbors<'_> {
                $crate::common::Neighbors::outgoing(self, node)
            }
        }
        impl<N, E> $graph<N, E> {
            pub(super) fn protocol_in_neighbors_in_neighbors_inner(
                &self,
                node: $node,
            ) -> <Self as graph_core::InNeighbors>::InNeighbors<'_> {
                $crate::common::Neighbors::incoming(self, node)
            }
        }
        impl<N, E> $graph<N, E> {
            pub(super) fn protocol_graph_version_version_inner(&self) -> u64 {
                self.version
            }
        }
        impl<N, E> $graph<N, E> {
            pub(super) fn protocol_graph_insert_insert_node_inner(
                &mut self,
                weight: N,
            ) -> Result<$node, <Self as graph_core::GraphInsert>::Error> {
                self.add_node(weight)
            }
        }
        impl<N, E> $graph<N, E> {
            pub(super) fn protocol_graph_insert_insert_edge_inner(
                &mut self,
                source: $node,
                target: $node,
                weight: E,
            ) -> Result<$edge, <Self as graph_core::GraphInsert>::Error> {
                self.add_edge(source, target, weight)
            }
        }
        impl<N, E> $graph<N, E> {
            pub(super) fn protocol_graph_remove_remove_node_inner(
                &mut self,
                id: $node,
            ) -> Result<bool, <Self as graph_core::GraphRemove>::Error> {
                self.delete_node(id)
            }
        }
        impl<N, E> $graph<N, E> {
            pub(super) fn protocol_graph_remove_remove_edge_inner(
                &mut self,
                id: $edge,
            ) -> Result<bool, <Self as graph_core::GraphRemove>::Error> {
                self.delete_edge(id)
            }
        }
        impl<N, E> $graph<N, E> {
            pub(super) fn protocol_visitable_visit_map_inner(
                &self,
            ) -> <Self as graph_core::Visitable>::Map {
                <$map>::new(graph_core::NodeIndexable::node_bound(self))
            }
        }
        impl<N, E> $graph<N, E> {
            pub(super) fn protocol_graph_snapshot_snapshot_inner(
                &self,
            ) -> Result<
                <Self as graph_core::GraphSnapshot>::View<'_>,
                <Self as graph_core::GraphSnapshot>::Error,
            > {
                Ok(self)
            }
        }
        impl<N, E> $graph<N, E> {
            pub(super) fn protocol_node_search_search_nodes_inner<
                'a,
                Q: Fn(&N) -> bool + ?Sized,
            >(
                &'a self,
                query: &'a Q,
            ) -> Result<
                <Self as graph_query::NodeSearch<Q>>::Iter<'a>,
                <Self as graph_query::NodeSearch<Q>>::Error,
            > {
                Ok($crate::common::NodeMatches {
                    graph: self,
                    query,
                    ids: self.node_keys(),
                })
            }
        }
        impl<N, E> $graph<N, E> {
            pub(super) fn protocol_edge_search_search_edges_inner<
                'a,
                Q: Fn(&E) -> bool + ?Sized,
            >(
                &'a self,
                query: &'a Q,
            ) -> Result<
                <Self as graph_query::EdgeSearch<Q>>::Iter<'a>,
                <Self as graph_query::EdgeSearch<Q>>::Error,
            > {
                Ok($crate::common::EdgeMatches {
                    graph: self,
                    query,
                    ids: self.edge_keys(),
                })
            }
        }
        impl<N, E> $graph<N, E> {
            pub(super) fn protocol_graph_batch_edit_edit_batch_inner(
                &mut self,
                edits: Vec<graph_core::BatchOperation<Self>>,
            ) -> graph_core::BatchOutcome<Self> {
                $crate::batch::edit_batch(self, edits)
            }
        }
        impl<N: Clone, E: Clone> $graph<N, E> {
            pub(super) fn protocol_atomic_graph_batch_edit_edit_batch_atomic_inner(
                &mut self,
                edits: Vec<graph_core::BatchOperation<Self>>,
            ) -> graph_core::AtomicBatchOutcome<Self> {
                $crate::batch::edit_batch_atomic(self, edits)
            }
        }
    };
}

impl<N: Copy + Eq + std::hash::Hash, E: Copy + Eq + std::hash::Hash> BatchIds<N, E> {
    pub(super) fn new_inner<G>(graph: &G, edits: &[BatchOperation<G>]) -> Self
    where
        G: GraphBatchEdit<NodeId = N, EdgeId = E> + NodeAccess + EdgeAccess,
    {
        // 仅保存本批引用的已有身份，准备成本与批次大小相关，不扫描整个图。
        let mut result = Self {
            nodes: Default::default(),
            edges: Default::default(),
            node_origins: Default::default(),
            edge_origins: Default::default(),
        };
        for edit in edits {
            match edit {
                TopologyEdit::InsertEdge { source, target, .. } => {
                    for id in [*source, *target] {
                        if graph.node(id).is_some() {
                            result.nodes.insert(id, id);
                            result.node_origins.insert(id, id);
                        }
                    }
                }
                TopologyEdit::RemoveNode { node } => {
                    if graph.node(*node).is_some() {
                        result.nodes.insert(*node, *node);
                        result.node_origins.insert(*node, *node);
                    }
                }
                TopologyEdit::RemoveEdge { edge } => {
                    if graph.edge(*edge).is_some() {
                        result.edges.insert(*edge, *edge);
                        result.edge_origins.insert(*edge, *edge);
                    }
                }
                TopologyEdit::InsertNode { .. } => {}
            }
        }
        result
    }
}
