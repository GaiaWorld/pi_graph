//! 端口图构造、读取与受控编辑实现。

use super::{NodePortsView, PortEdge, PortEdgeView, PortGraph, PortGraphError};
use graph_core::{
    EdgeAccess, EdgeIds, GraphInsert, GraphRemove, InEdges, NodeAccess, NodeIds, NodeMut,
    NodePorts, OutEdges,
};

/// 枚举当前声明并验证每个方向内的唯一性与查询一致性。
fn schema_history<N: NodePorts>(
    node: &N,
) -> pi_result::TypedResult<super::PortHistory<N::PortId>, PortGraphError> {
    let mut inputs = std::collections::HashSet::new();
    let mut outputs = std::collections::HashSet::new();
    for port in node.input_ports() {
        if !inputs.insert(port) || node.input_port(port).is_none() {
            return Err(PortGraphError::InvalidSchema.into());
        }
    }
    for port in node.output_ports() {
        if !outputs.insert(port) || node.output_port(port).is_none() {
            return Err(PortGraphError::InvalidSchema.into());
        }
    }
    Ok(super::PortHistory { inputs, outputs })
}

/// 当前、新候选及历史集合的差集；仅新增编号需要检查已删除历史。
fn reused_port<P: Copy + Eq + std::hash::Hash>(
    current: &std::collections::HashSet<P>,
    candidate: &std::collections::HashSet<P>,
    history: &std::collections::HashSet<P>,
) -> bool {
    candidate
        .difference(current)
        .any(|port| history.contains(port))
}

/// 单个目标输入的纯连接约束；重复完整端点优先于单值容量。
fn validate_incoming<N: Copy + Eq, P: Copy + Eq>(
    source: graph_core::PortEndpoint<N, P>,
    target: graph_core::PortEndpoint<N, P>,
    mode: graph_core::InputMode,
    incoming: impl Iterator<
        Item = (
            graph_core::PortEndpoint<N, P>,
            graph_core::PortEndpoint<N, P>,
        ),
    >,
) -> Result<(), graph_core::PortConnectError> {
    let mut occupied = false;
    for (existing, destination) in incoming {
        if destination != target {
            continue;
        }
        if existing == source {
            return Err(graph_core::PortConnectError::DuplicateConnection);
        }
        occupied = true;
    }
    if occupied && mode == graph_core::InputMode::Single {
        return Err(graph_core::PortConnectError::InputOccupied);
    }
    Ok(())
}

impl<E, P> PortEdge<E, P> {
    pub(super) fn new_inner(source_port: P, target_port: P, data: E) -> Self {
        Self {
            source_port,
            target_port,
            data,
        }
    }
}

impl<G> PortGraph<G>
where
    G: NodeAccess,
    G::Node: NodePorts + Sized,
{
    pub(super) fn node_ports_inner(&self, id: G::NodeId) -> Option<NodePortsView<G::NodeRef<'_>>> {
        self.storage.node(id).map(|node| NodePortsView { node })
    }

    pub(super) fn input_ports_inner(
        &self,
        id: G::NodeId,
    ) -> std::vec::IntoIter<<G::Node as NodePorts>::PortId> {
        self.node_ports_inner(id)
            .map(|view| view.input_ports().collect::<Vec<_>>())
            .unwrap_or_default()
            .into_iter()
    }
    pub(super) fn output_ports_inner(
        &self,
        id: G::NodeId,
    ) -> std::vec::IntoIter<<G::Node as NodePorts>::PortId> {
        self.node_ports_inner(id)
            .map(|view| view.output_ports().collect::<Vec<_>>())
            .unwrap_or_default()
            .into_iter()
    }

    pub(super) fn edge_view_inner<E>(
        &self,
        id: G::EdgeId,
    ) -> Option<PortEdgeView<G::EdgeRef<'_>, E, <G::Node as NodePorts>::PortId>>
    where
        G: EdgeAccess<Edge = PortEdge<E, <G::Node as NodePorts>::PortId>>,
    {
        self.storage.edge(id).map(|edge| PortEdgeView {
            edge,
            marker: std::marker::PhantomData,
        })
    }

    pub(super) fn endpoints_inner<E>(&self, id: G::EdgeId) -> Option<(G::NodeId, G::NodeId)>
    where
        G: EdgeAccess<Edge = PortEdge<E, <G::Node as NodePorts>::PortId>>,
    {
        use graph_core::EdgeRef;
        self.storage
            .edge(id)
            .map(|edge| (edge.source(), edge.target()))
    }

    pub(super) fn port_endpoints_inner<E>(
        &self,
        id: G::EdgeId,
    ) -> Option<(
        graph_core::PortEndpoint<G::NodeId, <G::Node as NodePorts>::PortId>,
        graph_core::PortEndpoint<G::NodeId, <G::Node as NodePorts>::PortId>,
    )>
    where
        G: EdgeAccess<Edge = PortEdge<E, <G::Node as NodePorts>::PortId>>,
    {
        use graph_core::{EdgeRef, PortEndpoint};
        let edge = self.storage.edge(id)?;
        Some((
            PortEndpoint {
                node: edge.source(),
                port: *edge.weight().source_port(),
            },
            PortEndpoint {
                node: edge.target(),
                port: *edge.weight().target_port(),
            },
        ))
    }

    pub(super) fn in_port_edges_inner<E>(
        &self,
        node: G::NodeId,
        port: <G::Node as NodePorts>::PortId,
    ) -> std::vec::IntoIter<G::EdgeId>
    where
        G: graph_core::CoexistingGraphRead
            + EdgeAccess<Edge = PortEdge<E, <G::Node as NodePorts>::PortId>>,
    {
        if self
            .node_ports_inner(node)
            .and_then(|view| view.input_port(port).map(|_| ()))
            .is_none()
        {
            return Vec::new().into_iter();
        }
        self.storage
            .in_edges(node)
            .filter(|id| {
                self.port_endpoints_inner(*id)
                    .is_some_and(|(_, target)| target.port == port)
            })
            .collect::<Vec<_>>()
            .into_iter()
    }

    pub(super) fn connect_inner<E>(
        &mut self,
        source: graph_core::PortEndpoint<G::NodeId, <<G as NodeAccess>::Node as NodePorts>::PortId>,
        target: graph_core::PortEndpoint<G::NodeId, <<G as NodeAccess>::Node as NodePorts>::PortId>,
        data: E,
    ) -> pi_result::TypedResult<G::EdgeId, graph_core::PortConnectError>
    where
        G: graph_core::CoexistingGraphRead
            + EdgeAccess<Edge = PortEdge<E, <<G as NodeAccess>::Node as NodePorts>::PortId>>
            + graph_core::AtomicGraphInsert
            + GraphInsert<
                Node = <G as NodeAccess>::Node,
                Edge = PortEdge<E, <<G as NodeAccess>::Node as NodePorts>::PortId>,
            >,
        <G as GraphInsert>::Error: std::error::Error + Send + Sync + 'static,
    {
        use graph_core::PortConnectError as Error;
        use pi_result::error_stack::Report;
        // 校验节点和端口；自环复用源节点视图，再扫描入边；释放读取后原子插边。
        {
            let source_view = self
                .node_ports_inner(source.node)
                .ok_or(Error::InvalidOutputEndpoint)?;
            let target_view;
            let input_view = if source.node == target.node {
                &source_view
            } else {
                target_view = self
                    .node_ports_inner(target.node)
                    .ok_or(Error::InvalidInputEndpoint)?;
                &target_view
            };
            let output = source_view
                .output_port(source.port)
                .ok_or(Error::InvalidOutputEndpoint)?;
            let input = input_view
                .input_port(target.port)
                .ok_or(Error::InvalidInputEndpoint)?;
            use graph_core::{InputPortRef, PortRef};
            if output.value_type() != input.value_type() {
                return Err(Error::TypeMismatch.into());
            }
            validate_incoming(
                source,
                target,
                input.mode(),
                self.storage
                    .in_edges(target.node)
                    .filter_map(|edge| self.port_endpoints_inner::<E>(edge)),
            )?;
        }
        let revision = self
            .revision
            .checked_add(1)
            .ok_or(Error::RevisionExhausted)?;
        let edge = self
            .storage
            .insert_edge(
                source.node,
                target.node,
                PortEdge::new(source.port, target.port, data),
            )
            .map_err(|error| Report::new(error).change_context(Error::StorageFailure))?;
        self.revision = revision;
        Ok(edge)
    }

    pub(super) fn try_from_graph_inner<E>(
        storage: G,
    ) -> pi_result::TypedResult<Self, PortGraphError>
    where
        G: graph_core::CoexistingGraphRead
            + NodeIds
            + EdgeIds
            + EdgeAccess<Edge = PortEdge<E, <G::Node as NodePorts>::PortId>>,
    {
        use graph_core::{InputPortRef, PortConnectError as Error, PortRef};
        use pi_result::error_stack::Report;
        // 先枚举声明准备历史，再只读检查全部边；成功才交付包装对象。
        let mut history = std::collections::HashMap::new();
        for id in storage.node_ids() {
            let node = storage.node(id).ok_or(PortGraphError::InvalidSchema)?;
            use graph_core::NodeRef;
            history.insert(id, schema_history(node.weight())?);
        }
        let graph = Self {
            storage,
            history,
            revision: 0,
        };
        let mut connections = std::collections::HashSet::new();
        let mut occupied = std::collections::HashSet::new();
        for edge in graph.storage.edge_ids() {
            let validation = (|| -> Result<(), Error> {
                let (source, target) = graph
                    .port_endpoints_inner::<E>(edge)
                    .ok_or(Error::InvalidOutputEndpoint)?;
                let source_view = graph
                    .node_ports_inner(source.node)
                    .ok_or(Error::InvalidOutputEndpoint)?;
                let target_view;
                let input_view = if source.node == target.node {
                    &source_view
                } else {
                    target_view = graph
                        .node_ports_inner(target.node)
                        .ok_or(Error::InvalidInputEndpoint)?;
                    &target_view
                };
                let output = source_view
                    .output_port(source.port)
                    .ok_or(Error::InvalidOutputEndpoint)?;
                let input = input_view
                    .input_port(target.port)
                    .ok_or(Error::InvalidInputEndpoint)?;
                if output.value_type() != input.value_type() {
                    return Err(Error::TypeMismatch);
                }
                if !connections.insert((source, target)) {
                    return Err(Error::DuplicateConnection);
                }
                if !occupied.insert(target) && input.mode() == graph_core::InputMode::Single {
                    return Err(Error::InputOccupied);
                }
                Ok(())
            })();
            validation.map_err(|error| {
                Report::new(error).change_context(PortGraphError::InvalidConnection)
            })?;
        }
        Ok(graph)
    }

    pub(super) fn replace_node_inner<E>(
        &mut self,
        id: G::NodeId,
        candidate: <G as NodeAccess>::Node,
    ) -> pi_result::TypedResult<(), PortGraphError>
    where
        G: graph_core::CoexistingGraphRead
            + NodeMut
            + InEdges
            + OutEdges
            + EdgeAccess<Edge = PortEdge<E, <G::Node as NodePorts>::PortId>>,
    {
        use graph_core::{InputPortRef, NodeRef, NodeRefMut, PortRef};
        // 校验新旧声明与历史；收集出边后释放迭代器；全部校验完成才整体提交。
        let current = self.storage.node(id).ok_or(PortGraphError::MissingNode)?;
        let old_schema = schema_history(current.weight())?;
        let candidate_schema = schema_history(&candidate)?;
        let history = self.history.get(&id).ok_or(PortGraphError::InvalidSchema)?;
        if reused_port(
            &old_schema.inputs,
            &candidate_schema.inputs,
            &history.inputs,
        ) || reused_port(
            &old_schema.outputs,
            &candidate_schema.outputs,
            &history.outputs,
        ) {
            return Err(PortGraphError::PortIdReused.into());
        }
        for edge in self.storage.in_edges(id) {
            if let Some((_, target)) = self.port_endpoints_inner::<E>(edge) {
                let old = current
                    .weight()
                    .input_port(target.port)
                    .ok_or(PortGraphError::InvalidSchema)?;
                let new = candidate
                    .input_port(target.port)
                    .ok_or(PortGraphError::PortInUse)?;
                if old.value_type() != new.value_type() || old.mode() != new.mode() {
                    return Err(PortGraphError::PortInUse.into());
                }
            }
        }
        let outgoing = self.storage.out_edges(id).collect::<Vec<_>>();
        for edge in outgoing {
            if let Some((source, _)) = self.port_endpoints_inner::<E>(edge) {
                let old = current
                    .weight()
                    .output_port(source.port)
                    .ok_or(PortGraphError::InvalidSchema)?;
                let new = candidate
                    .output_port(source.port)
                    .ok_or(PortGraphError::PortInUse)?;
                if old.value_type() != new.value_type() {
                    return Err(PortGraphError::PortInUse.into());
                }
            }
        }
        let mut prepared = super::PortHistory {
            inputs: history.inputs.clone(),
            outputs: history.outputs.clone(),
        };
        prepared.inputs.extend(candidate_schema.inputs);
        prepared.outputs.extend(candidate_schema.outputs);
        let revision = self
            .revision
            .checked_add(1)
            .ok_or(PortGraphError::RevisionExhausted)?;
        drop(current);
        let old = {
            let mut node = self
                .storage
                .node_mut(id)
                .ok_or(PortGraphError::MissingNode)?;
            std::mem::replace(node.weight_mut(), candidate)
        };
        self.history.insert(id, prepared);
        self.revision = revision;
        drop(old);
        Ok(())
    }

    pub(super) fn insert_node_inner(
        &mut self,
        node: <G as NodeAccess>::Node,
    ) -> pi_result::TypedResult<G::NodeId, PortGraphError>
    where
        G: graph_core::AtomicGraphInsert + GraphInsert<Node = <G as NodeAccess>::Node>,
        <G as GraphInsert>::Error: std::error::Error + Send + Sync + 'static,
    {
        use pi_result::error_stack::Report;
        let history = schema_history(&node)?;
        let revision = self
            .revision
            .checked_add(1)
            .ok_or(PortGraphError::RevisionExhausted)?;
        self.history
            .try_reserve(1)
            .map_err(|error| Report::new(error).change_context(PortGraphError::StorageFailure))?;
        let id = self
            .storage
            .insert_node(node)
            .map_err(|error| Report::new(error).change_context(PortGraphError::StorageFailure))?;
        self.history.insert(id, history);
        self.revision = revision;
        Ok(id)
    }

    pub(super) fn disconnect_inner(
        &mut self,
        edge: G::EdgeId,
    ) -> pi_result::TypedResult<bool, PortGraphError>
    where
        G: graph_core::AtomicGraphRemove + EdgeAccess,
        <G as GraphRemove>::Error: std::error::Error + Send + Sync + 'static,
    {
        use pi_result::error_stack::Report;
        if self.storage.edge(edge).is_none() {
            return Ok(false);
        }
        let revision = self
            .revision
            .checked_add(1)
            .ok_or(PortGraphError::RevisionExhausted)?;
        let removed = self
            .storage
            .remove_edge(edge)
            .map_err(|error| Report::new(error).change_context(PortGraphError::StorageFailure))?;
        if removed {
            self.revision = revision;
        }
        Ok(removed)
    }

    pub(super) fn remove_node_inner(
        &mut self,
        node: G::NodeId,
    ) -> pi_result::TypedResult<bool, PortGraphError>
    where
        G: graph_core::AtomicGraphRemove,
        <G as GraphRemove>::Error: std::error::Error + Send + Sync + 'static,
    {
        use pi_result::error_stack::Report;
        if self.storage.node(node).is_none() {
            return Ok(false);
        }
        let revision = self
            .revision
            .checked_add(1)
            .ok_or(PortGraphError::RevisionExhausted)?;
        let removed = self
            .storage
            .remove_node(node)
            .map_err(|error| Report::new(error).change_context(PortGraphError::StorageFailure))?;
        if removed {
            self.history.remove(&node);
            self.revision = revision;
        }
        Ok(removed)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use graph_core::{InputMode, InputPortRef, PortAccess, PortRef};
    use std::collections::HashMap;

    #[test]
    fn history_difference_classifies_retained_deleted_new_and_reused_ids() {
        use std::collections::HashSet;
        let current = HashSet::from([3, 8]);
        let history = HashSet::from([1, 3, 8]);
        assert!(!reused_port(&current, &HashSet::from([8, 3]), &history));
        assert!(!reused_port(&current, &HashSet::from([8]), &history));
        assert!(!reused_port(&current, &HashSet::from([3, 13]), &history));
        assert!(reused_port(&current, &HashSet::from([1, 3]), &history));
        assert!(!reused_port(&current, &HashSet::new(), &history));
        assert_eq!(history, HashSet::from([1, 3, 8]));
    }

    #[test]
    fn incoming_constraint_boundaries_distinguish_full_pairs_and_input_capacity() {
        use graph_core::{PortConnectError as Error, PortEndpoint as End};
        let source = End { node: 1, port: 7 };
        let target = End { node: 2, port: 9 };
        let another_source = End { node: 1, port: 8 };
        let another_target = End { node: 2, port: 10 };
        assert_eq!(
            validate_incoming(source, target, InputMode::Single, [].into_iter()),
            Ok(())
        );
        assert_eq!(
            validate_incoming(
                source,
                target,
                InputMode::Single,
                [(source, another_target)].into_iter()
            ),
            Ok(())
        );
        assert_eq!(
            validate_incoming(
                source,
                target,
                InputMode::Single,
                [(another_source, target)].into_iter()
            ),
            Err(Error::InputOccupied)
        );
        assert_eq!(
            validate_incoming(
                source,
                target,
                InputMode::Array,
                [(another_source, target)].into_iter()
            ),
            Ok(())
        );
        assert_eq!(
            validate_incoming(
                source,
                target,
                InputMode::Array,
                [(source, target)].into_iter()
            ),
            Err(Error::DuplicateConnection)
        );
        assert_eq!(
            validate_incoming(
                source,
                target,
                InputMode::Single,
                [(another_source, target), (source, target)].into_iter()
            ),
            Err(Error::DuplicateConnection)
        );
    }

    struct InconsistentSchema {
        inputs: Vec<u32>,
        outputs: Vec<u32>,
    }
    impl NodePorts for InconsistentSchema {
        type PortId = u32;
        type ValueType = u8;
        type InputRef<'a> = Metadata;
        type OutputRef<'a> = Metadata;
        type InputPorts<'a> = std::vec::IntoIter<u32>;
        type OutputPorts<'a> = std::vec::IntoIter<u32>;
        fn input_port(&self, id: u32) -> Option<Metadata> {
            (id == 1).then_some(Metadata)
        }
        fn output_port(&self, id: u32) -> Option<Metadata> {
            (id == 1).then_some(Metadata)
        }
        fn input_ports(&self) -> Self::InputPorts<'_> {
            self.inputs.clone().into_iter()
        }
        fn output_ports(&self) -> Self::OutputPorts<'_> {
            self.outputs.clone().into_iter()
        }
    }

    #[test]
    fn declaration_boundaries_validate_each_direction_without_cross_direction_conflicts() {
        let valid = InconsistentSchema {
            inputs: vec![1],
            outputs: vec![1],
        };
        let history = schema_history(&valid).unwrap();
        assert_eq!(history.inputs, std::collections::HashSet::from([1]));
        assert_eq!(history.outputs, std::collections::HashSet::from([1]));
        for (inputs, outputs) in [
            (vec![1, 1], vec![]),
            (vec![], vec![1, 1]),
            (vec![99], vec![]),
            (vec![], vec![99]),
        ] {
            let error = schema_history(&InconsistentSchema { inputs, outputs })
                .err()
                .unwrap();
            assert_eq!(error.current_context(), &PortGraphError::InvalidSchema);
        }
        let empty = schema_history(&InconsistentSchema {
            inputs: vec![],
            outputs: vec![],
        })
        .unwrap();
        assert!(empty.inputs.is_empty() && empty.outputs.is_empty());
    }

    struct Schema;
    struct Metadata;
    impl PortRef for Metadata {
        type ValueType = u8;
        fn value_type(&self) -> &u8 {
            &7
        }
        fn name(&self) -> Option<&str> {
            Some("port")
        }
    }
    impl InputPortRef for Metadata {
        fn mode(&self) -> InputMode {
            InputMode::Array
        }
    }
    impl NodePorts for Schema {
        type PortId = u32;
        type ValueType = u8;
        type InputRef<'a> = Metadata;
        type OutputRef<'a> = Metadata;
        type InputPorts<'a> = std::array::IntoIter<u32, 1>;
        type OutputPorts<'a> = std::array::IntoIter<u32, 1>;
        fn input_port(&self, port: u32) -> Option<Metadata> {
            (port == 42).then_some(Metadata)
        }
        fn output_port(&self, port: u32) -> Option<Metadata> {
            (port == 17).then_some(Metadata)
        }
        fn input_ports(&self) -> Self::InputPorts<'_> {
            [42].into_iter()
        }
        fn output_ports(&self) -> Self::OutputPorts<'_> {
            [17].into_iter()
        }
    }

    #[test]
    fn edge_view_exposes_business_weight_and_identity() {
        use graph_core::EdgeRef;
        let mut storage = crate::SparseGraph::<Schema, PortEdge<String, u32>>::new();
        let node = storage.insert_node(Schema).unwrap();
        let edge = storage
            .insert_edge(node, node, PortEdge::new(17, 42, String::from("payload")))
            .unwrap();
        let graph = PortGraph {
            storage,
            history: HashMap::new(),
            revision: 0,
        };
        let view = graph.edge(edge).unwrap();
        assert_eq!(view.id(), edge);
        assert_eq!(view.source(), node);
        assert_eq!(view.target(), node);
        assert_eq!(view.weight(), "payload");
        assert_eq!(
            graph_core::EdgeEndpoints::endpoints(&graph, edge),
            Some((node, node))
        );
        let (source, target) = graph_core::EdgePortEndpoints::port_endpoints(&graph, edge).unwrap();
        assert_eq!((source.node, source.port), (node, 17));
        assert_eq!((target.node, target.port), (node, 42));
        assert_eq!(
            graph_core::InPortEdges::in_port_edges(&graph, node, 42).collect::<Vec<_>>(),
            vec![edge]
        );
        assert_eq!(
            graph_core::InPortEdges::in_port_edges(&graph, node, 17).count(),
            0
        );
    }

    #[test]
    fn validated_connect_rejects_duplicate_without_revision_change() {
        use graph_core::{PortConnect, PortConnectError, PortEndpoint};
        let mut storage = crate::SparseGraph::<Schema, PortEdge<(), u32>>::new();
        let node = storage.insert_node(Schema).unwrap();
        let mut graph = PortGraph {
            storage,
            history: HashMap::new(),
            revision: 0,
        };
        let source = PortEndpoint { node, port: 17 };
        let target = PortEndpoint { node, port: 42 };
        let edge = graph.connect(source, target, ()).unwrap();
        assert_eq!(graph.revision(), 1);
        assert!(graph.edge(edge).is_some());
        let error = graph.connect(source, target, ()).unwrap_err();
        assert_eq!(
            error.current_context(),
            &PortConnectError::DuplicateConnection
        );
        assert_eq!(graph.revision(), 1);
        let error = graph
            .connect(PortEndpoint { node, port: 99 }, target, ())
            .unwrap_err();
        assert_eq!(
            error.current_context(),
            &PortConnectError::InvalidOutputEndpoint
        );
    }

    #[test]
    fn import_preserves_nonempty_graph_and_rejects_invalid_connections() {
        use graph_core::EdgeRef;
        let mut storage = crate::SparseGraph::<Schema, PortEdge<String, u32>>::new();
        let node = storage.insert_node(Schema).unwrap();
        let edge = storage
            .insert_edge(node, node, PortEdge::new(17, 42, String::from("kept")))
            .unwrap();
        let graph = PortGraph::try_from_graph(storage).unwrap();
        assert_eq!(graph.revision(), 0);
        assert_eq!(graph.edge(edge).unwrap().weight(), "kept");
        let mut invalid = graph.into_inner();
        invalid
            .insert_edge(node, node, PortEdge::new(99, 42, String::new()))
            .unwrap();
        let error = PortGraph::try_from_graph(invalid).err().unwrap();
        assert_eq!(error.current_context(), &PortGraphError::InvalidConnection);
    }

    #[test]
    fn replacement_preserves_connections_and_advances_revision() {
        use graph_core::{PortConnect, PortEndpoint};
        let mut storage = crate::SparseGraph::<Schema, PortEdge<(), u32>>::new();
        let node = storage.insert_node(Schema).unwrap();
        let mut graph = PortGraph::try_from_graph(storage).unwrap();
        let edge = graph
            .connect(
                PortEndpoint { node, port: 17 },
                PortEndpoint { node, port: 42 },
                (),
            )
            .unwrap();
        graph.replace_node(node, Schema).unwrap();
        assert_eq!(graph.revision(), 2);
        assert!(graph.edge(edge).is_some());
    }

    #[test]
    fn inserted_node_is_visible_and_revision_advances() {
        let storage = crate::SparseGraph::<Schema, PortEdge<(), u32>>::new();
        let mut graph = PortGraph::try_from_graph(storage).unwrap();
        let node = graph.insert_node(Schema).unwrap();
        assert_eq!(graph.revision(), 1);
        assert!(graph.node_ports(node).unwrap().input_port(42).is_some());
    }

    #[test]
    fn disconnect_is_idempotent_and_missing_delete_ignores_exhaustion() {
        use graph_core::{PortConnect, PortEndpoint};
        let storage = crate::SparseGraph::<Schema, PortEdge<(), u32>>::new();
        let mut graph = PortGraph::try_from_graph(storage).unwrap();
        let node = graph.insert_node(Schema).unwrap();
        let edge = graph
            .connect(
                PortEndpoint { node, port: 17 },
                PortEndpoint { node, port: 42 },
                (),
            )
            .unwrap();
        assert!(graph.disconnect(edge).unwrap());
        assert_eq!(graph.revision(), 3);
        graph.revision = u64::MAX;
        assert!(!graph.disconnect(edge).unwrap());
        assert_eq!(graph.revision(), u64::MAX);
    }

    #[test]
    fn removing_node_cascades_once_and_missing_remove_ignores_exhaustion() {
        use graph_core::{PortConnect, PortEndpoint};
        let storage = crate::SparseGraph::<Schema, PortEdge<(), u32>>::new();
        let mut graph = PortGraph::try_from_graph(storage).unwrap();
        let node = graph.insert_node(Schema).unwrap();
        let edge = graph
            .connect(
                PortEndpoint { node, port: 17 },
                PortEndpoint { node, port: 42 },
                (),
            )
            .unwrap();
        assert!(graph.remove_node(node).unwrap());
        assert_eq!(graph.revision(), 3);
        assert!(graph.edge(edge).is_none());
        graph.revision = u64::MAX;
        assert!(!graph.remove_node(node).unwrap());
    }

    #[test]
    fn exhausted_revision_rejects_every_actual_edit() {
        use graph_core::{PortConnect, PortConnectError, PortEndpoint};
        let storage = crate::SparseGraph::<Schema, PortEdge<(), u32>>::new();
        let mut graph = PortGraph::try_from_graph(storage).unwrap();
        let node = graph.insert_node(Schema).unwrap();
        let edge = graph
            .connect(
                PortEndpoint { node, port: 17 },
                PortEndpoint { node, port: 42 },
                (),
            )
            .unwrap();
        graph.revision = u64::MAX;
        assert_eq!(
            graph.insert_node(Schema).unwrap_err().current_context(),
            &PortGraphError::RevisionExhausted
        );
        assert_eq!(
            graph
                .replace_node(node, Schema)
                .unwrap_err()
                .current_context(),
            &PortGraphError::RevisionExhausted
        );
        assert_eq!(
            graph.disconnect(edge).unwrap_err().current_context(),
            &PortGraphError::RevisionExhausted
        );
        assert_eq!(
            graph.remove_node(node).unwrap_err().current_context(),
            &PortGraphError::RevisionExhausted
        );
        // 清空已有边后单独验证连接的耗尽分支；只在测试夹具中准备边界状态。
        graph.storage.remove_edge(edge).unwrap();
        assert_eq!(
            graph
                .connect(
                    PortEndpoint { node, port: 17 },
                    PortEndpoint { node, port: 42 },
                    ()
                )
                .unwrap_err()
                .current_context(),
            &PortConnectError::RevisionExhausted
        );
        assert_eq!(graph.revision(), u64::MAX);
    }

    #[test]
    fn node_view_preserves_schema_and_missing_nodes() {
        let mut storage = crate::SparseGraph::<Schema, PortEdge<(), u32>>::new();
        let node = storage.insert_node(Schema).unwrap();
        let missing = storage.insert_node(Schema).unwrap();
        storage.remove_node(missing).unwrap();
        let graph = PortGraph {
            storage,
            history: HashMap::new(),
            revision: 0,
        };
        let view = graph.node_ports(node).unwrap();
        assert_eq!(view.input_port(42).unwrap().name(), Some("port"));
        assert_eq!(*view.output_port(17).unwrap().value_type(), 7);
        assert!(view.input_port(17).is_none());
        assert!(graph.node_ports(missing).is_none());
        assert_eq!(
            graph_core::PortIds::input_ports(&graph, node).collect::<Vec<_>>(),
            vec![42]
        );
        assert_eq!(graph_core::PortIds::input_ports(&graph, missing).count(), 0);
        assert_eq!(
            graph_core::PortIds::output_ports(&graph, node).collect::<Vec<_>>(),
            vec![17]
        );
        assert_eq!(
            graph_core::PortIds::output_ports(&graph, missing).count(),
            0
        );
    }
}
