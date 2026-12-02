use graph_core::{
    EdgeAccess, EdgeEndpoints, EdgeMut, EdgeRef, EdgeRefMut, GraphInsert, GraphRemove, NodeAccess,
    NodeMut, NodeRef, NodeRefMut,
};

use super::{
    PublicPortDirection, PublicPortId, SparseEdgeId, SparseGraph, SparseNodeId, TemplateDefinition,
    TemplateEdge, TemplateEditError, TemplateEndpoint, TemplateNode, TemplatePort, TemplateVersion,
};

// 稀疏图在权重析构前提交删除，因此解栈时仍可按存活元素修复顺序。
struct RepairOrder<'a, N, E, P>(&'a mut TemplateDefinition<N, E, P>);

impl<N, E, P> Drop for RepairOrder<'_, N, E, P> {
    fn drop(&mut self) {
        let draft = &mut *self.0;
        draft
            .node_order
            .retain(|&key| draft.graph.node(key).is_some());
        draft
            .edge_order
            .retain(|&key| draft.graph.endpoints(key).is_some());
    }
}

impl<N, E, P> TemplateDefinition<N, E, P> {
    pub(super) fn new_inner(name: String) -> Self {
        Self {
            name,
            graph: SparseGraph::new(),
            node_order: Vec::new(),
            edge_order: Vec::new(),
            public_inputs: Vec::new(),
            public_outputs: Vec::new(),
        }
    }

    pub(super) fn add_node_inner(
        &mut self,
        node: TemplateNode<N>,
    ) -> Result<SparseNodeId, TemplateEditError> {
        for &key in &self.node_order {
            let existing = self.graph.node(key).expect("节点顺序对应现存节点");
            match (&node, existing.weight()) {
                (TemplateNode::Node { id, .. }, TemplateNode::Node { id: other, .. })
                    if id == other =>
                {
                    return Err(TemplateEditError::DuplicateNode { id: *id });
                }
                (TemplateNode::Reference { id, .. }, TemplateNode::Reference { id: other, .. })
                    if id == other =>
                {
                    return Err(TemplateEditError::DuplicateReference { id: *id });
                }
                _ => {}
            }
        }
        self.node_order.reserve(1);
        let key = self
            .graph
            .insert_node(node)
            .map_err(|cause| TemplateEditError::Storage { cause })?;
        self.node_order.push(key);
        Ok(key)
    }

    pub(super) fn remove_node_inner(
        &mut self,
        node: SparseNodeId,
    ) -> Result<bool, TemplateEditError> {
        if self.graph.node(node).is_none() {
            return Ok(false);
        }
        for direction in [PublicPortDirection::Input, PublicPortDirection::Output] {
            if let Some((port, _)) = self
                .public_ports(direction)
                .iter()
                .find(|(_, endpoint)| endpoint.node == node)
            {
                return Err(TemplateEditError::NodeExposed {
                    direction,
                    port: *port,
                });
            }
        }
        let repair = RepairOrder(self);
        repair
            .0
            .graph
            .remove_node(node)
            .map_err(|cause| TemplateEditError::Storage { cause })
    }

    pub(super) fn add_edge_inner(
        &mut self,
        source: SparseNodeId,
        target: SparseNodeId,
        edge: TemplateEdge<E, P>,
    ) -> Result<SparseEdgeId, TemplateEditError> {
        for &key in &self.edge_order {
            if self.graph.edge(key).expect("边顺序对应现存边").weight().id == edge.id {
                return Err(TemplateEditError::DuplicateEdge { id: edge.id });
            }
        }
        self.check_port(source, &edge.source_port)?;
        self.check_port(target, &edge.target_port)?;
        self.edge_order.reserve(1);
        let key = self
            .graph
            .insert_edge(source, target, edge)
            .map_err(|cause| TemplateEditError::Storage { cause })?;
        self.edge_order.push(key);
        Ok(key)
    }

    fn check_port(
        &self,
        node: SparseNodeId,
        port: &TemplatePort<P>,
    ) -> Result<(), TemplateEditError> {
        let entry = self
            .graph
            .node(node)
            .ok_or(TemplateEditError::MissingNode { node })?;
        match (entry.weight(), port) {
            (TemplateNode::Node { .. }, TemplatePort::Node { .. })
            | (TemplateNode::Reference { .. }, TemplatePort::Reference { .. }) => Ok(()),
            _ => Err(TemplateEditError::PortKindMismatch { node }),
        }
    }

    pub(super) fn remove_edge_inner(
        &mut self,
        edge: SparseEdgeId,
    ) -> Result<bool, TemplateEditError> {
        if self.graph.endpoints(edge).is_none() {
            return Ok(false);
        }
        let repair = RepairOrder(self);
        repair
            .0
            .graph
            .remove_edge(edge)
            .map_err(|cause| TemplateEditError::Storage { cause })
    }

    pub(super) fn set_reference_version_inner(
        &mut self,
        node: SparseNodeId,
        target_version: TemplateVersion,
    ) -> Result<(), TemplateEditError> {
        let mut entry = self
            .graph
            .node_mut(node)
            .ok_or(TemplateEditError::MissingNode { node })?;
        let TemplateNode::Reference {
            target_version: current,
            ..
        } = entry.weight_mut()
        else {
            return Err(TemplateEditError::NotReference { node });
        };
        *current = target_version;
        Ok(())
    }

    pub(super) fn set_edge_ports_inner(
        &mut self,
        edge: SparseEdgeId,
        source_port: TemplatePort<P>,
        target_port: TemplatePort<P>,
    ) -> Result<(), TemplateEditError> {
        let (source, target) = self
            .graph
            .endpoints(edge)
            .ok_or(TemplateEditError::MissingEdge { edge })?;
        self.check_port(source, &source_port)?;
        self.check_port(target, &target_port)?;
        let mut entry = self.graph.edge_mut(edge).expect("已检查边且未改变拓扑");
        let data = entry.weight_mut();
        let previous_source = std::mem::replace(&mut data.source_port, source_port);
        let previous_target = std::mem::replace(&mut data.target_port, target_port);
        drop((previous_source, previous_target));
        Ok(())
    }

    pub(super) fn set_public_port_inner(
        &mut self,
        direction: PublicPortDirection,
        port: PublicPortId,
        endpoint: TemplateEndpoint<P>,
    ) -> Result<(), TemplateEditError> {
        self.check_port(endpoint.node, &endpoint.port)?;
        let ports = self.public_ports_mut(direction);
        if let Some((_, existing)) = ports.iter_mut().find(|(key, _)| *key == port) {
            drop(std::mem::replace(existing, endpoint));
        } else {
            ports.push((port, endpoint));
        }
        Ok(())
    }

    fn public_ports_mut(
        &mut self,
        direction: PublicPortDirection,
    ) -> &mut Vec<(PublicPortId, TemplateEndpoint<P>)> {
        match direction {
            PublicPortDirection::Input => &mut self.public_inputs,
            PublicPortDirection::Output => &mut self.public_outputs,
        }
    }

    pub(super) fn remove_public_port_inner(
        &mut self,
        direction: PublicPortDirection,
        port: PublicPortId,
    ) -> bool {
        let ports = self.public_ports_mut(direction);
        let Some(index) = ports.iter().position(|(key, _)| *key == port) else {
            return false;
        };
        ports.remove(index);
        true
    }
}
