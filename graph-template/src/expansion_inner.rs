use std::collections::{HashMap, HashSet};

use graph_core::{EdgeAccess, EdgeRef, GraphInsert, NodeAccess, NodeRef};
use graph_storage::{SparseEdgeId, SparseGraph, SparseNodeId};

use super::{
    EndpointDeclaration, GraphInstance, PublicPortId, ReferenceId, TemplateCatalog, TemplateError,
    TemplateErrorKind, TemplateLocation, TemplateVersion,
};
use crate::{
    InstanceEdge, NodeOrigin, PublicPortDirection, TemplateDefinition, TemplateNode, TemplatePort,
};

type ResolvedPorts<'a, P> = HashMap<PublicPortId, ResolvedPort<'a, P>>;

// 按子图在前的顺序编号；同一个版本的两次引用有独立编号。
#[derive(Clone, Copy)]
struct NodeAddress {
    layer: usize,
    node: SparseNodeId,
}

struct ResolvedPort<'a, P> {
    node: NodeAddress,
    // 本层业务端口仍从原始声明读取；跨层端口借用最终公开端口声明的编号。
    forwarded: Option<&'a P>,
}

struct ResolvedEdge<'a, P> {
    id: SparseEdgeId,
    source: ResolvedPort<'a, P>,
    target: ResolvedPort<'a, P>,
}

struct Layer<'a, N, E, P> {
    version: &'a TemplateVersion,
    path: Vec<ReferenceId>,
    definition: &'a TemplateDefinition<N, E, P>,
    inputs: ResolvedPorts<'a, P>,
    outputs: ResolvedPorts<'a, P>,
    edges: Vec<ResolvedEdge<'a, P>>,
}

struct PendingLayer<'a, N, E, P> {
    version: &'a TemplateVersion,
    definition: &'a TemplateDefinition<N, E, P>,
    next_node: usize,
    // 从直接父层进入的图内节点。
    parent_node: Option<SparseNodeId>,
    children: HashMap<SparseNodeId, usize>,
}

fn at(version: &TemplateVersion, path: &[ReferenceId], kind: TemplateErrorKind) -> TemplateError {
    TemplateError {
        location: TemplateLocation {
            version: version.clone(),
            reference_path: path.to_vec(),
        },
        kind,
    }
}

impl<'a, N, E, P> PendingLayer<'a, N, E, P> {
    fn open(
        catalog: &'a TemplateCatalog<N, E, P>,
        version: &TemplateVersion,
        path: &[ReferenceId],
        parent_node: Option<SparseNodeId>,
    ) -> Result<Self, TemplateError> {
        let (version, definition) = catalog
            .get_key_value(version)
            .ok_or_else(|| at(version, path, TemplateErrorKind::MissingVersion))?;
        Ok(Self {
            version,
            definition,
            next_node: 0,
            parent_node,
            children: HashMap::new(),
        })
    }

    fn next_reference(&mut self) -> Option<(SparseNodeId, ReferenceId, TemplateVersion)> {
        while let Some(&node) = self.definition.node_order().get(self.next_node) {
            self.next_node += 1;
            let entry = self
                .definition
                .graph()
                .node(node)
                .expect("节点顺序对应现存节点");
            if let TemplateNode::Reference {
                id, target_version, ..
            } = entry.weight()
            {
                return Some((node, *id, target_version.clone()));
            }
        }
        None
    }
}

struct EndpointResolver<'a, 'work, N, E, P> {
    layer: &'work PendingLayer<'a, N, E, P>,
    resolved: &'work [Layer<'a, N, E, P>],
    path: &'work [ReferenceId],
}

impl<'a, N, E, P> EndpointResolver<'a, '_, N, E, P> {
    fn resolve(
        &self,
        node: SparseNodeId,
        selection: &TemplatePort<P>,
        direction: PublicPortDirection,
        declaration: EndpointDeclaration,
    ) -> Result<ResolvedPort<'a, P>, TemplateError> {
        let TemplatePort::Reference { port } = selection else {
            return Ok(ResolvedPort {
                node: NodeAddress {
                    layer: self.resolved.len(),
                    node,
                },
                forwarded: None,
            });
        };
        let child = &self.resolved[self.layer.children[&node]];
        let ports = match direction {
            PublicPortDirection::Input => &child.inputs,
            PublicPortDirection::Output => &child.outputs,
        };
        let entry = self
            .layer
            .definition
            .graph()
            .node(node)
            .expect("引用位仍在模板图中");
        let TemplateNode::Reference { id, .. } = entry.weight() else {
            unreachable!("编辑入口保证端口类型匹配节点种类");
        };
        let endpoint = ports.get(port).ok_or_else(|| {
            at(
                self.layer.version,
                self.path,
                TemplateErrorKind::MissingPublicPort {
                    declaration,
                    reference: *id,
                    target_version: child.version.clone(),
                    port: *port,
                },
            )
        })?;
        Ok(ResolvedPort {
            node: endpoint.node,
            forwarded: endpoint.forwarded,
        })
    }

    fn ports(&self, direction: PublicPortDirection) -> Result<ResolvedPorts<'a, P>, TemplateError> {
        self.layer
            .definition
            .public_ports(direction)
            .iter()
            .map(|(id, endpoint)| {
                let declaration = match direction {
                    PublicPortDirection::Input => EndpointDeclaration::PublicInput { port: *id },
                    PublicPortDirection::Output => EndpointDeclaration::PublicOutput { port: *id },
                };
                let mut resolved =
                    self.resolve(endpoint.node, &endpoint.port, direction, declaration)?;
                if let TemplatePort::Node { port } = &endpoint.port {
                    resolved.forwarded = Some(port);
                }
                Ok((*id, resolved))
            })
            .collect()
    }

    fn edges(&self) -> Result<Vec<ResolvedEdge<'a, P>>, TemplateError> {
        let graph = self.layer.definition.graph();
        self.layer
            .definition
            .edge_order()
            .iter()
            .map(|&id| {
                let edge = graph.edge(id).expect("边顺序对应现存边");
                let (source, target) = (edge.source(), edge.target());
                let weight = edge.weight();
                let source = self.resolve(
                    source,
                    &weight.source_port,
                    PublicPortDirection::Output,
                    EndpointDeclaration::EdgeSource { edge: weight.id },
                )?;
                let target = self.resolve(
                    target,
                    &weight.target_port,
                    PublicPortDirection::Input,
                    EndpointDeclaration::EdgeTarget { edge: weight.id },
                )?;
                Ok(ResolvedEdge { id, source, target })
            })
            .collect()
    }
}

fn resolve_layers<'a, N, E, P>(
    root: &TemplateVersion,
    catalog: &'a TemplateCatalog<N, E, P>,
) -> Result<Vec<Layer<'a, N, E, P>>, TemplateError> {
    let root = PendingLayer::open(catalog, root, &[], None)?;
    let mut active = HashSet::from([root.version]);
    let mut pending = vec![root];
    let mut path = Vec::new();
    let mut resolved = Vec::new();
    while let Some(current) = pending.last_mut() {
        if let Some((node, reference, version)) = current.next_reference() {
            path.push(reference);
            if active.contains(&version) {
                return Err(at(&version, &path, TemplateErrorKind::ReferenceCycle));
            }
            let child = PendingLayer::open(catalog, &version, &path, Some(node))?;
            active.insert(child.version);
            pending.push(child);
            continue;
        }
        let current = pending.pop().expect("已有一层待解析");
        let resolver = EndpointResolver {
            layer: &current,
            resolved: &resolved,
            path: &path,
        };
        let layer = Layer {
            version: current.version,
            definition: current.definition,
            path: path.clone(),
            inputs: resolver.ports(PublicPortDirection::Input)?,
            outputs: resolver.ports(PublicPortDirection::Output)?,
            edges: resolver.edges()?,
        };
        if let Some(parent_node) = current.parent_node {
            pending
                .last_mut()
                .expect("非根层有父层")
                .children
                .insert(parent_node, resolved.len());
            path.pop();
        }
        active.remove(current.version);
        resolved.push(layer);
    }
    Ok(resolved)
}

pub(super) fn validate_inner<N, E, P>(
    root: &TemplateVersion,
    catalog: &TemplateCatalog<N, E, P>,
) -> Result<(), TemplateError> {
    resolve_layers(root, catalog).map(|_| ())
}

pub(super) fn instantiate_inner<N: Clone, E: Clone, P: Clone>(
    root: &TemplateVersion,
    catalog: &TemplateCatalog<N, E, P>,
) -> Result<GraphInstance<N, E, P>, TemplateError> {
    // 先解析完整计划；失败时尚未复制任何业务数据。
    let layers = resolve_layers(root, catalog)?;
    let mut graph = SparseGraph::new();
    let mut node_origins = HashMap::new();
    let mut instance_nodes = Vec::with_capacity(layers.len());
    for layer in &layers {
        let mut local_nodes = HashMap::new();
        for &id in layer.definition.node_order() {
            let entry = layer
                .definition
                .graph()
                .node(id)
                .expect("节点顺序对应现存节点");
            if let TemplateNode::Node { id: origin, data } = entry.weight() {
                let instance_id = graph.insert_node(data.clone()).map_err(|cause| {
                    at(
                        layer.version,
                        &layer.path,
                        TemplateErrorKind::Storage { cause },
                    )
                })?;
                local_nodes.insert(id, instance_id);
                node_origins.insert(
                    instance_id,
                    NodeOrigin {
                        version: layer.version.clone(),
                        node: *origin,
                        reference_path: layer.path.clone(),
                    },
                );
            }
        }
        instance_nodes.push(local_nodes);
    }
    for layer in &layers {
        for edge in &layer.edges {
            let entry = layer
                .definition
                .graph()
                .edge(edge.id)
                .expect("展开计划中的边仍在模板图中");
            let weight = entry.weight();
            let source = instance_nodes[edge.source.node.layer][&edge.source.node.node];
            let target = instance_nodes[edge.target.node.layer][&edge.target.node.node];
            graph
                .insert_edge(
                    source,
                    target,
                    InstanceEdge {
                        source_port: edge.source.business_port(&weight.source_port).clone(),
                        target_port: edge.target.business_port(&weight.target_port).clone(),
                        data: weight.data.clone(),
                    },
                )
                .map_err(|cause| {
                    at(
                        layer.version,
                        &layer.path,
                        TemplateErrorKind::Storage { cause },
                    )
                })?;
        }
    }
    Ok(GraphInstance {
        root_version: root.clone(),
        graph,
        node_origins,
    })
}

impl<P> ResolvedPort<'_, P> {
    fn business_port<'a>(&'a self, selection: &'a TemplatePort<P>) -> &'a P {
        match selection {
            TemplatePort::Node { port } => port,
            TemplatePort::Reference { .. } => self.forwarded.expect("引用位端口已解析为业务端口"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{TemplateEndpoint, TemplateNodeId};

    type Draft = TemplateDefinition<(), (), u16>;

    fn version(id: &str, number: &str) -> TemplateVersion {
        TemplateVersion {
            template_id: id.into(),
            version: number.into(),
        }
    }

    fn reference(draft: &mut Draft, id: u64, version: &TemplateVersion) -> SparseNodeId {
        draft
            .add_node(TemplateNode::Reference {
                id: ReferenceId(id),
                name: None,
                target_version: version.clone(),
            })
            .unwrap()
    }

    #[test]
    fn rejects_reentry_of_an_exact_version_and_reports_the_closing_path() {
        let first = version("review", "1");
        let second = version("review", "2");
        let mut first_draft = Draft::new("first".into());
        reference(&mut first_draft, 8, &second);
        let second_draft = Draft::new("second".into());
        let mut catalog =
            TemplateCatalog::from([(first.clone(), first_draft), (second.clone(), second_draft)]);
        // 同一模板的另一个版本仍可进入；只有闭合到精确版本才是环。
        assert!(resolve_layers(&first, &catalog).is_ok());
        reference(catalog.get_mut(&second).unwrap(), 3, &first);
        let error = resolve_layers(&first, &catalog)
            .err()
            .expect("应检测到循环");
        assert!(matches!(error.kind, TemplateErrorKind::ReferenceCycle));
        assert_eq!(error.location.version, first);
        assert_eq!(
            error.location.reference_path,
            [ReferenceId(8), ReferenceId(3)]
        );
    }

    #[test]
    fn resolves_repeated_versions_independently_and_forwards_both_directions() {
        use PublicPortDirection::{Input, Output};

        let root = version("root", "1");
        let middle = version("review", "2");
        let leaf = version("leaf", "3");
        let mut leaf_draft = Draft::new("leaf".into());
        let input_node = leaf_draft
            .add_node(TemplateNode::Node {
                id: TemplateNodeId(1),
                data: (),
            })
            .unwrap();
        let output_node = leaf_draft
            .add_node(TemplateNode::Node {
                id: TemplateNodeId(2),
                data: (),
            })
            .unwrap();
        for (direction, node, port) in [(Input, input_node, 110), (Output, output_node, 220)] {
            leaf_draft
                .set_public_port(
                    direction,
                    PublicPortId(4),
                    TemplateEndpoint {
                        node,
                        port: TemplatePort::Node { port },
                    },
                )
                .unwrap();
        }
        let mut middle_draft = Draft::new("review".into());
        let nested = reference(&mut middle_draft, 5, &leaf);
        for direction in [Input, Output] {
            middle_draft
                .set_public_port(
                    direction,
                    PublicPortId(6),
                    TemplateEndpoint {
                        node: nested,
                        port: TemplatePort::Reference {
                            port: PublicPortId(4),
                        },
                    },
                )
                .unwrap();
        }
        let mut root_draft = Draft::new("root".into());
        for (reference_id, public_id) in [(9, 10), (3, 20)] {
            let node = reference(&mut root_draft, reference_id, &middle);
            for direction in [Input, Output] {
                root_draft
                    .set_public_port(
                        direction,
                        PublicPortId(public_id),
                        TemplateEndpoint {
                            node,
                            port: TemplatePort::Reference {
                                port: PublicPortId(6),
                            },
                        },
                    )
                    .unwrap();
            }
        }
        let catalog = TemplateCatalog::from([
            (root.clone(), root_draft),
            (middle, middle_draft),
            (leaf.clone(), leaf_draft),
        ]);
        let layers = resolve_layers(&root, &catalog).unwrap();
        let resolved_root = layers.last().unwrap();
        for (port, reference) in [
            (PublicPortId(10), ReferenceId(9)),
            (PublicPortId(20), ReferenceId(3)),
        ] {
            let input = &resolved_root.inputs[&port];
            let output = &resolved_root.outputs[&port];
            assert_eq!(input.node.layer, output.node.layer);
            let destination = &layers[input.node.layer];
            assert_eq!(destination.version, &leaf);
            assert_eq!(destination.path, [reference, ReferenceId(5)]);
            assert_eq!(
                (input.node.node, input.forwarded.copied()),
                (input_node, Some(110))
            );
            assert_eq!(
                (output.node.node, output.forwarded.copied()),
                (output_node, Some(220))
            );
        }
    }
}
