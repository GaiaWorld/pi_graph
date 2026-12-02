use graph_core::{EdgeAccess, EdgeRef, NodeAccess, NodeRef};
fn node_port<P>(port: P) -> TemplatePort<P> {
    TemplatePort::Node { port }
}
fn edge<E>(id: u64, data: E) -> TemplateEdge<E, u8> {
    TemplateEdge {
        id: TemplateEdgeId(id),
        source_port: node_port(1),
        target_port: node_port(2),
        data,
    }
}
#[test]
fn adds_edges_with_valid_local_endpoint_kinds_only() {
    let mut draft = TemplateDefinition::new("root".into());
    let a = draft.add_node(ordinary(1, ())).unwrap();
    let b = draft.add_node(reference(2, "missing")).unwrap();
    assert!(
        matches!(draft.add_edge(a,b,edge(1,())), Err(TemplateEditError::PortKindMismatch { node }) if node == b)
    );
    let mut valid = edge(1, ());
    valid.target_port = TemplatePort::Reference {
        port: PublicPortId(9),
    };
    let id = draft.add_edge(a, b, valid).unwrap();
    assert!(matches!(
        draft.add_edge(a, a, edge(1, ())),
        Err(TemplateEditError::DuplicateEdge {
            id: TemplateEdgeId(1)
        })
    ));
    assert_eq!(draft.edge_order(), &[id]);
}

#[test]
fn sets_public_ports_in_place_and_rejects_wrong_kind() {
    let mut draft = TemplateDefinition::<(), (), u8>::new("root".into());
    let a = draft.add_node(ordinary(1, ())).unwrap();
    let b = draft.add_node(reference(2, "2")).unwrap();
    let input = PublicPortDirection::Input;
    let output = PublicPortDirection::Output;
    for (direction, id) in [(input, 2), (input, 1), (output, 2)] {
        draft
            .set_public_port(
                direction,
                PublicPortId(id),
                TemplateEndpoint {
                    node: a,
                    port: node_port(8),
                },
            )
            .unwrap();
    }
    assert!(matches!(
        draft.set_public_port(
            input,
            PublicPortId(2),
            TemplateEndpoint {
                node: b,
                port: node_port(8)
            }
        ),
        Err(TemplateEditError::PortKindMismatch { .. })
    ));
    assert_eq!(draft.public_ports(input)[0].1.node, a);
    draft
        .set_public_port(
            input,
            PublicPortId(2),
            TemplateEndpoint {
                node: b,
                port: TemplatePort::Reference {
                    port: PublicPortId(3),
                },
            },
        )
        .unwrap();
    assert_eq!(draft.public_ports(input)[0].0, PublicPortId(2));
    assert_eq!(draft.public_ports(input)[0].1.node, b);
    assert_eq!(draft.public_ports(output)[0].1.node, a);
}

#[test]
fn removes_public_port_only_from_selected_direction() {
    let mut draft = TemplateDefinition::<(), (), u8>::new("root".into());
    let node = draft.add_node(ordinary(1, ())).unwrap();
    let input = PublicPortDirection::Input;
    let output = PublicPortDirection::Output;
    for (direction, id) in [(input, 2), (input, 1), (output, 2)] {
        draft
            .set_public_port(
                direction,
                PublicPortId(id),
                TemplateEndpoint {
                    node,
                    port: node_port(8),
                },
            )
            .unwrap();
    }
    assert!(draft.remove_public_port(input, PublicPortId(2)));
    assert!(!draft.remove_public_port(input, PublicPortId(2)));
    assert_eq!(draft.public_ports(input)[0].0, PublicPortId(1));
    assert_eq!(draft.public_ports(output)[0].0, PublicPortId(2));
}

struct PanicValue(u8, bool);
impl Drop for PanicValue {
    fn drop(&mut self) {
        assert!(
            !self.1 || std::thread::panicking(),
            "intentional destructor panic"
        );
    }
}
#[test]
fn deletes_node_only_after_public_port_removed_and_repairs_after_unwind() {
    let mut draft = TemplateDefinition::new("root".into());
    let a = draft.add_node(ordinary(1, PanicValue(0, false))).unwrap();
    let b = draft.add_node(ordinary(2, PanicValue(0, true))).unwrap();
    let c = draft.add_node(ordinary(3, PanicValue(0, false))).unwrap();
    let surviving = draft.add_edge(a, c, edge(1, ())).unwrap();
    let incident = draft.add_edge(b, b, edge(2, ())).unwrap();
    let input = PublicPortDirection::Input;
    draft
        .set_public_port(
            input,
            PublicPortId(7),
            TemplateEndpoint {
                node: b,
                port: node_port(8),
            },
        )
        .unwrap();
    let blocked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| draft.remove_node(b)));
    assert!(matches!(
        blocked,
        Ok(Err(TemplateEditError::NodeExposed {
            direction: PublicPortDirection::Input,
            port: PublicPortId(7)
        }))
    ));
    assert_eq!(draft.edge_order(), &[surviving, incident]);
    draft.remove_public_port(input, PublicPortId(7));
    let panic = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| draft.remove_node(b)));
    assert!(panic.is_err());
    assert_eq!(draft.node_order(), &[a, c]);
    assert_eq!(draft.edge_order(), &[surviving]);
    assert!(!draft.remove_node(b).unwrap());
}

#[test]
fn deletes_edge_and_preserves_surviving_declarations_after_unwind() {
    let mut draft = TemplateDefinition::new("root".into());
    let node = draft.add_node(ordinary(1, ())).unwrap();
    let before = draft
        .add_edge(node, node, edge(7, PanicValue(0, false)))
        .unwrap();
    let removed = draft
        .add_edge(node, node, edge(4, PanicValue(0, true)))
        .unwrap();
    let after = draft
        .add_edge(node, node, edge(2, PanicValue(0, false)))
        .unwrap();
    let panic =
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| draft.remove_edge(removed)));
    assert!(panic.is_err());
    assert_eq!(draft.edge_order(), &[before, after]);
    assert!(!draft.remove_edge(removed).unwrap());
}

#[test]
fn switches_reference_in_place_without_requiring_target_in_catalog() {
    let mut draft = TemplateDefinition::new("root".into());
    let a = draft.add_node(ordinary(1, ())).unwrap();
    let b = draft.add_node(reference(2, "2")).unwrap();
    let mut wire = edge(9, ());
    wire.target_port = TemplatePort::Reference {
        port: PublicPortId(7),
    };
    let wire_id = draft.add_edge(a, b, wire).unwrap();
    draft.set_reference_version(b, version("3")).unwrap();
    assert!(
        matches!(draft.set_reference_version(a,version("4")), Err(TemplateEditError::NotReference { node }) if node == a)
    );
    let entry = draft.graph().node(b).unwrap();
    assert!(
        matches!(entry.weight(),TemplateNode::Reference {id: ReferenceId(2), name: Some(name), target_version} if name == "first" && *target_version == version("3"))
    );
    assert_eq!(draft.node_order(), &[a, b]);
    assert_eq!(draft.edge_order(), &[wire_id]);
    assert!(matches!(
        draft.graph().edge(wire_id).unwrap().weight().target_port,
        TemplatePort::Reference {
            port: PublicPortId(7)
        }
    ));
}

#[test]
fn replaces_both_edge_ports_before_old_values_drop() {
    let mut draft = TemplateDefinition::new("root".into());
    let a = draft.add_node(ordinary(1, ())).unwrap();
    let b = draft.add_node(ordinary(2, ())).unwrap();
    let wire = draft
        .add_edge(
            a,
            b,
            TemplateEdge {
                id: TemplateEdgeId(3),
                source_port: node_port(PanicValue(1, true)),
                target_port: node_port(PanicValue(2, false)),
                data: "wire",
            },
        )
        .unwrap();
    let panic = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        draft.set_edge_ports(
            wire,
            node_port(PanicValue(5, false)),
            node_port(PanicValue(6, false)),
        )
    }));
    assert!(panic.is_err());
    let entry = draft.graph().edge(wire).unwrap();
    assert!(matches!(
        entry.weight().source_port,
        TemplatePort::Node {
            port: PanicValue(5, _)
        }
    ));
    assert!(matches!(
        entry.weight().target_port,
        TemplatePort::Node {
            port: PanicValue(6, _)
        }
    ));
    assert_eq!(entry.weight().data, "wire");
    assert_eq!(draft.edge_order(), &[wire]);
}

use graph_template::*;

fn ordinary<N>(id: u64, data: N) -> TemplateNode<N> {
    TemplateNode::Node {
        id: TemplateNodeId(id),
        data,
    }
}

fn version(number: &str) -> TemplateVersion {
    TemplateVersion {
        template_id: "review".into(),
        version: number.into(),
    }
}

fn reference(id: u64, number: &str) -> TemplateNode<()> {
    TemplateNode::Reference {
        id: ReferenceId(id),
        name: Some("first".into()),
        target_version: version(number),
    }
}

#[test]
fn adds_nodes_in_declaration_order_with_independent_identity_spaces() {
    let mut draft = TemplateDefinition::<(), (), u8>::new("root".into());
    let ordinary_id = draft.add_node(ordinary(4, ())).unwrap();
    let reference_id = draft.add_node(reference(4, "2")).unwrap();
    assert!(matches!(
        draft.add_node(ordinary(4, ())),
        Err(TemplateEditError::DuplicateNode {
            id: TemplateNodeId(4)
        })
    ));
    assert!(matches!(
        draft.add_node(reference(4, "3")),
        Err(TemplateEditError::DuplicateReference { id: ReferenceId(4) })
    ));
    assert_eq!(draft.node_order(), &[ordinary_id, reference_id]);
    assert_eq!(draft.graph().node_count(), 2);
}
