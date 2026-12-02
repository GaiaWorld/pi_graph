use graph_core::{
    EdgeAccess, EdgeEndpoints, EdgeRef, InEdges, NodeAccess, NodeIds, NodeRef, OutEdges,
};
use graph_template::*;

#[test]
fn instantiates_two_nested_references_with_resolved_ports_and_ordered_adjacency() {
    // ANCHOR: template_catalog
    let root_version = version("root", "3");
    let review = version("review", "2");
    let latest = version("review", "3");
    let notify = version("notify", "1");
    let mut leaf = TemplateDefinition::new("notify".into());
    let send = leaf.add_node(node(8, "send")).unwrap();
    let audit = leaf.add_node(node(2, "audit")).unwrap();
    leaf.add_edge(
        audit,
        send,
        TemplateEdge {
            id: TemplateEdgeId(7),
            source_port: local(10),
            target_port: local(20),
            data: "prepare",
        },
    )
    .unwrap();
    leaf.add_edge(
        send,
        audit,
        TemplateEdge {
            id: TemplateEdgeId(3),
            source_port: local(11),
            target_port: local(21),
            data: "log",
        },
    )
    .unwrap();
    leaf.set_public_port(
        PublicPortDirection::Input,
        PublicPortId(4),
        TemplateEndpoint {
            node: send,
            port: local(22),
        },
    )
    .unwrap();
    leaf.set_public_port(
        PublicPortDirection::Output,
        PublicPortId(4),
        TemplateEndpoint {
            node: send,
            port: local(12),
        },
    )
    .unwrap();
    let mut middle = TemplateDefinition::new("review".into());
    let nested = middle.add_node(reference(4, notify.clone())).unwrap();
    for direction in [PublicPortDirection::Input, PublicPortDirection::Output] {
        middle
            .set_public_port(
                direction,
                PublicPortId(5),
                TemplateEndpoint {
                    node: nested,
                    port: public(4),
                },
            )
            .unwrap();
    }
    let mut root = TemplateDefinition::new("root".into());
    let submit = root.add_node(node(1, "submit")).unwrap();
    let first = root.add_node(reference(9, review.clone())).unwrap();
    let second = root.add_node(reference(3, review.clone())).unwrap();
    root.add_edge(
        submit,
        first,
        TemplateEdge {
            id: TemplateEdgeId(8),
            source_port: local(13),
            target_port: public(5),
            data: "submit",
        },
    )
    .unwrap();
    let handoff = root
        .add_edge(
            first,
            second,
            TemplateEdge {
                id: TemplateEdgeId(1),
                source_port: public(5),
                target_port: public(5),
                data: "handoff",
            },
        )
        .unwrap();
    let mut newer = TemplateDefinition::new("review".into());
    let replacement = newer.add_node(node(6, "replacement")).unwrap();
    newer
        .set_public_port(
            PublicPortDirection::Input,
            PublicPortId(5),
            TemplateEndpoint {
                node: replacement,
                port: local(30),
            },
        )
        .unwrap();
    newer
        .set_public_port(
            PublicPortDirection::Output,
            PublicPortId(6),
            TemplateEndpoint {
                node: replacement,
                port: local(31),
            },
        )
        .unwrap();
    let mut catalog = TemplateCatalog::from([
        (root_version.clone(), root),
        (review, middle),
        (notify.clone(), leaf),
        (latest.clone(), newer),
    ]);
    // ANCHOR_END: template_catalog
    // ANCHOR: template_expand
    let instance = instantiate(&root_version, &catalog).unwrap();
    let graph = instance.graph();
    assert_eq!(instance.root_version(), &root_version);
    let ids: Vec<_> = graph.node_ids().collect();
    assert_eq!(
        ids.iter()
            .map(|&id| *graph.node(id).unwrap().weight())
            .collect::<Vec<_>>(),
        ["send", "audit", "send", "audit", "submit"]
    );
    for (id, reference) in [(ids[0], ReferenceId(9)), (ids[2], ReferenceId(3))] {
        let origin = instance.node_origin(id).unwrap();
        assert_eq!(origin.version, notify);
        assert_eq!(origin.node, TemplateNodeId(8));
        assert_eq!(origin.reference_path, [reference, ReferenceId(4)]);
    }
    assert!(instance
        .node_origin(ids[4])
        .unwrap()
        .reference_path
        .is_empty());
    assert_eq!(
        graph
            .in_edges(ids[0])
            .map(|id| graph.edge(id).unwrap().weight().data)
            .collect::<Vec<_>>(),
        ["prepare", "submit"]
    );
    let out: Vec<_> = graph.out_edges(ids[0]).collect();
    assert_eq!(
        out.iter()
            .map(|&id| graph.edge(id).unwrap().weight().data)
            .collect::<Vec<_>>(),
        ["log", "handoff"]
    );
    assert_eq!(graph.endpoints(out[1]), Some((ids[0], ids[2])));
    let wire = graph.edge(out[1]).unwrap();
    assert_eq!(
        (wire.weight().source_port, wire.weight().target_port),
        (12, 22)
    );

    // ANCHOR_END: template_expand
    catalog
        .get_mut(&root_version)
        .unwrap()
        .set_reference_version(first, latest.clone())
        .unwrap();
    for error in [
        validate(&root_version, &catalog).unwrap_err(),
        instantiate(&root_version, &catalog).err().unwrap(),
    ] {
        assert_eq!(error.location.version, root_version);
        assert!(
            matches!(error.kind, TemplateErrorKind::MissingPublicPort { declaration: EndpointDeclaration::EdgeSource { edge: TemplateEdgeId(1) }, reference: ReferenceId(9), target_version, port: PublicPortId(5) } if target_version == latest)
        );
    }
    catalog
        .get_mut(&root_version)
        .unwrap()
        .set_edge_ports(handoff, public(6), public(5))
        .unwrap();
    assert_eq!(
        instantiate(&root_version, &catalog)
            .unwrap()
            .graph()
            .node_count(),
        4
    );
    assert_eq!(instance.graph().node_count(), 5);
}

fn version(template_id: &str, version: &str) -> TemplateVersion {
    TemplateVersion {
        template_id: template_id.into(),
        version: version.into(),
    }
}

fn node<N>(id: u64, data: N) -> TemplateNode<N> {
    TemplateNode::Node {
        id: TemplateNodeId(id),
        data,
    }
}

fn reference<N>(id: u64, target_version: TemplateVersion) -> TemplateNode<N> {
    TemplateNode::Reference {
        id: ReferenceId(id),
        name: None,
        target_version,
    }
}

fn local<P>(port: P) -> TemplatePort<P> {
    TemplatePort::Node { port }
}
fn public<P>(port: u64) -> TemplatePort<P> {
    TemplatePort::Reference {
        port: PublicPortId(port),
    }
}

#[test]
fn validates_exact_versions_and_locates_first_error_without_clone_bounds() {
    struct NonClone;
    let root = version("root", "1");
    let child = version("child", "2");
    let missing = version("child", "1");
    let mut root_draft = TemplateDefinition::<NonClone, NonClone, NonClone>::new("root".into());
    root_draft.add_node(node(1, NonClone)).unwrap();
    let first = root_draft.add_node(reference(7, missing.clone())).unwrap();
    root_draft.add_node(reference(3, child.clone())).unwrap();
    root_draft
        .set_public_port(
            PublicPortDirection::Input,
            PublicPortId(9),
            TemplateEndpoint {
                node: first,
                port: public(5),
            },
        )
        .unwrap();
    let mut child_draft = TemplateDefinition::new("child".into());
    let leaf = child_draft.add_node(node(1, NonClone)).unwrap();
    child_draft
        .set_public_port(
            PublicPortDirection::Output,
            PublicPortId(5),
            TemplateEndpoint {
                node: leaf,
                port: local(NonClone),
            },
        )
        .unwrap();
    let mut catalog =
        TemplateCatalog::from([(root.clone(), root_draft), (child.clone(), child_draft)]);
    let err = validate(&root, &catalog).unwrap_err();
    assert_eq!(err.location.version, missing);
    assert_eq!(err.location.reference_path, [ReferenceId(7)]);
    assert!(matches!(err.kind, TemplateErrorKind::MissingVersion));
    catalog
        .get_mut(&root)
        .unwrap()
        .set_reference_version(first, child.clone())
        .unwrap();
    let err = validate(&root, &catalog).unwrap_err();
    assert_eq!(err.location.version, root);
    assert!(err.location.reference_path.is_empty());
    assert!(
        matches!(err.kind, TemplateErrorKind::MissingPublicPort { declaration: EndpointDeclaration::PublicInput { port: PublicPortId(9) }, reference: ReferenceId(7), target_version, port: PublicPortId(5) } if target_version == child)
    );
    catalog
        .get_mut(&root)
        .unwrap()
        .remove_public_port(PublicPortDirection::Input, PublicPortId(9));
    validate(&root, &catalog).unwrap();
}

#[test]
fn both_entrypoints_report_first_error_in_declaration_and_edge_endpoint_order() {
    use PublicPortDirection::{Input, Output};

    let root = version("root", "1");
    let parent = version("parent", "2");
    let child = version("child", "3");
    let mut root_draft = TemplateDefinition::<(), (), u8>::new("root".into());
    root_draft.add_node(reference(50, parent.clone())).unwrap();
    let mut parent_draft = TemplateDefinition::new("parent".into());
    let source = parent_draft.add_node(reference(7, child.clone())).unwrap();
    let target = parent_draft.add_node(reference(8, child.clone())).unwrap();
    // 按与诊断优先级不同的顺序编辑，且同一方向的端口编号不按升序声明。
    let edge = parent_draft
        .add_edge(
            source,
            target,
            TemplateEdge {
                id: TemplateEdgeId(10),
                source_port: public(30),
                target_port: public(40),
                data: (),
            },
        )
        .unwrap();
    for (direction, id, missing) in [(Output, 3, 23), (Input, 9, 19), (Input, 1, 11)] {
        parent_draft
            .set_public_port(
                direction,
                PublicPortId(id),
                TemplateEndpoint {
                    node: source,
                    port: public(missing),
                },
            )
            .unwrap();
    }
    let mut child_draft = TemplateDefinition::new("child".into());
    let leaf = child_draft.add_node(node(1, ())).unwrap();
    for direction in [Input, Output] {
        child_draft
            .set_public_port(
                direction,
                PublicPortId(99),
                TemplateEndpoint {
                    node: leaf,
                    port: local(0),
                },
            )
            .unwrap();
    }
    let mut catalog = TemplateCatalog::from([
        (root.clone(), root_draft),
        (parent.clone(), parent_draft),
        (child.clone(), child_draft),
    ]);
    let first_error = |catalog: &TemplateCatalog<(), (), u8>| {
        let signature = |error: TemplateError| {
            let TemplateErrorKind::MissingPublicPort {
                declaration,
                reference,
                target_version,
                port,
            } = error.kind
            else {
                panic!("应报告公开端口缺失：{:?}", error.kind);
            };
            let declaration = match declaration {
                EndpointDeclaration::PublicInput { port } => ("input", port.0),
                EndpointDeclaration::PublicOutput { port } => ("output", port.0),
                EndpointDeclaration::EdgeSource { edge } => ("source", edge.0),
                EndpointDeclaration::EdgeTarget { edge } => ("target", edge.0),
            };
            (
                error.location.version,
                error.location.reference_path,
                declaration,
                reference,
                target_version,
                port,
            )
        };
        let validation = signature(validate(&root, catalog).unwrap_err());
        let instantiation = signature(instantiate(&root, catalog).err().expect("应拒绝实例化"));
        assert_eq!(validation, instantiation);
        assert_eq!(validation.0, parent);
        assert_eq!(validation.1, [ReferenceId(50)]);
        assert_eq!(validation.4, child);
        (validation.2, validation.3, validation.5)
    };
    for (direction, id, missing, kind) in [
        (Input, 9, 19, "input"),
        (Input, 1, 11, "input"),
        (Output, 3, 23, "output"),
    ] {
        assert_eq!(
            first_error(&catalog),
            ((kind, id), ReferenceId(7), PublicPortId(missing))
        );
        assert!(catalog
            .get_mut(&parent)
            .unwrap()
            .remove_public_port(direction, PublicPortId(id)));
    }
    assert_eq!(
        first_error(&catalog),
        (("source", 10), ReferenceId(7), PublicPortId(30))
    );
    catalog
        .get_mut(&parent)
        .unwrap()
        .set_edge_ports(edge, public(99), public(40))
        .unwrap();
    assert_eq!(
        first_error(&catalog),
        (("target", 10), ReferenceId(8), PublicPortId(40))
    );
    catalog
        .get_mut(&parent)
        .unwrap()
        .set_edge_ports(edge, public(99), public(99))
        .unwrap();
    validate(&root, &catalog).unwrap();
    assert!(instantiate(&root, &catalog).is_ok());
}

#[test]
fn rejects_only_a_cycle_on_the_active_path_and_reports_the_closing_reference() {
    let root = version("root", "1");
    let child = version("child", "1");
    let mut a = TemplateDefinition::<(), (), ()>::new("root".into());
    a.add_node(reference(8, child.clone())).unwrap();
    let mut b = TemplateDefinition::new("child".into());
    b.add_node(reference(2, root.clone())).unwrap();
    let catalog = TemplateCatalog::from([(root.clone(), a), (child, b)]);
    let err = validate(&root, &catalog).unwrap_err();
    assert!(matches!(err.kind, TemplateErrorKind::ReferenceCycle));
    assert_eq!(err.location.version, root);
    assert_eq!(
        err.location.reference_path,
        [ReferenceId(8), ReferenceId(2)]
    );
}
