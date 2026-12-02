// ANCHOR: derive
use graph_derive::NodeExt;

#[derive(NodeExt)]
enum Tile {
    Ground { elevation: i16 },
    Water { depth: u16 },
}

#[test]
fn generated_model_methods() {
    let mut tile = Tile::Ground { elevation: 3 };
    assert!(tile.is_ground());
    *tile.as_ground_mut().unwrap().elevation_mut() = 5;
    assert_eq!(*tile.as_ground().unwrap().elevation(), 5);
    assert!(Tile::Water { depth: 2 }.is_water());
}
// ANCHOR_END: derive

// ANCHOR: port_model
#[derive(PartialEq, Eq)]
enum ValueType {
    Number,
    Text,
}

#[derive(graph_derive::NodePorts)]
#[ports(value_type = ValueType)]
enum Task {
    #[output(id = 0, ty = ValueType::Number)]
    Number,
    #[output(id = 0, ty = ValueType::Text)]
    Text,
    #[input(id = 0, ty = ValueType::Number, array, name = "values")]
    Gather,
}
// ANCHOR_END: port_model

#[test]
fn guide_port_graph_accepts_number_fan_in_and_rejects_invalid_links() {
    // ANCHOR: port_connect
    use graph_core::{InPortEdges, PortConnect, PortConnectError, PortEndpoint};
    use graph_storage::{PortEdge, PortGraph, SparseGraph};

    let mut graph =
        PortGraph::try_from_graph(SparseGraph::<Task, PortEdge<&str, u32>>::new()).unwrap();
    let first = graph.insert_node(Task::Number).unwrap();
    let second = graph.insert_node(Task::Number).unwrap();
    let text = graph.insert_node(Task::Text).unwrap();
    let sink = graph.insert_node(Task::Gather).unwrap();
    let port = |node| PortEndpoint { node, port: 0 };

    let a = graph.connect(port(first), port(sink), "first").unwrap();
    let b = graph.connect(port(second), port(sink), "second").unwrap();
    assert_eq!(graph.in_port_edges(sink, 0).collect::<Vec<_>>(), [a, b]);
    for (node, expected) in [
        (first, PortConnectError::DuplicateConnection),
        (text, PortConnectError::TypeMismatch),
    ] {
        let error = graph
            .connect(port(node), port(sink), "invalid")
            .unwrap_err();
        assert_eq!(error.current_context(), &expected);
    }
    // ANCHOR_END: port_connect
}
