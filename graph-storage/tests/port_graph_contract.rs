//! Public port-graph contracts.
use graph_core::{
    AtomicGraphInsert, AtomicGraphRemove, CoexistingGraphRead, GraphBase, GraphRemove, InEdges,
    NodeAccess, NodeIds, NodeRef,
};
use graph_storage::{SparseEdgeId, SparseNodeId};
use std::{cell::Cell, rc::Rc};

type Storage = SparseGraph<Node, PortEdge<String, u32>>;

struct Guard<R> {
    reference: R,
    alive: Rc<Cell<usize>>,
}
impl<R> Guard<R> {
    fn new(reference: R, alive: &Rc<Cell<usize>>) -> Self {
        alive.set(alive.get() + 1);
        Self {
            reference,
            alive: Rc::clone(alive),
        }
    }
}
impl<R> Drop for Guard<R> {
    fn drop(&mut self) {
        self.alive.set(self.alive.get() - 1);
    }
}
impl<R: NodeRef> NodeRef for Guard<R> {
    type NodeId = R::NodeId;
    type Weight = R::Weight;
    fn id(&self) -> Self::NodeId {
        self.reference.id()
    }
    fn weight(&self) -> &Self::Weight {
        self.reference.weight()
    }
}
impl<R: EdgeRef> EdgeRef for Guard<R> {
    type NodeId = R::NodeId;
    type EdgeId = R::EdgeId;
    type Weight = R::Weight;
    fn id(&self) -> Self::EdgeId {
        self.reference.id()
    }
    fn source(&self) -> Self::NodeId {
        self.reference.source()
    }
    fn target(&self) -> Self::NodeId {
        self.reference.target()
    }
    fn weight(&self) -> &Self::Weight {
        self.reference.weight()
    }
}
#[derive(Debug)]
struct Injected;

impl std::fmt::Display for Injected {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("injected backend failure")
    }
}

impl std::error::Error for Injected {}
struct Backend {
    storage: Storage,
    fail: Rc<Cell<bool>>,
    alive: Rc<Cell<usize>>,
}
impl GraphBase for Backend {
    type NodeId = SparseNodeId;
    type EdgeId = SparseEdgeId;
}
impl NodeAccess for Backend {
    type Node = Node;
    type NodeRef<'a> = Guard<<Storage as NodeAccess>::NodeRef<'a>>;
    fn node(&self, id: SparseNodeId) -> Option<Self::NodeRef<'_>> {
        self.storage
            .node(id)
            .map(|reference| Guard::new(reference, &self.alive))
    }
}
impl EdgeAccess for Backend {
    type Edge = PortEdge<String, u32>;
    type EdgeRef<'a> = Guard<<Storage as EdgeAccess>::EdgeRef<'a>>;
    fn edge(&self, id: SparseEdgeId) -> Option<Self::EdgeRef<'_>> {
        self.storage
            .edge(id)
            .map(|reference| Guard::new(reference, &self.alive))
    }
}
impl NodeIds for Backend {
    type NodeIds<'a> = <Storage as NodeIds>::NodeIds<'a>;
    fn node_ids(&self) -> Self::NodeIds<'_> {
        self.storage.node_ids()
    }
}
impl EdgeIds for Backend {
    type EdgeIds<'a> = <Storage as EdgeIds>::EdgeIds<'a>;
    fn edge_ids(&self) -> Self::EdgeIds<'_> {
        self.storage.edge_ids()
    }
}
impl InEdges for Backend {
    type InEdges<'a> = <Storage as InEdges>::InEdges<'a>;
    fn in_edges(&self, node: SparseNodeId) -> Self::InEdges<'_> {
        self.storage.in_edges(node)
    }
}
impl graph_core::OutEdges for Backend {
    type OutEdges<'a> = <Storage as graph_core::OutEdges>::OutEdges<'a>;
    fn out_edges(&self, node: SparseNodeId) -> Self::OutEdges<'_> {
        self.storage.out_edges(node)
    }
}
impl CoexistingGraphRead for Backend {}
impl GraphInsert for Backend {
    type Node = Node;
    type Edge = PortEdge<String, u32>;
    type Error = Injected;
    fn insert_node(&mut self, node: Node) -> Result<SparseNodeId, Injected> {
        assert_eq!(self.alive.get(), 0);
        if self.fail.get() {
            return Err(Injected);
        }
        self.storage.insert_node(node).map_err(|_| Injected)
    }
    fn insert_edge(
        &mut self,
        source: SparseNodeId,
        target: SparseNodeId,
        edge: Self::Edge,
    ) -> Result<SparseEdgeId, Injected> {
        assert_eq!(self.alive.get(), 0);
        if self.fail.get() {
            return Err(Injected);
        }
        self.storage
            .insert_edge(source, target, edge)
            .map_err(|_| Injected)
    }
}
impl AtomicGraphInsert for Backend {}
impl GraphRemove for Backend {
    type Error = Injected;
    fn remove_node(&mut self, node: SparseNodeId) -> Result<bool, Injected> {
        assert_eq!(self.alive.get(), 0);
        if self.fail.get() {
            return Err(Injected);
        }
        self.storage.remove_node(node).map_err(|_| Injected)
    }
    fn remove_edge(&mut self, edge: SparseEdgeId) -> Result<bool, Injected> {
        assert_eq!(self.alive.get(), 0);
        if self.fail.get() {
            return Err(Injected);
        }
        self.storage.remove_edge(edge).map_err(|_| Injected)
    }
}
impl AtomicGraphRemove for Backend {}

#[test]
fn guards_coexist_and_backend_failures_preserve_state_and_original_cause() {
    let fail = Rc::new(Cell::new(false));
    let alive = Rc::new(Cell::new(0));
    let backend = Backend {
        storage: Storage::new(),
        fail: Rc::clone(&fail),
        alive: Rc::clone(&alive),
    };
    let mut graph = PortGraph::try_from_graph(backend).unwrap();
    let node = graph
        .insert_node(Node::new(&[1], &[1, 2], InputMode::Array))
        .unwrap();
    let source = PortEndpoint { node, port: 1 };
    let target = PortEndpoint { node, port: 1 };
    let edge = graph.connect(source, target, String::from("kept")).unwrap();
    {
        let node_view = graph.node_ports(node).unwrap();
        let edge_view = graph.edge(edge).unwrap();
        assert_eq!(alive.get(), 2);
        assert!(node_view.input_port(1).is_some());
        assert_eq!(edge_view.weight(), "kept");
        assert_eq!(
            graph_core::InPortEdges::in_port_edges(&graph, node, 1).collect::<Vec<_>>(),
            vec![edge]
        );
    }
    assert_eq!(alive.get(), 0);
    fail.set(true);
    let revision = graph.revision();
    let before = observe(&graph);
    let error = graph
        .insert_node(Node::new(&[5], &[5], InputMode::Array))
        .unwrap_err();
    assert!(error.downcast_ref::<Injected>().is_some());
    assert_eq!(error.current_context(), &PortGraphError::StorageFailure);
    assert_eq!(observe(&graph), before);
    let error = graph
        .connect(PortEndpoint { node, port: 2 }, target, String::new())
        .unwrap_err();
    assert!(error.downcast_ref::<Injected>().is_some());
    assert_eq!(error.current_context(), &PortConnectError::StorageFailure);
    assert_eq!(observe(&graph), before);
    let error = graph.disconnect(edge).unwrap_err();
    assert!(error.downcast_ref::<Injected>().is_some());
    assert_eq!(observe(&graph), before);
    let error = graph.remove_node(node).unwrap_err();
    assert!(error.downcast_ref::<Injected>().is_some());
    assert_eq!(observe(&graph), before);
    assert_eq!(graph.revision(), revision);
    assert_eq!(graph.node_ids().collect::<Vec<_>>(), vec![node]);
    assert_eq!(graph.edge_ids().collect::<Vec<_>>(), vec![edge]);
    assert_eq!(graph.edge(edge).unwrap().weight(), "kept");
    assert_eq!(
        graph_core::EdgePortEndpoints::port_endpoints(&graph, edge),
        Some((source, target))
    );
    fail.set(false);
    assert!(graph.disconnect(edge).unwrap());
    assert!(graph.remove_node(node).unwrap());
}

use graph_core::{
    EdgeAccess, EdgeIds, EdgeRef, GraphInsert, InputMode, InputPortRef, NodePorts, PortAccess,
    PortConnect, PortConnectError, PortEndpoint, PortRef,
};
use graph_storage::{PortEdge, PortGraph, PortGraphError, SparseGraph};

#[derive(PartialEq, Eq)]
struct Kind(u8);
struct Input {
    id: u32,
    kind: Kind,
    mode: InputMode,
    name: &'static str,
}
struct Output {
    id: u32,
    kind: Kind,
    name: &'static str,
}
impl PortRef for &Input {
    type ValueType = Kind;
    fn value_type(&self) -> &Kind {
        &self.kind
    }
    fn name(&self) -> Option<&str> {
        Some(self.name)
    }
}
impl InputPortRef for &Input {
    fn mode(&self) -> InputMode {
        self.mode
    }
}
impl PortRef for &Output {
    type ValueType = Kind;
    fn value_type(&self) -> &Kind {
        &self.kind
    }
    fn name(&self) -> Option<&str> {
        Some(self.name)
    }
}
struct Node {
    inputs: Vec<Input>,
    outputs: Vec<Output>,
    business: String,
}
impl Node {
    fn new(inputs: &[u32], outputs: &[u32], mode: InputMode) -> Self {
        Self {
            inputs: inputs
                .iter()
                .map(|id| Input {
                    id: *id,
                    kind: Kind(1),
                    mode,
                    name: "input",
                })
                .collect(),
            outputs: outputs
                .iter()
                .map(|id| Output {
                    id: *id,
                    kind: Kind(1),
                    name: "output",
                })
                .collect(),
            business: String::from("business"),
        }
    }
}
impl NodePorts for Node {
    type PortId = u32;
    type ValueType = Kind;
    type InputRef<'a> = &'a Input;
    type OutputRef<'a> = &'a Output;
    type InputPorts<'a> = std::vec::IntoIter<u32>;
    type OutputPorts<'a> = std::vec::IntoIter<u32>;
    fn input_port(&self, id: u32) -> Option<&Input> {
        self.inputs.iter().find(|port| port.id == id)
    }
    fn output_port(&self, id: u32) -> Option<&Output> {
        self.outputs.iter().find(|port| port.id == id)
    }
    fn input_ports(&self) -> Self::InputPorts<'_> {
        self.inputs
            .iter()
            .map(|port| port.id)
            .collect::<Vec<_>>()
            .into_iter()
    }
    fn output_ports(&self) -> Self::OutputPorts<'_> {
        self.outputs
            .iter()
            .map(|port| port.id)
            .collect::<Vec<_>>()
            .into_iter()
    }
}

type Graph = PortGraph<SparseGraph<Node, PortEdge<String, u32>>>;

#[derive(Debug, PartialEq, Eq)]
struct Observable {
    revision: u64,
    nodes: Vec<(
        SparseNodeId,
        String,
        Vec<(u32, u8, InputMode, String)>,
        Vec<(u32, u8, String)>,
    )>,
    edges: Vec<(
        SparseEdgeId,
        PortEndpoint<SparseNodeId, u32>,
        PortEndpoint<SparseNodeId, u32>,
        String,
    )>,
    adjacency: Vec<(SparseNodeId, Vec<SparseEdgeId>, Vec<SparseEdgeId>)>,
}
fn observe<G>(graph: &PortGraph<G>) -> Observable
where
    G: CoexistingGraphRead<Node = Node, Edge = PortEdge<String, u32>>
        + GraphBase<NodeId = SparseNodeId, EdgeId = SparseEdgeId>
        + NodeIds
        + EdgeIds
        + graph_core::OutEdges,
{
    use graph_core::{EdgePortEndpoints, OutEdges};
    let ids = graph.node_ids().collect::<Vec<_>>();
    Observable {
        revision: graph.revision(),
        nodes: ids
            .iter()
            .map(|id| {
                let node = graph.node(*id).unwrap();
                let node = node.weight();
                (
                    *id,
                    node.business.clone(),
                    node.inputs
                        .iter()
                        .map(|port| (port.id, port.kind.0, port.mode, port.name.to_owned()))
                        .collect(),
                    node.outputs
                        .iter()
                        .map(|port| (port.id, port.kind.0, port.name.to_owned()))
                        .collect(),
                )
            })
            .collect(),
        edges: graph
            .edge_ids()
            .map(|id| {
                let (source, target) = graph.port_endpoints(id).unwrap();
                (id, source, target, graph.edge(id).unwrap().weight().clone())
            })
            .collect(),
        adjacency: ids
            .iter()
            .map(|id| {
                (
                    *id,
                    graph.in_edges(*id).collect(),
                    graph.out_edges(*id).collect(),
                )
            })
            .collect(),
    }
}

#[test]
fn rejected_replacements_preserve_every_observable_and_do_not_consume_new_history() {
    for change in 0..6 {
        let mut graph = Graph::try_from_graph(SparseGraph::new()).unwrap();
        let source = graph
            .insert_node(Node::new(&[], &[1, 2], InputMode::Array))
            .unwrap();
        let target = graph
            .insert_node(Node::new(&[9, 10], &[], InputMode::Array))
            .unwrap();
        for (port, input) in [(2, 9), (1, 10), (1, 9)] {
            graph
                .connect(
                    PortEndpoint { node: source, port },
                    PortEndpoint {
                        node: target,
                        port: input,
                    },
                    format!("{port}->{input}"),
                )
                .unwrap();
        }
        let (id, mut candidate) = if change < 3 {
            (target, Node::new(&[10, 9, 77], &[], InputMode::Array))
        } else {
            (source, Node::new(&[], &[2, 1, 77], InputMode::Array))
        };
        candidate.business = String::from("must not commit");
        match change {
            0 => candidate.inputs[1].kind = Kind(2),
            1 => candidate.inputs[1].mode = InputMode::Single,
            2 => {
                candidate.inputs.remove(1);
            }
            3 => candidate.outputs[1].kind = Kind(2),
            4 => {
                candidate.outputs.remove(1);
            }
            _ => {
                candidate.outputs[0].kind = Kind(2);
            }
        }
        let before = observe(&graph);
        let error = graph.replace_node(id, candidate).unwrap_err();
        assert_eq!(error.current_context(), &PortGraphError::PortInUse);
        assert_eq!(observe(&graph), before, "case {change}");
        // 失败候选中的新编号 77 不得进入已用历史；成功加入后删除则必须保留历史。
        let candidate = if change < 3 {
            Node::new(&[9, 10, 77], &[], InputMode::Array)
        } else {
            Node::new(&[], &[1, 2, 77], InputMode::Array)
        };
        graph.replace_node(id, candidate).unwrap();
        let without = if change < 3 {
            Node::new(&[9, 10], &[], InputMode::Array)
        } else {
            Node::new(&[], &[1, 2], InputMode::Array)
        };
        graph.replace_node(id, without).unwrap();
        let before = observe(&graph);
        let reused = if change < 3 {
            Node::new(&[77, 9, 10], &[], InputMode::Array)
        } else {
            Node::new(&[], &[77, 1, 2], InputMode::Array)
        };
        assert_eq!(
            graph
                .replace_node(id, reused)
                .unwrap_err()
                .current_context(),
            &PortGraphError::PortIdReused
        );
        assert_eq!(observe(&graph), before);
    }
}

#[test]
fn connection_and_schema_error_matrix_preserves_order_weights_endpoints_and_revision() {
    let mut graph = Graph::try_from_graph(SparseGraph::new()).unwrap();
    let source = graph
        .insert_node(Node::new(&[], &[1, 2], InputMode::Array))
        .unwrap();
    let target = graph
        .insert_node(Node::new(&[9, 10], &[], InputMode::Single))
        .unwrap();
    let mut wrong = Node::new(&[9], &[], InputMode::Array);
    wrong.inputs[0].kind = Kind(8);
    let wrong = graph.insert_node(wrong).unwrap();
    let missing = graph
        .insert_node(Node::new(&[], &[], InputMode::Array))
        .unwrap();
    graph.remove_node(missing).unwrap();
    let from = PortEndpoint {
        node: source,
        port: 1,
    };
    let to = PortEndpoint {
        node: target,
        port: 9,
    };
    graph.connect(from, to, String::from("existing")).unwrap();
    for (source, target, expected) in [
        (
            PortEndpoint {
                node: missing,
                port: 1,
            },
            to,
            PortConnectError::InvalidOutputEndpoint,
        ),
        (
            PortEndpoint {
                node: source,
                port: 99,
            },
            to,
            PortConnectError::InvalidOutputEndpoint,
        ),
        (
            from,
            PortEndpoint {
                node: missing,
                port: 9,
            },
            PortConnectError::InvalidInputEndpoint,
        ),
        (
            from,
            PortEndpoint {
                node: target,
                port: 99,
            },
            PortConnectError::InvalidInputEndpoint,
        ),
        (
            from,
            PortEndpoint {
                node: wrong,
                port: 9,
            },
            PortConnectError::TypeMismatch,
        ),
        (from, to, PortConnectError::DuplicateConnection),
        (
            PortEndpoint {
                node: source,
                port: 2,
            },
            to,
            PortConnectError::InputOccupied,
        ),
    ] {
        let before = observe(&graph);
        assert_eq!(
            graph
                .connect(source, target, String::from("rejected"))
                .unwrap_err()
                .current_context(),
            &expected
        );
        assert_eq!(observe(&graph), before);
    }
    let before = observe(&graph);
    assert_eq!(
        graph
            .insert_node(Node::new(&[77, 77], &[], InputMode::Array))
            .unwrap_err()
            .current_context(),
        &PortGraphError::InvalidSchema
    );
    assert_eq!(observe(&graph), before);
    assert_eq!(
        graph
            .replace_node(target, Node::new(&[9, 77, 77], &[], InputMode::Single))
            .unwrap_err()
            .current_context(),
        &PortGraphError::InvalidSchema
    );
    assert_eq!(observe(&graph), before);
    assert_eq!(
        graph
            .replace_node(missing, Node::new(&[], &[], InputMode::Array))
            .unwrap_err()
            .current_context(),
        &PortGraphError::MissingNode
    );
    assert_eq!(observe(&graph), before);
    graph
        .replace_node(target, Node::new(&[9, 10, 77], &[], InputMode::Single))
        .unwrap();
}

#[test]
fn nonempty_import_preserves_all_public_state_and_starts_new_history() {
    use graph_core::OutEdges;
    let mut storage = Storage::new();
    let source = storage
        .insert_node(Node::new(&[], &[1, 2], InputMode::Array))
        .unwrap();
    let target = storage
        .insert_node(Node::new(&[9], &[], InputMode::Array))
        .unwrap();
    let first = storage
        .insert_edge(source, target, PortEdge::new(2, 9, String::from("first")))
        .unwrap();
    let second = storage
        .insert_edge(source, target, PortEdge::new(1, 9, String::from("second")))
        .unwrap();
    let ids = storage.node_ids().collect::<Vec<_>>();
    let edges = storage.edge_ids().collect::<Vec<_>>();
    let incoming = storage.in_edges(target).collect::<Vec<_>>();
    let outgoing = storage.out_edges(source).collect::<Vec<_>>();
    let mut graph = Graph::try_from_graph(storage).unwrap();
    assert_eq!(graph.revision(), 0);
    assert_eq!(graph.node_ids().collect::<Vec<_>>(), ids);
    assert_eq!(graph.edge_ids().collect::<Vec<_>>(), edges);
    assert_eq!(graph.in_edges(target).collect::<Vec<_>>(), incoming);
    assert_eq!(graph.out_edges(source).collect::<Vec<_>>(), outgoing);
    assert_eq!(graph.edge(first).unwrap().weight(), "first");
    assert_eq!(graph.edge(second).unwrap().weight(), "second");
    graph
        .replace_node(target, Node::new(&[9, 77], &[], InputMode::Array))
        .unwrap();
    graph
        .replace_node(target, Node::new(&[9], &[], InputMode::Array))
        .unwrap();
    let mut graph = Graph::try_from_graph(graph.into_inner()).unwrap();
    graph
        .replace_node(target, Node::new(&[9, 77], &[], InputMode::Array))
        .unwrap();
}

#[test]
fn dynamic_ports_keep_connections_on_rename_and_never_reuse_deleted_ids() {
    let mut graph = Graph::try_from_graph(SparseGraph::new()).unwrap();
    let source = graph
        .insert_node(Node::new(&[9], &[1, 2], InputMode::Array))
        .unwrap();
    let target = graph
        .insert_node(Node::new(&[9, 10], &[1], InputMode::Array))
        .unwrap();
    let from = PortEndpoint {
        node: source,
        port: 1,
    };
    let to = PortEndpoint {
        node: target,
        port: 9,
    };
    // ANCHOR: port_replace
    let edge = graph.connect(from, to, String::from("value")).unwrap();
    let mut renamed = Node::new(&[10, 9], &[1], InputMode::Array);
    renamed.inputs[1].name = "renamed";
    renamed.business = String::from("updated");
    graph.replace_node(target, renamed).unwrap();
    assert_eq!(graph.edge(edge).unwrap().weight(), "value");
    {
        let view = graph.node_ports(target).unwrap();
        assert_eq!(view.input_port(9).unwrap().name(), Some("renamed"));
    }
    let revision = graph.revision();
    let error = graph
        .replace_node(target, Node::new(&[10], &[1], InputMode::Array))
        .unwrap_err();
    assert_eq!(error.current_context(), &PortGraphError::PortInUse);
    assert_eq!(graph.revision(), revision);
    assert!(graph.disconnect(edge).unwrap());
    graph
        .replace_node(target, Node::new(&[10], &[1], InputMode::Array))
        .unwrap();
    let revision = graph.revision();
    let error = graph
        .replace_node(target, Node::new(&[9, 10], &[1], InputMode::Array))
        .unwrap_err();
    assert_eq!(error.current_context(), &PortGraphError::PortIdReused);
    assert_eq!(graph.revision(), revision);
    // ANCHOR_END: port_replace
    // 同节点另一方向使用同号，其他节点的历史也互不干扰。
    graph
        .replace_node(target, Node::new(&[10], &[1, 9], InputMode::Array))
        .unwrap();
    graph
        .replace_node(source, Node::new(&[9], &[1, 2, 9], InputMode::Array))
        .unwrap();
}

#[test]
fn capacity_types_and_duplicate_pairs_are_independent_of_node_pairs() {
    let mut graph = Graph::try_from_graph(SparseGraph::new()).unwrap();
    let source = graph
        .insert_node(Node::new(&[], &[1, 2], InputMode::Array))
        .unwrap();
    let target = graph
        .insert_node(Node::new(&[1, 2], &[], InputMode::Single))
        .unwrap();
    let from = PortEndpoint {
        node: source,
        port: 1,
    };
    let to = PortEndpoint {
        node: target,
        port: 1,
    };
    graph.connect(from, to, String::new()).unwrap();
    let revision = graph.revision();
    let error = graph
        .connect(
            PortEndpoint {
                node: source,
                port: 2,
            },
            to,
            String::new(),
        )
        .unwrap_err();
    assert_eq!(error.current_context(), &PortConnectError::InputOccupied);
    assert_eq!(graph.revision(), revision);
    graph
        .connect(
            from,
            PortEndpoint {
                node: target,
                port: 2,
            },
            String::new(),
        )
        .unwrap();
    assert_eq!(graph.edge_ids().count(), 2);
    let mut mismatch = Node::new(&[3], &[], InputMode::Array);
    mismatch.inputs[0].kind = Kind(2);
    let mismatch = graph.insert_node(mismatch).unwrap();
    let error = graph
        .connect(
            from,
            PortEndpoint {
                node: mismatch,
                port: 3,
            },
            String::new(),
        )
        .unwrap_err();
    assert_eq!(error.current_context(), &PortConnectError::TypeMismatch);
}

#[test]
fn import_rejects_duplicate_schema_duplicate_connections_and_single_overflow() {
    let mut storage = SparseGraph::<Node, PortEdge<String, u32>>::new();
    storage
        .insert_node(Node::new(&[1, 1], &[], InputMode::Array))
        .unwrap();
    assert_eq!(
        Graph::try_from_graph(storage)
            .err()
            .unwrap()
            .current_context(),
        &PortGraphError::InvalidSchema
    );
    for (mode, second_output, expected) in [
        (InputMode::Array, 1, PortConnectError::DuplicateConnection),
        (InputMode::Single, 2, PortConnectError::InputOccupied),
    ] {
        let mut storage = SparseGraph::new();
        let node = storage.insert_node(Node::new(&[1], &[1, 2], mode)).unwrap();
        storage
            .insert_edge(node, node, PortEdge::new(1, 1, String::new()))
            .unwrap();
        storage
            .insert_edge(node, node, PortEdge::new(second_output, 1, String::new()))
            .unwrap();
        let error = Graph::try_from_graph(storage).err().unwrap();
        assert_eq!(error.current_context(), &PortGraphError::InvalidConnection);
        assert_eq!(error.downcast_ref::<PortConnectError>(), Some(&expected));
    }
}

#[test]
fn imported_edge_material_preserves_ports_and_non_clone_data() {
    struct Payload(String);
    let edge = PortEdge::new(17_u32, 42_u32, Payload(String::from("business")));
    assert_eq!(edge.source_port(), &17);
    assert_eq!(edge.target_port(), &42);
    assert_eq!(edge.data().0, "business");
}
