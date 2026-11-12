use graph_core::{InputPortRef, NodePorts, PortRef};
#[derive(graph_derive::NodePorts, graph_derive::NodeExt)]
#[ports(value_type = u8)]
enum Model<'__port_view, T> where T: '__port_view {
    #[input(id = 7, ty = 1)]
    #[input(id = 3, ty = 1, array)]
    #[output(id = 7, ty = 1)]
    Named { value: &'__port_view T },
    Tuple(T),
    Unit,
}
fn main() {
    let value = String::new();
    let model = Model::Named { value: &value };
    assert_eq!(model.input_ports().collect::<Vec<_>>(), vec![7, 3]);
    assert_eq!(model.output_ports().collect::<Vec<_>>(), vec![7]);
    assert_eq!(model.input_port(3).unwrap().mode(), graph_core::InputMode::Array);
    assert_eq!(model.output_port(7).unwrap().name(), None);
    let _ = Model::Tuple(value);
    let _ = Model::<u8>::Unit;
}
