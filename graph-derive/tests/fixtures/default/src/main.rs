
#[derive(graph_derive::NodeExt)]

enum Model { Value(u8) }
#[derive(graph_derive::NodePorts)]
#[ports(value_type = u8)]
#[input(id = 7, ty = 1)]
struct Ports;
fn main() {
    assert_eq!(graph_core::NodePorts::input_ports(&Ports).collect::<Vec<_>>(), vec![7]);
    let mut x = Model::Value(4);
    *graph_core::ProjectMut::<ModelValue>::project_mut(&mut x).unwrap().field_0_mut() = 7;
    assert_eq!(*graph_core::Project::<ModelValue>::project(&x).unwrap().field_0(), 7);
}
