mod bridge { pub use runtime::{Project, ProjectMut}; }
#[derive(graph_derive::NodeExt)]
#[graph(core = crate::bridge)]
enum Model { Value(u8) }
#[derive(graph_derive::NodePorts)]
#[graph(core = runtime)]
#[ports(value_type = u8)]
#[input(id = 7, ty = 1)]
struct Ports;
fn main() {
    assert_eq!(runtime::NodePorts::input_ports(&Ports).collect::<Vec<_>>(), vec![7]);
    let mut x = Model::Value(4);
    *runtime::ProjectMut::<ModelValue>::project_mut(&mut x).unwrap().field_0_mut() = 7;
    assert_eq!(*runtime::Project::<ModelValue>::project(&x).unwrap().field_0(), 7);
}
