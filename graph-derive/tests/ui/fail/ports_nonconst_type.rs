fn runtime_type() -> u8 { 1 }
#[derive(graph_derive::NodePorts)]
#[ports(value_type = u8)]
#[input(id = 1, ty = runtime_type())]
struct Model;
fn main() {}
