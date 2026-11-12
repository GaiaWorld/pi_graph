use graph_derive::NodePorts;

#[derive(NodePorts)]
#[ports(value_type = u8)]
#[input(id = 1, ty = 1)]
#[input(id = 1, ty = 2)]
struct Duplicate;

#[derive(NodePorts)]
#[ports(value_type = u8)]
#[output(id = 1, ty = 1, array)]
struct OutputArray;

#[derive(NodePorts)]
struct Missing;

#[derive(NodePorts)]
#[ports(value_type = u8)]
#[input(id = "bad", ty = 1)]
struct BadId;

#[derive(NodePorts)]
#[ports(value_type = u8)]
#[input(id = 1, ty = 1, name = 9)]
struct BadName;

#[derive(NodePorts)]
#[ports(value_type = u8)]
#[input(id = 1, ty = 1, surprise)]
struct Unknown;

#[derive(NodePorts)]
#[ports(value_type = u8)]
struct Field { #[input(id = 1, ty = 1)] value: u8 }

fn main() {}
