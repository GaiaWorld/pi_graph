#[derive(graph_derive::NodeExt)] enum Bad { A { #[index] x: u8 } }
fn main() {}
