#[derive(graph_derive::NodeExt)] enum Bad { A { #[graph(core = graph_core)] x: u8 } }
fn main() {}
