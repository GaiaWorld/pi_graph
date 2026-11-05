#[derive(graph_derive::NodeExt)] enum Model { A(u8) } fn reject(x: &Model) -> &u8 { let v = x.as_a().unwrap(); v.field_0() }
fn main() {}
