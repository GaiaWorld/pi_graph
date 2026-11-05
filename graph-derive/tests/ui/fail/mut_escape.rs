#[derive(graph_derive::NodeExt)] enum Model { A(u8) } fn reject(x: &mut Model) -> &mut u8 { let mut v = x.as_a_mut().unwrap(); v.field_0_mut() }
fn main() {}
