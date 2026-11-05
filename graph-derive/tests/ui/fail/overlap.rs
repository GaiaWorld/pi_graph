#[derive(graph_derive::NodeExt)] enum Model { A(u8) } fn reject() { let mut x = Model::A(0); let mut v = x.as_a_mut().unwrap(); let a = v.field_0_mut(); let b = v.field_0_mut(); *a += *b; }
fn main() {}
