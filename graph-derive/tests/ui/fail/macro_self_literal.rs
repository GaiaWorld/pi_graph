macro_rules! ty { (Self) => { u8 }; }
#[derive(graph_derive::EdgeExt)]
enum E { V(ty!(Self)) }
fn main() {}
