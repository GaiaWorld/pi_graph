macro_rules! ty { ($($t:tt)*) => { [u8; stringify!($($t)*).len()] }; }
#[derive(graph_derive::NodeExt)]
enum E { V(ty!((Self))) }
fn main() {}
