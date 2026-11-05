macro_rules! ty { ($e:expr) => { u8 }; }
#[derive(graph_derive::NodeExt)]
enum E<T> { V(ty!(Self::N), T) }
impl<T> E<T> { const N: usize = 1; }
fn main() {}
