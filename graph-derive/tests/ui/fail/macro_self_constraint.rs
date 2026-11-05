macro_rules! ty { ($t:ty) => { $t }; }
#[derive(graph_derive::NodeExt)]
enum E<T> where T: Into<ty!(Option<Box<Self>>)> { V(T) }
fn main() {}
