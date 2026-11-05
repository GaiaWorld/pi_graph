macro_rules! id { ($t:ty) => { $t }; }
#[derive(graph_derive::NodeExt)]
enum E { V(Option<Box<id!(Self)>>), Empty }
fn main() {}
