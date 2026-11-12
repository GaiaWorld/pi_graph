macro_rules! identity_type { ($ty:ty) => { $ty }; }
trait Bound<X> {}
impl<T, X> Bound<X> for T {}
#[derive(graph_derive::NodePorts)]
#[ports(value_type = u8)]
struct Model<T: Bound<identity_type!(Self)>> { value: T }
fn main() {}
