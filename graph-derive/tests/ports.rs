use graph_core::{InputMode, InputPortRef, NodePorts, PortRef};

#[derive(PartialEq, Eq)]
enum Kind {
    Number,
}

#[derive(graph_derive::NodePorts)]
#[ports(value_type = Kind)]
#[input(id = 8, ty = Kind::Number, name = "values", array)]
#[output(id = 8, ty = Kind::Number)]
struct Model<'a, T> {
    _value: &'a T,
}

#[derive(graph_derive::NodePorts)]
#[ports(value_type = Kind)]
enum Choice {
    #[input(id = 3, ty = Kind::Number)]
    Active,
    Empty,
}

#[derive(graph_derive::NodePorts)]
#[ports(value_type = Kind)]
enum Never {}

#[derive(graph_derive::NodePorts)]
#[ports(value_type = Kind)]
struct Empty;

trait Bound<X> {}
impl<T, X> Bound<X> for T {}
macro_rules! identity_type {
    ($ty:ty) => {
        $ty
    };
}

#[derive(graph_derive::NodePorts)]
#[ports(value_type = u8)]
#[input(id = 1, ty = Self::KIND)]
struct Recursive<T: Bound<Self>> {
    _value: T,
}
impl<T: Bound<Self>> Recursive<T> {
    const KIND: u8 = 4;
}

#[derive(graph_derive::NodePorts)]
#[ports(value_type = u8)]
struct Opaque<T: Bound<identity_type!(u8)>> {
    _value: T,
}

#[test]
fn explicit_ports_preserve_ids_modes_names_and_non_clone_type() {
    assert_eq!(
        Recursive { _value: () }.input_port(1).unwrap().value_type(),
        &4
    );
    assert_eq!(Opaque { _value: () }.input_ports().count(), 0);
    assert_eq!(Empty.input_ports().count(), 0);
    assert_eq!(std::mem::size_of::<Option<Never>>(), 0);
    let value = String::from("business");
    let model = Model { _value: &value };
    assert_eq!(model.input_ports().collect::<Vec<_>>(), vec![8]);
    let input = model.input_port(8).unwrap();
    assert!(input.value_type() == &Kind::Number);
    assert_eq!(input.name(), Some("values"));
    assert_eq!(input.mode(), InputMode::Array);
    assert_eq!(model.output_port(8).unwrap().name(), None);
    assert!(model.input_port(99).is_none());
    assert_eq!(
        Choice::Active.input_port(3).unwrap().mode(),
        InputMode::Single
    );
    assert_eq!(Choice::Empty.input_ports().count(), 0);
}
