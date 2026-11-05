#![allow(dead_code)]
macro_rules! ty { ($t:ty) => { $t }; }
macro_rules! bytes { ($($t:tt)*) => { [u8; stringify!($($t)*).len()] }; }
macro_rules! literal { (unchanged) => { u8 }; }
#[derive(graph_derive::NodeExt)]
enum E<T> where T: Into<ty!(Option<Box<E<T>>>)> {
    V(T, bytes!(abc), literal!(unchanged)), Empty
}
struct Value;
impl From<Value> for Option<Box<E<Value>>> { fn from(_: Value) -> Self { None } }
#[derive(graph_derive::EdgeExt)]
enum Recursive<T> { V(Option<Box<ty!(Recursive<T>)>>, T), Empty }
fn main() {
    let mut x = E::V(Value, [1, 2, 3], 4);
    assert_eq!(x.as_v().unwrap().field_1(), &[1, 2, 3]);
    *x.as_v_mut().unwrap().field_2_mut() = 8;
    assert_eq!(*x.as_v().unwrap().field_2(), 8);
    let r = Recursive::V(Some(Box::new(Recursive::Empty)), 5);
    assert!(r.as_v().unwrap().field_0().as_ref().unwrap().is_empty());
}
