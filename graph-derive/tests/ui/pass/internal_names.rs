#![allow(dead_code, non_upper_case_globals)]
macro_rules! id { ($t:ty) => { $t }; }
#[derive(graph_derive::NodeExt)]
enum E<const __field_0: usize> { V([u8; __field_0]), Empty }
#[derive(graph_derive::NodeExt)]
enum Recursive<T> { V(Option<Box<id!(Recursive<T>)>>, T), Empty }
fn main() {
    let mut e = E::V([3; 2]);
    e.as_v_mut().unwrap().field_0_mut()[0] = 7;
    assert_eq!(e.as_v().unwrap().field_0()[0], 7);
    let mut r = Recursive::V(Some(Box::new(Recursive::Empty)), 4);
    assert!(r.as_v().unwrap().field_0().as_ref().unwrap().is_empty());
    *r.as_v_mut().unwrap().field_0_mut() = None;
}
