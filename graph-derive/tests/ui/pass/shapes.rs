#![deny(warnings)]
#![allow(dead_code)]
#[derive(graph_derive::NodeExt)]
enum Empty {}
#[derive(graph_derive::NodeExt)]
enum Single { A }
#[derive(graph_derive::EdgeExt)]
enum Generic<T = String, const N: usize = 1> where T: AsRef<str> { A([T; N]), B }
fn main() {
    let mut x = Single::A;
    assert!(x.as_a().is_some());
    assert!(x.as_a_mut().is_some());
    let mut g: Generic = Generic::A([String::from("yes")]);
    assert_eq!(g.as_a().unwrap().field_0()[0], "yes");
    g.as_a_mut().unwrap().field_0_mut()[0].push('!');
}
