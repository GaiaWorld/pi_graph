mod bridge { pub use runtime::{Project, ProjectMut}; }
#[derive(graph_derive::NodeExt)]
#[graph(core = crate::bridge)]
enum Model { Value(u8) }
fn main() {
    let mut x = Model::Value(4);
    *runtime::ProjectMut::<ModelValue>::project_mut(&mut x).unwrap().field_0_mut() = 7;
    assert_eq!(*runtime::Project::<ModelValue>::project(&x).unwrap().field_0(), 7);
}
