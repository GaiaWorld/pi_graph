pub use runtime::{Project, ProjectMut};
#[derive(graph_derive::NodeExt)]
pub enum Model { Value(u8) }
#[test]
fn runtime_library_uses_crate_path() {
    let mut x = Model::Value(1);
    *ProjectMut::<ModelValue>::project_mut(&mut x).unwrap().field_0_mut() = 6;
    assert_eq!(*Project::<ModelValue>::project(&x).unwrap().field_0(), 6);
}
