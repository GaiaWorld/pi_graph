#![allow(dead_code, non_camel_case_types)]
use graph_core::{Project, ProjectMut};
use graph_derive::{EdgeExt, NodeExt};

trait Associated {
    type Item;
}
#[derive(NodeExt)]
enum Tree<'__graph, T = String, const N: usize = 2>
where
    Self: Associated,
    T: '__graph,
{
    Branch {
        next: Option<Box<Self>>,
        value: <Self as Associated>::Item,
        data: &'__graph T,
        array: [T; N],
    },
    Leaf,
}
impl<'a, T, const N: usize> Associated for Tree<'a, T, N> {
    type Item = usize;
}

#[test]
fn self_types_and_generic_defaults_keep_original_binding() {
    let text = String::from("root");
    let mut tree: Tree<'_> = Tree::Branch {
        next: Some(Box::new(Tree::Leaf)),
        value: 7,
        data: &text,
        array: ["a".into(), "b".into()],
    };
    let view = Project::<TreeBranch>::project(&tree).unwrap();
    assert!(view.next().as_ref().unwrap().is_leaf());
    assert_eq!(*view.value(), 7);
    assert_eq!(view.data().as_str(), "root");
    assert_eq!(view.array()[1], "b");
    let mut view = ProjectMut::<TreeBranch>::project_mut(&mut tree).unwrap();
    *view.value_mut() = 11;
    *view.next_mut() = None;
    view.array_mut()[0] = "changed".into();
    assert_eq!(*view.value(), 11);
    assert!(tree.as_branch().unwrap().next().is_none());
    let _: TreeBranchRef<'_, '_, String, 2> = tree.as_branch().unwrap();
    let _: TreeBranchMut<'_, '_, String, 2> = tree.as_branch_mut().unwrap();
}

mod nested {
    use super::*;
    #[derive(EdgeExt)]
    #[graph(core = graph_core)]
    pub enum r#type {
        r#match { r#type: usize, __model: usize },
        Same(),
        Blank {},
    }
    #[derive(NodeExt)]
    pub enum Other {
        Same,
    }
}
#[test]
fn raw_names_empty_shapes_and_visibility() {
    let mut value = nested::r#type::r#match {
        r#type: 1,
        __model: 2,
    };
    assert_eq!(value.label(), nested::typeLabel::r#match);
    *value.as_match_mut().unwrap().r#type_mut() = 5;
    assert_eq!(*value.as_match().unwrap().r#type(), 5);
    assert_eq!(*value.as_match().unwrap().__model(), 2);
    assert!(nested::r#type::Same().as_same().is_some());
    assert!(nested::r#type::Blank {}.as_blank().is_some());
    assert!(nested::Other::Same.is_same());
}

mod no_prelude {
    #![no_implicit_prelude]
    #[derive(::graph_derive::NodeExt)]
    #[graph(core = ::graph_core)]
    pub enum Model {
        Value { data: ::core::primitive::u8 },
        Empty,
    }
}
#[test]
fn expansion_is_independent_of_prelude() {
    let x = no_prelude::Model::Value { data: 42 };
    assert_eq!(*x.as_value().unwrap().data(), 42);
}
