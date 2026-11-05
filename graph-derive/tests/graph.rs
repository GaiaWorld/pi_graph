use graph_core::*;
use graph_derive::{EdgeExt, NodeExt};
use graph_query::{EdgeSearch, NodeSearch};
use graph_storage::*;
use std::cell::RefCell;
#[derive(NodeExt)]
enum Tile {
    Ground { height: i32 },
    Water,
}
#[derive(EdgeExt)]
enum Link {
    Road(u8),
    Blocked,
}
#[test]
fn predicates_scan_real_storage_and_projection_writes_preserve_topology() {
    let mut g = GridGraph::<_, _, Square4>::from_fn(
        3,
        1,
        |c| {
            if c.is_some_and(|c| c.a == 1) {
                Tile::Water
            } else {
                Tile::Ground { height: 2 }
            }
        },
        |_| Link::Road(5),
    )
    .unwrap();
    assert_eq!(
        g.search_nodes(&Tile::is_ground)
            .unwrap()
            .collect::<Vec<_>>(),
        vec![GridCoord { a: 0, b: 0 }, GridCoord { a: 2, b: 0 }]
    );
    assert_eq!(g.search_edges(&Link::is_road).unwrap().count(), 4);
    let c = GridCoord { a: 0, b: 0 };
    let mut node = g.node_mut(c).unwrap();
    *ProjectMut::<TileGround>::project_mut(&mut node)
        .unwrap()
        .height_mut() = 17;
    assert_eq!(
        *Project::<TileGround>::project(&g.node(c).unwrap())
            .unwrap()
            .height(),
        17
    );
    let id = GridLink {
        source: c,
        direction: SquareDir4::Right,
    };
    let mut edge = g.edge_mut(id).unwrap();
    *ProjectMut::<LinkRoad>::project_mut(&mut edge)
        .unwrap()
        .field_0_mut() = 9;
    assert_eq!(
        *Project::<LinkRoad>::project(&g.edge(id).unwrap())
            .unwrap()
            .field_0(),
        9
    );
    assert_eq!(g.link_count(), 4);
    assert!(!Link::Blocked.is_road());
    let h = GridGraph::<_, _, Square8>::from_fn(2, 2, |_| Tile::Water, |_| Link::Road(1)).unwrap();
    let diagonal = GridLink {
        source: c,
        direction: SquareDir8::DownRight,
    };
    assert!(Project::<LinkRoad>::project(&h.edge_optional(diagonal).unwrap()).is_none());
}
#[test]
fn projections_are_scoped_to_real_read_and_write_guards() {
    let cell = RefCell::new(Tile::Ground { height: 4 });
    {
        let mut node = NodeReference::new(1, cell.borrow_mut());
        let mut view = ProjectMut::<TileGround>::project_mut(&mut node).unwrap();
        *view.height_mut() = 12;
        assert_eq!(*view.height(), 12);
    }
    let node = NodeReference::new(1, cell.borrow());
    assert_eq!(*Project::<TileGround>::project(&node).unwrap().height(), 12);
    let edges = RefCell::new(Link::Road(1));
    {
        let mut edge = EdgeReference::new(0, 1, 2, edges.borrow_mut());
        *ProjectMut::<LinkRoad>::project_mut(&mut edge)
            .unwrap()
            .field_0_mut() = 3;
    }
    let edge = OptionalEdgeReference::new(0, 1, 2, Some(edges.borrow()));
    assert_eq!(*Project::<LinkRoad>::project(&edge).unwrap().field_0(), 3);
    let mut absent = OptionalEdgeReference::<_, _, &mut Link>::new(0, 1, 2, None);
    assert!(ProjectMut::<LinkRoad>::project_mut(&mut absent).is_none());
}
