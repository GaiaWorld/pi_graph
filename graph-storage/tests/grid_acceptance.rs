use graph_core::*;
use graph_query::{EdgeSearch, NodeSearch};
use graph_storage::*;

#[test]
fn square4_direction_order() {
    use SquareDir4::*;
    assert_eq!(Square4::directions(), &[Up, Right, Down, Left]);
}

#[test]
fn square4_offsets() {
    use SquareDir4::*;
    assert_eq!(
        [Up, Right, Down, Left].map(Square4::offset),
        [(0, -1), (1, 0), (0, 1), (-1, 0)]
    );
}

#[test]
fn acceptance_t3() {
    use SquareDir4::*;
    assert_eq!(
        [Up, Right, Down, Left].map(Square4::opposite),
        [Down, Left, Up, Right]
    );
}

#[test]
fn acceptance_t4() {
    for d in [
        SquareDir4::Up,
        SquareDir4::Right,
        SquareDir4::Down,
        SquareDir4::Left,
    ] {
        assert!(Square4::has_border(d));
    }
}

#[test]
fn acceptance_t5() {
    let mut calls = Vec::new();
    let block = Square4::block_from_fn(|i| {
        calls.push(i);
        i + 10
    });
    assert_eq!(block, [10, 11, 12, 13]);
    assert_eq!(calls, [0, 1, 2, 3]);
}

#[test]
fn acceptance_t6() {
    assert_eq!(Square4::block_get(&[10, 11, 12, 13], 2), Some(&12));
    assert_eq!(Square4::block_get(&[10, 11, 12, 13], 4), None);
}

#[test]
fn acceptance_t7() {
    let mut block = [10, 11, 12, 13];
    *Square4::block_get_mut(&mut block, 2).unwrap() = 99;
    assert_eq!(block, [10, 11, 99, 13]);
    assert!(Square4::block_get_mut(&mut block, 4).is_none());
}

#[test]
fn acceptance_t8() {
    use SquareDir8::*;
    assert_eq!(
        Square8::directions(),
        &[Up, UpRight, Right, DownRight, Down, DownLeft, Left, UpLeft]
    );
}

#[test]
fn acceptance_t9() {
    use SquareDir8::*;
    assert_eq!(
        [Up, UpRight, Right, DownRight, Down, DownLeft, Left, UpLeft].map(Square8::offset),
        [
            (0, -1),
            (1, -1),
            (1, 0),
            (1, 1),
            (0, 1),
            (-1, 1),
            (-1, 0),
            (-1, -1)
        ]
    );
}

#[test]
fn acceptance_t10() {
    use SquareDir8::*;
    assert_eq!(
        [Up, UpRight, Right, DownRight, Down, DownLeft, Left, UpLeft].map(Square8::opposite),
        [Down, DownLeft, Left, UpLeft, Up, UpRight, Right, DownRight]
    );
}

#[test]
fn acceptance_t11() {
    use SquareDir8::*;
    assert_eq!(
        [Up, UpRight, Right, DownRight, Down, DownLeft, Left, UpLeft].map(Square8::has_border),
        [true, false, true, false, true, false, true, false]
    );
}

#[test]
fn acceptance_t12() {
    let mut calls = Vec::new();
    let block = Square8::block_from_fn(|i| {
        calls.push(i);
        i + 20
    });
    assert_eq!(block, [20, 21, 22, 23]);
    assert_eq!(calls, [0, 1, 2, 3]);
}

#[test]
fn acceptance_t13() {
    assert_eq!(Square8::block_get(&[20, 21, 22, 23], 3), Some(&23));
    assert_eq!(Square8::block_get(&[20, 21, 22, 23], 4), None);
}

#[test]
fn acceptance_t14() {
    let mut block = [20, 21, 22, 23];
    *Square8::block_get_mut(&mut block, 3).unwrap() = 99;
    assert_eq!(block, [20, 21, 22, 99]);
    assert!(Square8::block_get_mut(&mut block, 4).is_none());
}

#[test]
fn acceptance_t15() {
    use HexDir6::*;
    assert_eq!(
        Hex6::directions(),
        &[
            QPositive,
            QPositiveRNegative,
            RNegative,
            QNegative,
            QNegativeRPositive,
            RPositive
        ]
    );
}

#[test]
fn acceptance_t16() {
    use HexDir6::*;
    assert_eq!(
        [
            QPositive,
            QPositiveRNegative,
            RNegative,
            QNegative,
            QNegativeRPositive,
            RPositive
        ]
        .map(Hex6::offset),
        [(1, 0), (1, -1), (0, -1), (-1, 0), (-1, 1), (0, 1)]
    );
}

#[test]
fn acceptance_t17() {
    use HexDir6::*;
    assert_eq!(
        [
            QPositive,
            QPositiveRNegative,
            RNegative,
            QNegative,
            QNegativeRPositive,
            RPositive
        ]
        .map(Hex6::opposite),
        [
            QNegative,
            QNegativeRPositive,
            RPositive,
            QPositive,
            QPositiveRNegative,
            RNegative
        ]
    );
}

#[test]
fn acceptance_t18() {
    for d in [
        HexDir6::QPositive,
        HexDir6::QPositiveRNegative,
        HexDir6::RNegative,
        HexDir6::QNegative,
        HexDir6::QNegativeRPositive,
        HexDir6::RPositive,
    ] {
        assert!(Hex6::has_border(d));
    }
}

#[test]
fn acceptance_t19() {
    let mut calls = Vec::new();
    let block = Hex6::block_from_fn(|i| {
        calls.push(i);
        i + 30
    });
    assert_eq!(block, [30, 31, 32]);
    assert_eq!(calls, [0, 1, 2]);
}

#[test]
fn acceptance_t20() {
    assert_eq!(Hex6::block_get(&[30, 31, 32], 2), Some(&32));
    assert_eq!(Hex6::block_get(&[30, 31, 32], 3), None);
}

#[test]
fn acceptance_t21() {
    let mut block = [30, 31, 32];
    *Hex6::block_get_mut(&mut block, 2).unwrap() = 99;
    assert_eq!(block, [30, 31, 99]);
    assert!(Hex6::block_get_mut(&mut block, 3).is_none());
}

#[test]
fn acceptance_t22() {
    let value = 42;
    assert!(std::ptr::eq(Shared::value(&value, false), &value));
    assert!(std::ptr::eq(Shared::value(&value, true), &value));
}

#[test]
fn acceptance_t23() {
    let mut value = 42;
    *Shared::value_mut(&mut value, true) = 99;
    assert_eq!(value, 99);
    *Shared::value_mut(&mut value, false) = 12;
    assert_eq!(value, 12);
}

#[test]
fn acceptance_t24() {
    assert_eq!(*Bidirectional::value(&[10, 20], false), 10);
    assert_eq!(*Bidirectional::value(&[10, 20], true), 20);
}

#[test]
fn acceptance_t25() {
    let mut value = [10, 20];
    *Bidirectional::value_mut(&mut value, true) = 99;
    assert_eq!(value, [10, 99]);
    *Bidirectional::value_mut(&mut value, false) = 12;
    assert_eq!(value, [12, 99]);
}

#[test]
fn construction_initializes_physical_slots_in_order() {
    use std::cell::RefCell;
    let events = RefCell::new(Vec::new());
    let _g = GridGraph::<_, _, Square4>::from_fn(
        1,
        1,
        |c| {
            events.borrow_mut().push((true, c, None));
            ()
        },
        |b| {
            events.borrow_mut().push((false, None, b));
            ()
        },
    )
    .unwrap();
    let events = events.into_inner();
    assert_eq!(events.len(), 12);
    assert_eq!(
        events[..4].iter().map(|e| e.1).collect::<Vec<_>>(),
        vec![Some(GridCoord { a: 0, b: 0 }), None, None, None]
    );
    assert!(events[..4].iter().all(|e| e.0));
    assert!(events[4..].iter().all(|e| !e.0));
    let origin = GridCoord { a: 0, b: 0 };
    let id = |a, b| BorderId {
        first: a,
        second: b,
    };
    assert_eq!(
        events[4..].iter().map(|e| e.2).collect::<Vec<_>>(),
        vec![
            None,
            Some(id(GridCoord { a: 0, b: -1 }, origin)),
            Some(id(GridCoord { a: -1, b: 0 }, origin)),
            None,
            Some(id(origin, GridCoord { a: 1, b: 0 })),
            None,
            None,
            Some(id(origin, GridCoord { a: 0, b: 1 }))
        ]
    );
    let mut tiles = 0;
    let mut edges = Vec::new();
    let _h = GridGraph::<_, _, Hex6, Bidirectional>::from_fn(
        1,
        1,
        |_| {
            tiles += 1;
            ()
        },
        |id| {
            edges.push(id);
            [0, 1]
        },
    )
    .unwrap();
    assert_eq!(tiles, 4);
    assert_eq!(edges.len(), 12);
    assert_eq!(edges.iter().filter(|e| e.is_some()).count(), 6);
}

#[test]
fn construction_rejects_before_callbacks_and_cleans_panics() {
    use std::{cell::Cell, rc::Rc};
    let called = Cell::new(false);
    for (w, h) in [
        (0, 1),
        (1, 0),
        (i32::MAX as usize + 1, 1),
        (i32::MAX as usize, i32::MAX as usize),
    ] {
        assert!(GridGraph::<(), (), Square8>::from_fn(
            w,
            h,
            |_| {
                called.set(true);
                ()
            },
            |_| {
                called.set(true);
                ()
            }
        )
        .is_err());
        assert!(!called.get());
    }
    struct Tracked(Rc<Cell<usize>>);
    impl Drop for Tracked {
        fn drop(&mut self) {
            self.0.set(self.0.get() + 1);
        }
    }
    for panic_at in 0..16 {
        let made = Cell::new(0);
        let dropped = Rc::new(Cell::new(0));
        let make = || {
            let i = made.get();
            if i == panic_at {
                panic!("initializer");
            }
            made.set(i + 1);
            Tracked(dropped.clone())
        };
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            GridGraph::<_, _, Hex6>::from_fn(1, 1, |_| make(), |_| make())
        }));
        assert!(result.is_err());
        assert_eq!(made.get(), dropped.get());
    }
}

#[test]
fn acceptance_t34() {
    let _g = GridGraph::<String, i32, Square4>::new(1, 1).unwrap();
    assert!(matches!(
        GridGraph::<(), (), Hex6>::new(0, 1),
        Err(GridBuildError::EmptyExtent)
    ));
}

#[test]
fn acceptance_t41() {
    let g = GridGraph::<(), (), Square4>::new(5, 3).unwrap();
    assert_eq!(g.width(), 5);
}

#[test]
fn acceptance_t42() {
    let g = GridGraph::<(), (), Hex6>::new(5, 3).unwrap();
    assert_eq!(g.height(), 3);
}

#[test]
fn acceptance_t43() {
    let g = GridGraph::<(), (), Square8>::new(5, 3).unwrap();
    assert_eq!(g.tile_count(), 15);
    assert_eq!(g.node_count(), 15);
}

#[test]
fn acceptance_t44() {
    assert_eq!(
        GridGraph::<(), (), Square4>::new(5, 3)
            .unwrap()
            .border_count(),
        38
    );
    assert_eq!(
        GridGraph::<(), (), Square8>::new(1, 1)
            .unwrap()
            .border_count(),
        4
    );
    assert_eq!(
        GridGraph::<(), (), Hex6>::new(5, 3).unwrap().border_count(),
        60
    );
    assert_eq!(
        GridGraph::<(), (), Hex6>::new(1, 1).unwrap().border_count(),
        6
    );
}

#[test]
fn acceptance_t45() {
    assert_eq!(
        GridGraph::<(), (), Square4>::new(5, 3)
            .unwrap()
            .link_count(),
        44
    );
    assert_eq!(
        GridGraph::<(), (), Square8>::new(5, 3)
            .unwrap()
            .link_count(),
        76
    );
    assert_eq!(
        GridGraph::<(), (), Hex6>::new(5, 3).unwrap().link_count(),
        60
    );
    assert_eq!(
        GridGraph::<(), (), Hex6>::new(1, 1).unwrap().link_count(),
        0
    );
}

#[test]
fn acceptance_t46() {
    assert_eq!(
        GridGraph::<(), (), Square4>::new(5, 3)
            .unwrap()
            .node_bound(),
        24
    );
    assert_eq!(
        GridGraph::<(), (), Square4>::new(1, 1)
            .unwrap()
            .node_bound(),
        4
    );
}

#[test]
fn acceptance_t63() {
    let g = GridGraph::<(), (), Square4>::new(5, 3).unwrap();
    assert_eq!(g.to_index(GridCoord { a: 4, b: 2 }), 20);
    assert_eq!(g.to_index(GridCoord { a: 1, b: 1 }), 3);
    assert!(std::panic::catch_unwind(|| g.to_index(GridCoord { a: 5, b: 0 })).is_err());
}

#[test]
fn acceptance_t64() {
    let g = GridGraph::<(), (), Square4>::new(5, 3).unwrap();
    assert_eq!(g.node_at_index(20), Some(GridCoord { a: 4, b: 2 }));
    assert_eq!(g.node_at_index(21), None);
    assert_eq!(g.node_at_index(24), None);
    assert_eq!(g.node_at_index(usize::MAX), None);
}

#[test]
fn acceptance_t65() {
    let g = GridGraph::<(), (), Square4>::new(5, 3).unwrap();
    assert_eq!(g.to_dense(GridCoord { a: 4, b: 2 }), 14.into());
    assert_eq!(g.to_dense(GridCoord { a: 4, b: 1 }), 9.into());
    assert_eq!(g.to_dense(GridCoord { a: -1, b: 0 }), None);
}

#[test]
fn acceptance_t66() {
    let g = GridGraph::<(), (), Hex6>::new(5, 3).unwrap();
    assert_eq!(g.node_at_dense(14), Some(GridCoord { a: 4, b: 2 }));
    assert_eq!(g.node_at_dense(9), Some(GridCoord { a: 4, b: 1 }));
    assert_eq!(g.node_at_dense(15), None);
    assert_eq!(g.node_at_dense(usize::MAX), None);
    for i in 0..15 {
        assert_eq!(g.to_dense(g.node_at_dense(i).unwrap()), Some(i));
    }
}

#[test]
fn acceptance_t73() {
    let g = GridGraph::<_, (), Square4>::from_fn(
        5,
        3,
        |c| c.map(|c| c.a + 10 * c.b).unwrap_or(-99),
        |_| (),
    )
    .unwrap();
    assert_eq!(g.tile(GridCoord { a: 4, b: 2 }), Some(&24));
    assert_eq!(g.tile(GridCoord { a: 5, b: 0 }), None);
    assert_eq!(
        g.tile(GridCoord {
            a: i32::MAX,
            b: i32::MIN
        }),
        None
    );
}

#[test]
fn acceptance_t74() {
    let mut g = GridGraph::<i32, (), Hex6>::new(3, 2).unwrap();
    *g.tile_mut(GridCoord { a: 2, b: 1 }).unwrap() = 99;
    assert_eq!(g.tile(GridCoord { a: 2, b: 1 }), Some(&99));
    assert!(g.tile_mut(GridCoord { a: 3, b: 1 }).is_none());
}

#[test]
fn acceptance_t60() {
    let g = GridGraph::<_, (), Square8>::from_fn(1, 1, |_| 42, |_| ()).unwrap();
    let n = g.node(GridCoord { a: 0, b: 0 }).unwrap();
    assert_eq!(n.id(), GridCoord { a: 0, b: 0 });
    assert_eq!(*n.weight(), 42);
    assert!(g.node(GridCoord { a: 1, b: 0 }).is_none());
}

#[test]
fn acceptance_t61() {
    let mut g = GridGraph::<i32, (), Square4>::new(1, 1).unwrap();
    *g.node_mut(GridCoord { a: 0, b: 0 }).unwrap().weight_mut() = 42;
    assert_eq!(g.tile(GridCoord { a: 0, b: 0 }), Some(&42));
    assert!(g.node_mut(GridCoord { a: 1, b: 0 }).is_none());
}

#[test]
fn acceptance_t75() {
    let g = GridGraph::<(), (), Square8>::new(2, 2).unwrap();
    assert_eq!(
        g.neighbor(GridCoord { a: 0, b: 0 }, SquareDir8::DownRight),
        Some(GridCoord { a: 1, b: 1 })
    );
    assert_eq!(
        g.neighbor(GridCoord { a: 0, b: 0 }, SquareDir8::UpLeft),
        None
    );
    assert_eq!(
        g.neighbor(GridCoord { a: i32::MAX, b: 0 }, SquareDir8::Right),
        None
    );
    let h = GridGraph::<(), (), Hex6>::new(2, 2).unwrap();
    assert_eq!(
        h.neighbor(GridCoord { a: 0, b: 1 }, HexDir6::QPositiveRNegative),
        Some(GridCoord { a: 1, b: 0 })
    );
}

fn check_border_mapping<T: GridTopology>() {
    use std::collections::HashMap;
    for (w, h) in [
        (1, 1),
        (1, 4),
        (4, 1),
        (2, 2),
        (3, 2),
        (2, 3),
        (5, 3),
        (4, 4),
    ] {
        let mut expected = HashMap::new();
        let mut serial = 0;
        let g = GridGraph::<(), _, T>::from_fn(
            w,
            h,
            |_| (),
            |id| {
                let value = serial;
                serial += 1;
                if let Some(id) = id {
                    assert!(expected.insert(id, value).is_none());
                }
                value
            },
        )
        .unwrap();
        let mut seen = std::collections::HashSet::new();
        for b in 0..h as i32 {
            for a in 0..w as i32 {
                let c = GridCoord { a, b };
                for &d in T::directions() {
                    let value = g.border(c, d);
                    if !T::has_border(d) {
                        assert!(value.is_none());
                        continue;
                    }
                    let (da, db) = T::offset(d);
                    let other = GridCoord {
                        a: a + da,
                        b: b + db,
                    };
                    let id = if (a, b) < (other.a, other.b) {
                        BorderId {
                            first: c,
                            second: other,
                        }
                    } else {
                        BorderId {
                            first: other,
                            second: c,
                        }
                    };
                    assert_eq!(value, expected.get(&id));
                    seen.insert(id);
                }
            }
        }
        assert_eq!(seen.len(), expected.len());
        assert_eq!(seen.len(), g.border_count());
        assert!(g
            .border(GridCoord { a: -1, b: 0 }, T::directions()[0])
            .is_none());
    }
}
#[test]
fn acceptance_t76() {
    check_border_mapping::<Square4>();
    check_border_mapping::<Square8>();
    check_border_mapping::<Hex6>();
}

#[test]
fn acceptance_t77() {
    let c = GridCoord { a: 0, b: 0 };
    let mut g = GridGraph::<(), i32, Square4>::new(3, 2).unwrap();
    *g.border_mut(c, SquareDir4::Right).unwrap() = 42;
    assert_eq!(
        g.border(GridCoord { a: 1, b: 0 }, SquareDir4::Left),
        Some(&42)
    );
    *g.border_mut(c, SquareDir4::Up).unwrap() = 9;
    assert_eq!(g.border(c, SquareDir4::Up), Some(&9));
    let mut h = GridGraph::<(), i32, Hex6>::new(2, 2).unwrap();
    *h.border_mut(c, HexDir6::RPositive).unwrap() = 99;
    assert_eq!(
        h.border(GridCoord { a: 0, b: 1 }, HexDir6::RNegative),
        Some(&99)
    );
}

#[test]
fn acceptance_t56() {
    let c = GridCoord { a: 0, b: 0 };
    let g = GridGraph::<(), i32, Square4>::from_fn(1, 1, |_| (), |_| 42).unwrap();
    let id = BorderId {
        first: GridCoord { a: -1, b: 0 },
        second: c,
    };
    assert_eq!(g.border_by_id(id), Some(&42));
    assert_eq!(
        g.border_by_id(BorderId {
            first: c,
            second: id.first
        }),
        None
    );
    assert_eq!(
        g.border_by_id(BorderId {
            first: c,
            second: GridCoord { a: 1, b: 1 }
        }),
        None
    );
    assert_eq!(
        g.border_by_id(BorderId {
            first: c,
            second: c
        }),
        None
    );
}

#[test]
fn acceptance_t57() {
    let c = GridCoord { a: 0, b: 0 };
    let mut g = GridGraph::<(), i32, Hex6>::new(1, 1).unwrap();
    let id = BorderId {
        first: GridCoord { a: -1, b: 1 },
        second: c,
    };
    *g.border_by_id_mut(id).unwrap() = 42;
    assert_eq!(g.border(c, HexDir6::QNegativeRPositive), Some(&42));
    assert!(g
        .border_by_id_mut(BorderId {
            first: c,
            second: id.first
        })
        .is_none());
}

#[test]
fn acceptance_t58() {
    let c = GridCoord { a: 0, b: 0 };
    let g =
        GridGraph::<(), i32, Square4, Bidirectional>::from_fn(2, 1, |_| (), |_| [10, 20]).unwrap();
    assert_eq!(g.outgoing_border(c, SquareDir4::Right), Some(&10));
    assert_eq!(
        g.outgoing_border(GridCoord { a: 1, b: 0 }, SquareDir4::Left),
        Some(&20)
    );
    assert_eq!(g.outgoing_border(c, SquareDir4::Up), Some(&20));
}

#[test]
fn acceptance_t59() {
    let c = GridCoord { a: 0, b: 0 };
    let mut g = GridGraph::<(), i32, Hex6, Bidirectional>::new(2, 2).unwrap();
    *g.outgoing_border_mut(c, HexDir6::RPositive).unwrap() = 42;
    assert_eq!(g.border(c, HexDir6::RPositive), Some(&[42, 0]));
    *g.outgoing_border_mut(GridCoord { a: 0, b: 1 }, HexDir6::RNegative)
        .unwrap() = 99;
    assert_eq!(g.border(c, HexDir6::RPositive), Some(&[42, 99]));
}

#[test]
fn acceptance_t62() {
    let c = GridCoord { a: 0, b: 0 };
    let g = GridGraph::<(), (), Square8>::new(2, 2).unwrap();
    assert_eq!(
        g.endpoints(GridLink {
            source: c,
            direction: SquareDir8::DownRight
        }),
        Some((c, GridCoord { a: 1, b: 1 }))
    );
    assert_eq!(
        g.endpoints(GridLink {
            source: c,
            direction: SquareDir8::Up
        }),
        None
    );
}

#[test]
fn acceptance_t27() {
    let c = GridCoord { a: 0, b: 0 };
    let mut g = GridGraph::<(), i32, Square8>::new(2, 2).unwrap();
    let diagonal = GridLink {
        source: c,
        direction: SquareDir8::DownRight,
    };
    assert!(g
        .edge_optional_mut(diagonal)
        .unwrap()
        .weight_mut()
        .is_none());
    let straight = GridLink {
        source: c,
        direction: SquareDir8::Right,
    };
    *g.edge_optional_mut(straight).unwrap().weight_mut().unwrap() = 42;
    assert_eq!(g.border(c, SquareDir8::Right), Some(&42));
    assert!(g
        .edge_optional_mut(GridLink {
            source: c,
            direction: SquareDir8::Up
        })
        .is_none());
}

#[test]
fn acceptance_t31() {
    let c = GridCoord { a: 0, b: 0 };
    let mut g = GridGraph::<(), i32, Square4>::new(2, 1).unwrap();
    let id = GridLink {
        source: c,
        direction: SquareDir4::Right,
    };
    let mut edge = g.edge_mut(id).unwrap();
    assert_eq!(edge.id(), id);
    *edge.weight_mut() = 42;
    assert_eq!(g.border(c, SquareDir4::Right), Some(&42));
    assert!(g
        .edge_mut(GridLink {
            source: c,
            direction: SquareDir4::Up
        })
        .is_none());
}

#[test]
fn acceptance_t47() {
    let g = GridGraph::<(), (), Square4>::new(3, 1).unwrap();
    assert_eq!(
        g.tiles().collect::<Vec<_>>(),
        vec![
            GridCoord { a: 0, b: 0 },
            GridCoord { a: 1, b: 0 },
            GridCoord { a: 2, b: 0 }
        ]
    );
}

#[test]
fn acceptance_t48() {
    let mut ids = Vec::new();
    let g = GridGraph::<(), (), Square4>::from_fn(
        3,
        2,
        |_| (),
        |id| {
            if let Some(id) = id {
                ids.push(id);
            }
            ()
        },
    )
    .unwrap();
    assert_eq!(g.borders().collect::<Vec<_>>(), ids);
}

#[test]
fn acceptance_t49() {
    let g = GridGraph::<(), (), Square8>::new(2, 1).unwrap();
    assert_eq!(
        g.links().collect::<Vec<_>>(),
        vec![
            GridLink {
                source: GridCoord { a: 0, b: 0 },
                direction: SquareDir8::Right
            },
            GridLink {
                source: GridCoord { a: 1, b: 0 },
                direction: SquareDir8::Left
            }
        ]
    );
}

#[test]
fn acceptance_t50() {
    let g = GridGraph::<(), (), Hex6>::new(3, 2).unwrap();
    assert_eq!(
        g.node_ids().collect::<Vec<_>>(),
        g.tiles().collect::<Vec<_>>()
    );
}

#[test]
fn acceptance_t51() {
    let g = GridGraph::<(), (), Hex6>::new(3, 2).unwrap();
    assert_eq!(
        g.edge_ids().collect::<Vec<_>>(),
        g.links().collect::<Vec<_>>()
    );
}

#[test]
fn acceptance_t52() {
    let g = GridGraph::<(), (), Square4>::new(2, 2).unwrap();
    assert_eq!(
        g.out_neighbors(GridCoord { a: 0, b: 0 })
            .collect::<Vec<_>>(),
        vec![GridCoord { a: 1, b: 0 }, GridCoord { a: 0, b: 1 }]
    );
    assert_eq!(g.out_neighbors(GridCoord { a: -1, b: 0 }).count(), 0);
}

#[test]
fn acceptance_t53() {
    let g = GridGraph::<(), (), Square4>::new(2, 2).unwrap();
    assert_eq!(
        g.in_neighbors(GridCoord { a: 0, b: 0 }).collect::<Vec<_>>(),
        vec![GridCoord { a: 1, b: 0 }, GridCoord { a: 0, b: 1 }]
    );
    assert_eq!(g.in_neighbors(GridCoord { a: 2, b: 0 }).count(), 0);
}

#[test]
fn acceptance_t54() {
    let g = GridGraph::<(), (), Square4>::new(2, 2).unwrap();
    let c = GridCoord { a: 0, b: 0 };
    assert_eq!(
        g.out_edges(c).collect::<Vec<_>>(),
        vec![
            GridLink {
                source: c,
                direction: SquareDir4::Right
            },
            GridLink {
                source: c,
                direction: SquareDir4::Down
            }
        ]
    );
    assert_eq!(g.out_edges(GridCoord { a: -1, b: 0 }).count(), 0);
}

#[test]
fn acceptance_t55() {
    let g = GridGraph::<(), (), Square4>::new(2, 2).unwrap();
    assert_eq!(
        g.in_edges(GridCoord { a: 0, b: 0 }).collect::<Vec<_>>(),
        vec![
            GridLink {
                source: GridCoord { a: 1, b: 0 },
                direction: SquareDir4::Left
            },
            GridLink {
                source: GridCoord { a: 0, b: 1 },
                direction: SquareDir4::Up
            }
        ]
    );
    assert_eq!(g.in_edges(GridCoord { a: -1, b: 0 }).count(), 0);
}

#[test]
fn acceptance_t26() {
    let g = GridGraph::<(), i32, Square8>::new(2, 2).unwrap();
    let c = GridCoord { a: 0, b: 0 };
    let id = GridLink {
        source: c,
        direction: SquareDir8::DownRight,
    };
    let e = g.edge_optional(id).unwrap();
    assert_eq!(e.id(), id);
    assert_eq!(e.source(), c);
    assert_eq!(e.target(), GridCoord { a: 1, b: 1 });
    assert!(e.weight().is_none());
    assert_eq!(
        g.edge_optional(GridLink {
            source: c,
            direction: SquareDir8::Right
        })
        .unwrap()
        .weight(),
        Some(&0)
    );
    assert!(g
        .edge_optional(GridLink {
            source: c,
            direction: SquareDir8::Up
        })
        .is_none());
}

#[test]
fn acceptance_t30() {
    let g = GridGraph::<(), i32, Hex6, Bidirectional>::from_fn(2, 1, |_| (), |_| [10, 20]).unwrap();
    let c = GridCoord { a: 0, b: 0 };
    let e = g
        .edge(GridLink {
            source: c,
            direction: HexDir6::QPositive,
        })
        .unwrap();
    assert_eq!(e.source(), c);
    assert_eq!(e.target(), GridCoord { a: 1, b: 0 });
    assert_eq!(*e.weight(), 10);
    assert_eq!(
        *g.edge(GridLink {
            source: GridCoord { a: 1, b: 0 },
            direction: HexDir6::QNegative
        })
        .unwrap()
        .weight(),
        20
    );
    assert!(g
        .edge(GridLink {
            source: c,
            direction: HexDir6::RNegative
        })
        .is_none());
}

#[test]
fn acceptance_t67() {
    let g = GridGraph::<(), (), Hex6>::new(1, 1).unwrap();
    let mut a = g.visit_map();
    let b = g.visit_map();
    assert!(a.insert(GridCoord { a: 0, b: 0 }));
    assert!(b.is_empty());
}

#[test]
fn acceptance_t68() {
    let g = GridGraph::<(), (), Square4>::new(1, 1).unwrap();
    g.version();
}

#[test]
fn acceptance_t69() {
    let g = GridGraph::<(), (), Square8>::new(1, 1).unwrap();
    assert!(std::ptr::eq(g.snapshot().unwrap(), &g));
    assert!(!<GridGraph<(), (), Square8> as GraphSnapshot>::DATA_STABLE);
}

#[test]
fn acceptance_t28() {
    let g = GridGraph::<(), i32, Square8>::new(2, 2).unwrap();
    let calls = std::cell::Cell::new(0);
    let q = |e: Option<&i32>| {
        calls.set(calls.get() + 1);
        e.is_none()
    };
    let it = g.search_edges(&q).unwrap();
    assert_eq!(calls.get(), 0);
    assert_eq!(it.count(), 4);
    assert_eq!(calls.get(), 12);
    assert_eq!(
        g.search_edges(&|e: Option<&i32>| e.is_some())
            .unwrap()
            .count(),
        8
    );
}

#[test]
fn acceptance_t32() {
    let g = GridGraph::<(), i32, Square4>::from_fn(2, 1, |_| (), |_| 42).unwrap();
    let calls = std::cell::Cell::new(0);
    let q = |e: &i32| {
        calls.set(calls.get() + 1);
        *e == 42
    };
    let it = g.search_edges(&q).unwrap();
    assert_eq!(calls.get(), 0);
    assert_eq!(it.count(), 2);
    assert_eq!(calls.get(), 2);
    let h = GridGraph::<(), i32, Hex6, Bidirectional>::from_fn(2, 1, |_| (), |_| [10, 20]).unwrap();
    assert_eq!(
        h.search_edges(&|e: &i32| *e == 20)
            .unwrap()
            .collect::<Vec<_>>(),
        vec![GridLink {
            source: GridCoord { a: 1, b: 0 },
            direction: HexDir6::QNegative
        }]
    );
}

#[test]
fn acceptance_t70() {
    let mut g =
        GridGraph::<i32, (), Square4>::from_fn(3, 2, |c| c.map_or(-1, |c| c.a), |_| ()).unwrap();
    let calls = std::cell::Cell::new(0);
    let q = |n: &i32| {
        calls.set(calls.get() + 1);
        *n == 2
    };
    let it = g.search_tiles(&q);
    assert_eq!(calls.get(), 0);
    assert_eq!(it.count(), 2);
    assert_eq!(calls.get(), 6);
    *g.tile_mut(GridCoord { a: 0, b: 0 }).unwrap() = 2;
    assert_eq!(g.search_tiles(&|n: &i32| *n == 2).count(), 3);
}

#[test]
fn acceptance_t71() {
    let mut g = GridGraph::<(), i32, Square4, Bidirectional>::new(1, 1).unwrap();
    let c = GridCoord { a: 0, b: 0 };
    *g.border_mut(c, SquareDir4::Up).unwrap() = [10, 20];
    assert_eq!(
        g.search_borders(&|e: &[i32; 2]| *e == [10, 20])
            .collect::<Vec<_>>(),
        vec![BorderId {
            first: GridCoord { a: 0, b: -1 },
            second: c
        }]
    );
    assert_eq!(g.search_borders(&|_: &[i32; 2]| true).count(), 4);
}

#[test]
fn acceptance_t72() {
    let g = GridGraph::<i32, (), Hex6>::from_fn(3, 2, |c| c.map_or(-1, |c| c.a), |_| ()).unwrap();
    assert_eq!(
        g.search_nodes(&|n: &i32| *n == 2)
            .unwrap()
            .collect::<Vec<_>>(),
        vec![GridCoord { a: 2, b: 0 }, GridCoord { a: 2, b: 1 }]
    );
    assert_eq!(g.search_nodes(&|_: &i32| false).unwrap().count(), 0);
}

fn topology_mode_matrix<T: GridTopology, M: EdgeMode>()
where
    M::Value<i32>: Default,
    T::Direction: std::fmt::Debug,
{
    use std::collections::HashSet;
    for w in 1..=7 {
        for h in 1..=6 {
            let mut initialized = Vec::new();
            let mut g = GridGraph::<_, i32, T, M>::from_fn(
                w,
                h,
                |c| c.map_or(-1, |c| c.a + 10 * c.b),
                |id| {
                    if let Some(id) = id {
                        initialized.push(id);
                    }
                    Default::default()
                },
            )
            .unwrap();
            let coords = g.tiles().collect::<Vec<_>>();
            let borders = g.borders().collect::<Vec<_>>();
            let links = g.links().collect::<Vec<_>>();
            assert_eq!(coords.len(), w * h);
            assert_eq!(coords.iter().collect::<HashSet<_>>().len(), w * h);
            assert_eq!(borders, initialized);
            assert_eq!(borders.len(), g.border_count());
            assert_eq!(borders.iter().collect::<HashSet<_>>().len(), borders.len());
            assert_eq!(links.len(), g.link_count());
            assert_eq!(links.iter().collect::<HashSet<_>>().len(), links.len());
            let mut expected = Vec::new();
            for (dense, &c) in coords.iter().enumerate() {
                assert_eq!(g.to_dense(c), Some(dense));
                assert_eq!(g.node_at_dense(dense), Some(c));
                assert_eq!(g.node_at_index(g.to_index(c)), Some(c));
                assert_eq!(g.tile(c), Some(&(c.a + 10 * c.b)));
                let mut neighbors = Vec::new();
                let mut outgoing = Vec::new();
                let mut incoming = Vec::new();
                for &d in T::directions() {
                    let (da, db) = T::offset(d);
                    let target = GridCoord {
                        a: c.a + da,
                        b: c.b + db,
                    };
                    let inside = target.a >= 0
                        && target.b >= 0
                        && (target.a as usize) < w
                        && (target.b as usize) < h;
                    assert_eq!(g.neighbor(c, d), inside.then_some(target));
                    if inside {
                        let id = GridLink {
                            source: c,
                            direction: d,
                        };
                        expected.push(id);
                        outgoing.push(id);
                        neighbors.push(target);
                        incoming.push(GridLink {
                            source: target,
                            direction: T::opposite(d),
                        });
                        let e = g.edge_optional(id).unwrap();
                        assert_eq!(e.source(), c);
                        assert_eq!(e.target(), target);
                        assert_eq!(e.weight().is_some(), T::has_border(d));
                        let borrowed = &g;
                        let forwarded = borrowed.edge_optional(id).unwrap();
                        assert_eq!(forwarded.id(), id);
                    }
                    assert_eq!(g.border(c, d).is_some(), T::has_border(d));
                }
                assert_eq!(g.out_neighbors(c).collect::<Vec<_>>(), neighbors);
                assert_eq!(g.in_neighbors(c).collect::<Vec<_>>(), neighbors);
                assert_eq!(g.out_edges(c).collect::<Vec<_>>(), outgoing);
                assert_eq!(g.in_edges(c).collect::<Vec<_>>(), incoming);
            }
            assert_eq!(links, expected);
            for index in 0..g.node_bound() {
                if let Some(c) = g.node_at_index(index) {
                    assert_eq!(g.to_index(c), index);
                }
            }
            assert_eq!(g.node_at_dense(w * h), None);
            for id in borders {
                assert!(g.border_by_id(id).is_some());
                let reversed = BorderId {
                    first: id.second,
                    second: id.first,
                };
                assert!(g.border_by_id(reversed).is_none());
                assert!(g.border_by_id_mut(id).is_some());
            }
            for id in links {
                let has = T::has_border(id.direction);
                let mut e = g.edge_optional_mut(id).unwrap();
                assert_eq!(e.weight_mut().is_some(), has);
            }
        }
    }
}

#[test]
fn six_topology_mode_combinations_match_public_contract() {
    topology_mode_matrix::<Square4, Shared>();
    topology_mode_matrix::<Square4, Bidirectional>();
    topology_mode_matrix::<Square8, Shared>();
    topology_mode_matrix::<Square8, Bidirectional>();
    topology_mode_matrix::<Hex6, Shared>();
    topology_mode_matrix::<Hex6, Bidirectional>();
}

#[test]
fn ordinary_graph_capabilities_and_shared_reverse_identity() {
    fn read_graph<G: ReadGraph>(_: &G) {}
    // ANCHOR: grid_shared
    let mut g = GridGraph::<(), i32, Square4>::new(2, 1).unwrap();
    read_graph(&g);
    let forward = GridLink {
        source: GridCoord { a: 0, b: 0 },
        direction: SquareDir4::Right,
    };
    let reverse = GridLink {
        source: GridCoord { a: 1, b: 0 },
        direction: SquareDir4::Left,
    };
    *g.edge_mut(forward).unwrap().weight_mut() = 42;
    assert_eq!(*g.edge(reverse).unwrap().weight(), 42);
    assert_eq!(
        g.search_edges(&|e: &i32| *e == 42)
            .unwrap()
            .collect::<Vec<_>>(),
        vec![forward, reverse]
    );
    // ANCHOR_END: grid_shared
    let h = GridGraph::<(), i32, Hex6, Bidirectional>::new(2, 2).unwrap();
    read_graph(&h);
}

#[test]
fn topology_block_initialization_releases_partial_values() {
    use std::{cell::Cell, rc::Rc};
    struct Tracked(Rc<Cell<usize>>);
    impl Drop for Tracked {
        fn drop(&mut self) {
            self.0.set(self.0.get() + 1);
        }
    }
    fn check<T: GridTopology>() {
        for stop in 0..T::EDGE_SLOTS {
            let dropped = Rc::new(Cell::new(0));
            let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                T::block_from_fn(|i| {
                    if i == stop {
                        panic!("block");
                    }
                    Tracked(dropped.clone())
                })
            }));
            assert!(result.is_err());
            assert_eq!(dropped.get(), stop);
        }
    }
    check::<Square4>();
    check::<Square8>();
    check::<Hex6>();
}

#[test]
fn guide_grid_keeps_directional_costs_and_weightless_diagonals() {
    // ANCHOR: grid_costs
    use graph_core::{OptionalEdgeAccess, OptionalEdgeRef};
    let mut map = GridGraph::<&str, u32, Square8, Bidirectional>::new(2, 2).unwrap();
    let west = GridCoord { a: 0, b: 0 };
    let east = GridCoord { a: 1, b: 0 };
    *map.tile_mut(west).unwrap() = "草地";
    *map.outgoing_border_mut(west, SquareDir8::Right).unwrap() = 3;
    *map.outgoing_border_mut(east, SquareDir8::Left).unwrap() = 8;
    assert_eq!(map.neighbor(west, SquareDir8::Right), Some(east));
    assert_eq!(map.outgoing_border(east, SquareDir8::Left), Some(&8));
    assert_eq!(
        map.search_tiles(&|name: &&str| *name == "草地")
            .collect::<Vec<_>>(),
        [west]
    );

    let diagonal = GridLink {
        source: west,
        direction: SquareDir8::DownRight,
    };
    assert!(map.edge_optional(diagonal).unwrap().weight().is_none());
    assert_eq!(map.neighbor(west, SquareDir8::Left), None);
    // ANCHOR_END: grid_costs
}

#[test]
fn searches_propagate_predicate_panics_lazily() {
    let g = GridGraph::<i32, i32, Square8>::new(2, 2).unwrap();
    let query = |_: &i32| -> bool { panic!("query") };
    let mut it = g.search_tiles(&query);
    assert!(std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| it.next())).is_err());
    let q = |_: Option<&i32>| -> bool { panic!("edge query") };
    let mut it = g.search_edges(&q).unwrap();
    assert!(std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| it.next())).is_err());
}
