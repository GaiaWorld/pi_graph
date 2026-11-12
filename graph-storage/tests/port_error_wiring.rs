//! 设计期只验证报告类型接线，不调用端口图行为桩。

fn preserve_backend_error<E>(error: E) -> pi_result::TypedResult<(), graph_storage::PortGraphError>
where
    E: std::error::Error + Send + Sync + 'static,
{
    Err(pi_result::error_stack::Report::new(error)
        .change_context(graph_storage::PortGraphError::StorageFailure))
}

#[test]
fn typed_report_preserves_original_backend_error() {
    let error = preserve_backend_error(graph_storage::GraphError::VersionExhausted).unwrap_err();
    assert_eq!(
        error.current_context(),
        &graph_storage::PortGraphError::StorageFailure
    );
    assert!(matches!(
        error.downcast_ref::<graph_storage::GraphError>(),
        Some(graph_storage::GraphError::VersionExhausted)
    ));
}
