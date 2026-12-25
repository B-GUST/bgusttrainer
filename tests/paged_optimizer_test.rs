use bgusttrainer::paged_optimizer::PagedOptimizerStore;

#[test]
fn test_paged_optimizer_adamw_step() {
    let optimizer = PagedOptimizerStore::new(0.9, 0.999, 1e-8);
    let mut params = vec![1.0, 2.0, 3.0, 4.0];
    let grads = vec![0.1, 0.2, 0.3, 0.4];

    let duration_ms = optimizer
        .paged_adamw_step("layer_0", &mut params, &grads, 0.01, 0.01)
        .expect("Paged AdamW step must succeed");

    assert_eq!(optimizer.active_paged_params(), 1);
    assert!(duration_ms < 1000);
    assert!(params[0] < 1.0);
}
