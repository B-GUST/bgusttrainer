use bgusttrainer::qlora_manual_autograd::{QLoraAdapter, run_qlora_step};

#[test]
fn test_qlora_manual_autograd_step() {
    let mut adapter = QLoraAdapter::new(4, 4, 2, 16.0);

    let input = vec![
        vec![1.0, 0.5, 0.2, 0.1],
        vec![0.2, 0.8, 0.1, 0.4],
    ];

    let base_weight = vec![
        vec![0.1, 0.2, 0.3, 0.4],
        vec![0.4, 0.3, 0.2, 0.1],
        vec![0.2, 0.2, 0.2, 0.2],
        vec![0.1, 0.1, 0.1, 0.1],
    ];

    let target = vec![
        vec![0.5, 0.5, 0.5, 0.5],
        vec![0.8, 0.8, 0.8, 0.8],
    ];

    let (loss, duration_ms) = run_qlora_step(&input, &base_weight, &target, &mut adapter, 0.05)
        .expect("QLoRA step must succeed");

    assert!(loss > 0.0);
    assert!(duration_ms < 1000);
}
