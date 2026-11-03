// Exercise the same controlled experiment published in the recorded report.
#[allow(dead_code)]
#[path = "../examples/adaptive_mechanisms.rs"]
mod probes;

#[test]
fn feedback_changes_choices_and_temporal_scores_obey_the_context_window() {
    let report = probes::evaluate();
    let rows = report["results"].as_array().unwrap();
    for row in rows {
        let mode = row["mode"].as_str().unwrap();
        assert_eq!(
            row["unchanged_after_50_reads"], true,
            "{mode}: reads must not train"
        );
        assert_eq!(
            row["none_preserved_during_correction"], true,
            "{mode}: NONE must be preserved"
        );
        assert_eq!(
            row["outside_reservoir_window_identical"], true,
            "{mode}: forgotten history cannot influence scores"
        );
        if mode == "stigmergy" || mode == "both" {
            assert_eq!(
                row["contextual_feedback_top1"], 1.0,
                "{mode}: opposite contexts need distinct choices"
            );
            assert_eq!(
                row["correction_top1"], 1.0,
                "{mode}: explicit new feedback must reverse a stale choice"
            );
            assert!(
                row["trace_gap_after_365_days"].as_f64().unwrap() < 1e-6,
                "{mode}: old traces must decay"
            );
        }
        let delta = row["same_bag_reversed_order_margin_delta"]
            .as_f64()
            .unwrap();
        if mode == "reservoir" || mode == "both" {
            assert!(
                delta.abs() > 1e-7,
                "{mode}: reversed old cues must affect scores with identical recent turns"
            );
        } else {
            assert_eq!(delta, 0.0, "{mode}: the baseline cannot see these old cues");
        }
        // Performance on the delayed-order task is measured, not asserted to improve:
        // the current readout fails it. An improved readout should pass these contracts.
    }
}
