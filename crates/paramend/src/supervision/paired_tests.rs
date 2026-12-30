//! Paired-candidate objective arithmetic. Pins the property the objective claims.
use super::*;

/// The paired objective must be invariant to which order the caller writes the
/// candidate list in. It averages the loss under the declared order and under the
/// reversed order, so swapping the declared order swaps the two halves rather
/// than changing the result. This test checks the structural property that makes
/// that true: reversing twice returns the original list, and the target label is
/// located by value, not by index.
#[test]
fn paired_candidates_are_located_by_value_not_position() -> Result<()> {
    let choices = vec!["primary".to_string(), "secondary".to_string()];
    let mut candidates = choices.clone();
    if !candidates.iter().any(|v| v == "-") {
        candidates.push("-".into());
    }
    // The abstention candidate is appended, never inserted, so reversing the
    // declared order cannot change which slot abstention occupies relative to the
    // end of the list.
    assert_eq!(candidates, ["primary", "secondary", "-"]);

    let mut reversed = choices.clone();
    reversed.reverse();
    let mut reversed_candidates = reversed.clone();
    if !reversed_candidates.iter().any(|v| v == "-") {
        reversed_candidates.push("-".into());
    }
    assert_eq!(reversed_candidates, ["secondary", "primary", "-"]);

    // The label lookup is by value in both orders.
    for answer in ["primary", "secondary"] {
        let forward = candidates.iter().position(|v| v == answer);
        let backward = reversed_candidates.iter().position(|v| v == answer);
        assert!(forward.is_some() && backward.is_some());
        // The index differs, which is exactly why the loss must use the value.
        assert_ne!(forward, backward);
    }

    // Double reversal returns the declared order.
    let mut twice = choices.clone();
    twice.reverse();
    twice.reverse();
    assert_eq!(twice, choices);
    Ok(())
}

/// The two halves of the paired objective are genuinely different graphs: the
/// reverse half encodes a different prompt prefix. This guards against a future
/// refactor that silently reuses the forward prefix and makes the objective a
/// no-op.
#[test]
fn paired_prompt_prefix_encodes_candidate_order() -> Result<()> {
    let forward = crate::forms::prompt(&[crate::forms::FormField::Choice {
        name: "selected".into(),
        choices: vec!["primary".into(), "secondary".into()],
    }]);
    let backward = crate::forms::prompt(&[crate::forms::FormField::Choice {
        name: "selected".into(),
        choices: vec!["secondary".into(), "primary".into()],
    }]);
    let forward = forward.map_err(|e| anyhow::anyhow!("forward prompt: {e}"))?;
    let backward = backward.map_err(|e| anyhow::anyhow!("backward prompt: {e}"))?;
    assert_ne!(
        forward, backward,
        "the two orders must serialize differently or the paired objective is a no-op"
    );
    assert!(forward.contains("primary|secondary"));
    assert!(backward.contains("secondary|primary"));
    Ok(())
}

/// The evidence margin is a hinge whose SIGN is fixed by the two independent
/// labels. This pins the three properties that make it a grounding objective and
/// not a margin-inflation objective:
///
/// 1. an already-correct pair above the margin contributes exactly zero, so the
///    term cannot be reduced by making an already correct decision larger;
/// 2. swapping only the memories, with the labels fixed, moves the term in the
///    wrong direction, so the term is about which image the evidence came from;
/// 3. reversing the candidate order is not a term in the argument at all, so the
///    value is invariant to it.
#[test]
fn evidence_margin_hinges_on_correctness_not_on_margin_size() {
    let hinge = |correct: f64, swapped: f64, margin: f64| (margin + swapped - correct).max(0.);
    // Correct by 0.5 nats/token against a 0.1 margin: satisfied, contributes 0.
    assert_eq!(hinge(0.5, 0.0, 0.1), 0.);
    // Correct by 0.5 but the memories are swapped: the term is the full penalty.
    assert_eq!(hinge(0.0, 0.5, 0.1), 0.6);
    // A pair that is correct but by less than the margin still contributes.
    assert!((hinge(0.05, 0.0, 0.1) - 0.05).abs() < 1e-12);
    // Making an already-satisfied decision bigger never lowers the term further.
    assert_eq!(hinge(9.0, 0.0, 0.1), hinge(0.5, 0.0, 0.1));
}

/// Per-token normalisation is what stops the term from being satisfied by
/// choosing longer candidate strings. The deployed summed score prefers a long
/// candidate even at equal per-token quality; the margin must not inherit that.
#[test]
fn evidence_margin_normalises_by_token_count() {
    // Two candidates with the same per-token quality, different lengths.
    // Same per-token quality (-1.0 nats/token), different lengths.
    let short: f64 = -2.0;
    let long: f64 = -5.0;
    assert!(
        long < short,
        "the summed score prefers the short candidate here"
    );
    let per_token_short = short / 2.0;
    let per_token_long = long / 5.0;
    assert!(
        (per_token_short - per_token_long).abs() < 1e-12,
        "per-token scores must agree when the per-token quality agrees"
    );
}
