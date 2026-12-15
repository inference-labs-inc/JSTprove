// Hint function for the ONNX `Log` operator.
//
// # ZK design
// The circuit defines `log(x)` as the smallest `y` with `E(y) >= x`, where
// `E` is the decomposed exp lookup that the circuit evaluates. The circuit
// enforces `E(y - 1) < x <= E(y)`. This hint finds that `y` with the same
// integer arithmetic.

use expander_compiler::field::FieldArith;
use expander_compiler::utils::error::Error;

use super::{exp::compute_exp_quantized, field_to_i64, i64_to_field};
use crate::circuit_functions::gadgets::function_lookup::{
    decomposed_exp_value, function_lookup_bits,
};

/// Hint key used to register and look up this function.
pub const LOG_HINT_KEY: &str = "jstprove.log_hint";

#[must_use]
pub fn compute_log_quantized(x_q: i64, scale: u64) -> i64 {
    let total_bits = function_lookup_bits(scale.trailing_zeros());
    let half = 1i64 << (total_bits - 1);
    let target = u128::from(x_q.max(0).unsigned_abs());
    let reaches_target = |y: i64| {
        decomposed_exp_value(y, total_bits, scale, compute_exp_quantized)
            .is_some_and(|value| value >= target)
    };

    let (mut low, mut high) = (-half, half - 1);
    while low < high {
        let mid = low + (high - low) / 2;
        if reaches_target(mid) {
            high = mid;
        } else {
            low = mid + 1;
        }
    }
    while low < half - 1 && !reaches_target(low) {
        low += 1;
    }
    while low > -half && reaches_target(low - 1) {
        low -= 1;
    }
    low
}

/// Hint function for elementwise natural logarithm over fixed-point integers.
///
/// # Inputs
/// - `inputs[0]`: quantised input `x_q` as a signed field element.
/// - `inputs[1]`: scaling factor `scale = 2^scale_exponent`.
///
/// # Outputs
/// - `outputs[0]`: the smallest `y` with `E(y) >= x_q`, as a signed field element.
///
/// # Errors
/// Returns [`Error::UserError`] for wrong input/output counts or a scale that
/// is not a power of two.
pub fn log_hint<F: FieldArith>(inputs: &[F], outputs: &mut [F]) -> Result<(), Error> {
    if inputs.len() != 2 {
        return Err(Error::UserError(format!(
            "log_hint: expected 2 inputs (x_q, scale), got {}",
            inputs.len()
        )));
    }
    if outputs.len() != 1 {
        return Err(Error::UserError(format!(
            "log_hint: expected 1 output, got {}",
            outputs.len()
        )));
    }

    let scale = u64::try_from(inputs[1].to_u256())
        .ok()
        .filter(|scale| scale.is_power_of_two())
        .ok_or_else(|| Error::UserError("log_hint: scale must be a power of two".to_string()))?;

    outputs[0] = i64_to_field(compute_log_quantized(field_to_i64(inputs[0]), scale));
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use ethnum::U256;
    use expander_compiler::field::BN254Fr;

    type F = BN254Fr;

    fn exp_at(y: i64, scale: u64) -> u128 {
        let total_bits = function_lookup_bits(scale.trailing_zeros());
        decomposed_exp_value(y, total_bits, scale, compute_exp_quantized).expect("y inside table")
    }

    #[test]
    fn log_of_one_is_zero() {
        assert_eq!(compute_log_quantized(1 << 18, 1 << 18), 0);
    }

    #[test]
    fn result_brackets_input() {
        let scale = 1u64 << 18;
        for x in [
            1i64, 2, 3, 26, 300, 2500, 131_072, 262_144, 1_000_000, 60_000_000,
        ] {
            let y = compute_log_quantized(x, scale);
            let target = u128::from(x.unsigned_abs());
            assert!(exp_at(y, scale) >= target, "x <= E(y) for x={x}");
            assert!(exp_at(y - 1, scale) < target, "E(y-1) < x for x={x}");
        }
    }

    #[test]
    fn close_to_float_log_above_one() {
        let scale = 1u64 << 18;
        for x in [262_144i64, 500_000, 1_000_000, 60_000_000] {
            let y = compute_log_quantized(x, scale);
            let expected = ((x as f64 / scale as f64).ln() * scale as f64).round() as i64;
            assert!(
                (y - expected).abs() <= 4,
                "x={x}: got {y}, expected {expected}"
            );
        }
    }

    #[test]
    fn hint_encodes_negative_result() {
        let scale = 1u64 << 18;
        let inputs = [i64_to_field::<F>(131_072), F::from_u256(U256::from(scale))];
        let mut outputs = [F::zero()];
        log_hint::<F>(&inputs, &mut outputs).unwrap();
        let y = field_to_i64(outputs[0]);
        assert!(y < 0, "log(0.5) is negative, got {y}");
        assert_eq!(y, compute_log_quantized(131_072, scale));
    }

    #[test]
    fn wrong_arity_and_scale_are_refused() {
        let mut outputs = [F::zero()];
        assert!(log_hint::<F>(&[F::zero()], &mut outputs).is_err());
        let inputs = [F::zero(), F::from_u256(U256::from(3u64))];
        assert!(log_hint::<F>(&inputs, &mut outputs).is_err());
    }
}
