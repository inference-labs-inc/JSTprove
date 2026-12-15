// Hint function for the ONNX `AveragePool` operator.
//
// # ZK design
// AveragePool computes the average over a spatial kernel window.
// Division is not expressible as a low-degree polynomial, so a hint is used.
//
// # Protocol
// For each output position, sum the kernel window values and divide by kernel_size.
//   hint inputs:  [x_0, ..., x_{n-1}]
//   hint outputs: [y]
//   y_q = floor((sum(x_i) + floor(n / 2)) / n)
//

use expander_compiler::field::FieldArith;
use expander_compiler::utils::error::Error;

use super::{field_to_i64, i64_to_field, round_half_up_div};

/// Hint key used to register and look up this function.
pub const AVERAGEPOOL_HINT_KEY: &str = "jstprove.averagepool_hint";

/// Hint function for AveragePool over a kernel window of fixed-point integers.
///
/// # Inputs
/// - `inputs[0..n-1]`: quantised values `x_i` as field elements (n ≥ 1).
///
/// # Outputs
/// - `outputs[0]`: `floor((sum(x_i) + floor(n / 2)) / n)`, encoded as a signed field element.
///
/// # Errors
/// Returns [`Error::UserError`] for wrong counts (need ≥ 1 input).
#[allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss
)]
pub fn averagepool_hint<F: FieldArith>(inputs: &[F], outputs: &mut [F]) -> Result<(), Error> {
    if inputs.is_empty() {
        return Err(Error::UserError(
            "averagepool_hint: expected at least 1 input, got 0".to_string(),
        ));
    }
    if outputs.len() != 1 {
        return Err(Error::UserError(format!(
            "averagepool_hint: expected 1 output, got {}",
            outputs.len()
        )));
    }

    let n = inputs.len() as i128;
    let sum: i128 = inputs.iter().map(|&x| i128::from(field_to_i64(x))).sum();
    let y_q = i64::try_from(round_half_up_div(sum, n))
        .map_err(|_| Error::UserError("averagepool_hint: mean exceeds i64".to_string()))?;
    outputs[0] = i64_to_field(y_q);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use expander_compiler::field::BN254Fr;

    type F = BN254Fr;

    use crate::circuit_functions::hints::i64_to_field as field;

    fn run_hint(values: &[i64]) -> i64 {
        let inputs: Vec<F> = values.iter().map(|&v| field(v)).collect();
        let mut outputs = [F::zero()];
        averagepool_hint::<F>(&inputs, &mut outputs).unwrap();
        field_to_i64(outputs[0])
    }

    #[test]
    fn averagepool_uniform() {
        assert_eq!(run_hint(&[100, 100, 100, 100]), 100);
    }

    #[test]
    fn averagepool_two_values() {
        assert_eq!(run_hint(&[200, 400]), 300);
    }

    #[test]
    fn averagepool_rounding() {
        // mean([1, 2]) = 1.5, rounds to 2
        assert_eq!(run_hint(&[1, 2]), 2);
    }

    #[test]
    fn averagepool_all_zeros() {
        assert_eq!(run_hint(&[0, 0, 0]), 0);
    }

    #[test]
    fn averagepool_negative_mean() {
        assert_eq!(run_hint(&[-300, -500]), -400);
    }

    #[test]
    fn averagepool_negative_tie_rounds_up() {
        assert_eq!(run_hint(&[-1, -2]), -1);
    }
}
