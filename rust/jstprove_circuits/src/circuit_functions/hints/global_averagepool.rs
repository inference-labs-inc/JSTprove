use expander_compiler::field::FieldArith;
use expander_compiler::utils::error::Error;

use super::{field_to_i64, i64_to_field, round_half_up_div};

pub const GLOBAL_AVERAGEPOOL_HINT_KEY: &str = "jstprove.global_averagepool_hint";

#[allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::missing_errors_doc
)]
pub fn global_averagepool_hint<F: FieldArith>(
    inputs: &[F],
    outputs: &mut [F],
) -> Result<(), Error> {
    if inputs.is_empty() {
        return Err(Error::UserError(
            "global_averagepool_hint: expected at least 1 input, got 0".to_string(),
        ));
    }
    if outputs.len() != 1 {
        return Err(Error::UserError(format!(
            "global_averagepool_hint: expected 1 output, got {}",
            outputs.len()
        )));
    }

    let n = inputs.len() as i128;
    let sum: i128 = inputs.iter().map(|&x| i128::from(field_to_i64(x))).sum();
    let y_q = i64::try_from(round_half_up_div(sum, n))
        .map_err(|_| Error::UserError("global_averagepool_hint: mean exceeds i64".to_string()))?;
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
        global_averagepool_hint::<F>(&inputs, &mut outputs).unwrap();
        field_to_i64(outputs[0])
    }

    #[test]
    fn global_averagepool_uniform() {
        assert_eq!(run_hint(&[100, 100, 100, 100]), 100);
    }

    #[test]
    fn global_averagepool_two_values() {
        assert_eq!(run_hint(&[200, 400]), 300);
    }

    #[test]
    fn global_averagepool_rounding() {
        assert_eq!(run_hint(&[1, 2]), 2);
    }

    #[test]
    fn global_averagepool_negative() {
        assert_eq!(run_hint(&[-100, -100, -100]), -100);
    }

    #[test]
    fn global_averagepool_mixed_tie() {
        assert_eq!(run_hint(&[-1, 2]), 1);
    }

    #[test]
    fn global_averagepool_negative_half_tie() {
        assert_eq!(run_hint(&[-2, 1]), 0);
    }

    #[test]
    fn global_averagepool_i64_min() {
        assert_eq!(run_hint(&[i64::MIN]), i64::MIN);
    }

    #[test]
    fn global_averagepool_i64_max() {
        assert_eq!(run_hint(&[i64::MAX]), i64::MAX);
    }

    #[test]
    fn global_averagepool_i64_extrema_pair() {
        assert_eq!(run_hint(&[i64::MIN, i64::MAX]), 0);
    }
}
