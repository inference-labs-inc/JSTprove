// Hint function for the ONNX `Resize` operator (linear / bilinear mode).
//
// # ZK design
// Linear interpolation computes a weighted sum of corner values:
//   y = sum(x_i * w_i)
// where x_i are input elements at the floor/ceil corners and w_i are
// interpolation weights that sum to 1.
//
// All values are fixed-point at scale α = 2^scale_exponent:
//   x_i_q = round(x_i_real * α)
//   w_i_q = round(w_i_real * α)
//   y_q   = floor((sum(x_i_q * w_i_q) + α / 2) / α)
//
// # Hint input layout
// `[x_corner_0, ..., x_corner_{n-1}, w_corner_0, ..., w_corner_{n-1}, scale]`
// where n = (inputs.len() - 1) / 2.
//
// # Constraint
// The circuit checks `0 <= sum + α / 2 - y_q * α < α` and a signed range check
// on `y_q`, which fixes `y_q` to the rounding above for signed sums.

use ethnum::U256;
use expander_compiler::field::FieldArith;
use expander_compiler::utils::error::Error;

use super::{field_to_i64, i64_to_field, round_half_up_div};

/// Hint key for registration and look-up.
pub const RESIZE_HINT_KEY: &str = "jstprove.resize_hint";

/// Hint function for N-D linear (bilinear) resize interpolation.
///
/// # Inputs (length = 2 * n_corners + 1)
/// - `inputs[0..n_corners]`: quantised corner values `x_i_q` (field elements,
///   may encode negative integers in two's complement mod p).
/// - `inputs[n_corners..2*n_corners]`: quantised corner weights `w_i_q`
///   (always non-negative; values in [0, scale]).
/// - `inputs[2*n_corners]`: the scale factor `scale = 2^scale_exponent`.
///
/// # Output (length = 1)
/// - `outputs[0]`: `floor((sum(x_i_q * w_i_q) + scale / 2) / scale)`, stored as a
///   signed field element.
///
/// # Errors
/// Returns [`Error::UserError`] when input/output lengths are invalid or
/// the input count is odd (expected 2*n+1).
#[allow(
    clippy::similar_names,
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_possible_wrap
)]
pub fn resize_hint<F: FieldArith>(inputs: &[F], outputs: &mut [F]) -> Result<(), Error> {
    if inputs.len() < 3 || inputs.len() % 2 == 0 {
        return Err(Error::UserError(format!(
            "resize_hint: expected 2*n+1 inputs with n>=1 (n corner values, n weights, scale), got {}",
            inputs.len()
        )));
    }
    if outputs.len() != 1 {
        return Err(Error::UserError(format!(
            "resize_hint: expected 1 output, got {}",
            outputs.len()
        )));
    }

    // n_corners = (inputs.len() - 1) / 2; guaranteed >= 1 by the check above.
    let n = (inputs.len() - 1) / 2;

    let scale_u256 = inputs[2 * n].to_u256();
    if scale_u256 > U256::from(u64::MAX) {
        return Err(Error::UserError(format!(
            "resize_hint: scale value {scale_u256} exceeds u64::MAX"
        )));
    }
    let scale_u64 = scale_u256.as_u64();
    if scale_u64 == 0 {
        return Err(Error::UserError(
            "resize_hint: scale is zero; cannot compute interpolation".to_string(),
        ));
    }

    // Compute weighted sum with checked arithmetic to catch adversarial overflow.
    let mut sum_i128: i128 = 0;
    for i in 0..n {
        let x_i64 = field_to_i64(inputs[i]);
        let w_u256 = inputs[n + i].to_u256();
        if w_u256 > U256::from(u64::MAX) {
            return Err(Error::UserError(format!(
                "resize_hint: weight[{i}] value {w_u256} exceeds u64::MAX"
            )));
        }
        let w_u64 = w_u256.as_u64();
        let product = i128::from(x_i64)
            .checked_mul(i128::from(w_u64))
            .ok_or_else(|| Error::UserError("resize_hint: overflow in weighted sum".to_string()))?;
        sum_i128 = sum_i128.checked_add(product).ok_or_else(|| {
            Error::UserError("resize_hint: overflow in weighted sum accumulation".to_string())
        })?;
    }

    let y_q = i64::try_from(round_half_up_div(sum_i128, i128::from(scale_u64)))
        .map_err(|_| Error::UserError("resize_hint: result exceeds i64".to_string()))?;
    outputs[0] = i64_to_field(y_q);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::circuit_functions::hints::i64_to_field as field;
    use ethnum::U256;
    use expander_compiler::field::BN254Fr;

    type F = BN254Fr;

    fn field_pos(n: u64) -> F {
        F::from_u256(U256::from(n))
    }

    fn run_hint(x_vals: &[i64], w_vals: &[u64], scale: u64) -> i64 {
        assert_eq!(x_vals.len(), w_vals.len());
        let n = x_vals.len();
        let mut inputs = Vec::with_capacity(2 * n + 1);
        for &x in x_vals {
            inputs.push(field(x));
        }
        for &w in w_vals {
            inputs.push(field_pos(w));
        }
        inputs.push(field_pos(scale));
        let mut outputs = [F::zero()];
        resize_hint::<F>(&inputs, &mut outputs).unwrap();
        field_to_i64(outputs[0])
    }

    #[test]
    fn nearest_equivalent_single_corner() {
        // With a single corner (weight = scale), output = input value.
        let scale: u64 = 256;
        let x_q: i64 = 1000;
        let result = run_hint(&[x_q], &[scale], scale);
        assert_eq!(result, x_q);
    }

    #[test]
    fn bilinear_midpoint() {
        // Two corners with equal weights (0.5 each): output = average.
        let scale: u64 = 256;
        let w: u64 = scale / 2; // 0.5 * scale
        let x0: i64 = 100;
        let x1: i64 = 200;
        let result = run_hint(&[x0, x1], &[w, w], scale);
        let expected = ((x0 + x1 + 1) / 2).max(0); // round(150) = 150
        assert!(
            (result - expected).abs() <= 1,
            "got {result}, expected ~{expected}"
        );
    }

    #[test]
    fn bilinear_floor_corner() {
        // Weight fully on floor corner: output = floor value.
        let scale: u64 = 256;
        let result = run_hint(&[400i64, 800i64], &[scale, 0], scale);
        assert_eq!(result, 400);
    }

    #[test]
    fn bilinear_ceil_corner() {
        // Weight fully on ceil corner: output = ceil value.
        let scale: u64 = 256;
        let result = run_hint(&[400i64, 800i64], &[0, scale], scale);
        assert_eq!(result, 800);
    }

    #[test]
    fn even_input_count_returns_error() {
        let mut outputs = [F::zero()];
        // 2 inputs is even — invalid
        assert!(resize_hint::<F>(&[F::zero(); 2], &mut outputs).is_err());
        // 4 inputs is even — invalid
        assert!(resize_hint::<F>(&[F::zero(); 4], &mut outputs).is_err());
    }

    #[test]
    fn negative_interpolation_is_signed() {
        assert_eq!(run_hint(&[-100, -300], &[128, 128], 256), -200);
    }

    #[test]
    fn negative_tie_rounds_up() {
        assert_eq!(run_hint(&[-1], &[128], 256), 0);
        assert_eq!(run_hint(&[-3], &[128], 256), -1);
    }

    #[test]
    fn zero_scale_returns_error() {
        let inputs = [F::zero(); 3]; // n=1: x, w, scale=0
        let mut outputs = [F::zero()];
        assert!(resize_hint::<F>(&inputs, &mut outputs).is_err());
    }
}
