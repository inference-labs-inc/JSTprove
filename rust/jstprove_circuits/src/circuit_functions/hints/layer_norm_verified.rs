use expander_compiler::field::FieldArith;
use expander_compiler::utils::error::Error;

use super::{field_to_i64, i64_to_field, round_half_up_div};

pub const LAYER_NORM_VERIFIED_HINT_KEY: &str = "jstprove.layer_norm_verified_hint";

pub const EPSILON_INVERSE: u64 = 100_000;
pub const INV_STD_EXTRA_BITS: usize = 9;

#[derive(Debug, PartialEq, Eq)]
pub struct LayerNormLane {
    pub outputs: Vec<i64>,
    pub mean: i64,
    pub inv_std: i64,
}

#[must_use]
pub fn squared_norm_budget_used(deviations: &[i128], inv_std: i128, scale: i128) -> Option<i128> {
    let squares = deviations.iter().try_fold(0i128, |total, &dev| {
        let norm = dev.checked_mul(inv_std)?.div_euclid(scale);
        total.checked_add(norm.checked_mul(norm)?)
    })?;
    let epsilon_term = inv_std
        .checked_mul(inv_std)?
        .div_euclid(i128::from(EPSILON_INVERSE));
    let lane = i128::try_from(deviations.len()).ok()?;
    squares.checked_add(epsilon_term.checked_mul(lane)?)
}

#[must_use]
pub fn compute_layer_norm_lane(
    xs: &[i64],
    gammas: &[i64],
    betas: &[i64],
    scale: u64,
) -> Option<LayerNormLane> {
    let n = i128::try_from(xs.len()).ok()?;
    let scale_wide = i128::from(scale);
    let sum: i128 = xs.iter().map(|&x| i128::from(x)).sum();
    let mean = round_half_up_div(sum, n);
    let deviations: Vec<i128> = xs.iter().map(|&x| i128::from(x) - mean).collect();
    let budget = n.checked_mul(scale_wide)?.checked_mul(scale_wide)?;

    let scale_bits = (u64::BITS - scale.leading_zeros()) as usize - 1;
    let search_limit = 1i128.checked_shl(u32::try_from(scale_bits + INV_STD_EXTRA_BITS).ok()?)?;
    let (mut low, mut high) = (0i128, search_limit - 2);
    while low < high {
        let mid = low + (high - low + 1) / 2;
        if squared_norm_budget_used(&deviations, mid, scale_wide)? <= budget {
            low = mid;
        } else {
            high = mid - 1;
        }
    }

    let outputs = deviations
        .iter()
        .zip(gammas.iter().zip(betas))
        .map(|(&dev, (&gamma, &beta))| {
            let norm = dev.checked_mul(low)?.div_euclid(scale_wide);
            let affine = norm
                .checked_mul(i128::from(gamma))?
                .checked_add(i128::from(beta))?;
            i64::try_from(round_half_up_div(affine, scale_wide)).ok()
        })
        .collect::<Option<Vec<i64>>>()?;

    Some(LayerNormLane {
        outputs,
        mean: i64::try_from(mean).ok()?,
        inv_std: i64::try_from(low).ok()?,
    })
}

/// # Errors
/// Returns [`Error::UserError`] on arity mismatch or a scale that is not a
/// power of two.
pub fn layer_norm_verified_hint<F: FieldArith>(
    inputs: &[F],
    outputs: &mut [F],
) -> Result<(), Error> {
    let total_out = outputs.len();
    if total_out < 3 {
        return Err(Error::UserError(format!(
            "layer_norm_verified_hint: expected n+2 outputs (n>=1), got {total_out}"
        )));
    }
    let n = total_out - 2;
    let expected_in = 3 * n + 1;
    if inputs.len() != expected_in {
        return Err(Error::UserError(format!(
            "layer_norm_verified_hint: expected {expected_in} inputs (3×{n}+1), got {}",
            inputs.len()
        )));
    }

    let scale = u64::try_from(inputs[3 * n].to_u256())
        .ok()
        .filter(|scale| scale.is_power_of_two())
        .ok_or_else(|| {
            Error::UserError("layer_norm_verified_hint: scale must be a power of two".to_string())
        })?;

    let decode = |slice: &[F]| -> Vec<i64> { slice.iter().map(|&v| field_to_i64(v)).collect() };
    let lane = compute_layer_norm_lane(
        &decode(&inputs[..n]),
        &decode(&inputs[n..2 * n]),
        &decode(&inputs[2 * n..3 * n]),
        scale,
    )
    .ok_or_else(|| {
        Error::UserError("layer_norm_verified_hint: lane arithmetic does not fit 128 bits".into())
    })?;

    for (slot, &y) in outputs.iter_mut().zip(&lane.outputs) {
        *slot = i64_to_field(y);
    }
    outputs[n] = i64_to_field(lane.mean);
    outputs[n + 1] = i64_to_field(lane.inv_std);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use ethnum::U256;
    use expander_compiler::field::BN254Fr;

    type F = BN254Fr;

    const SCALE: u64 = 1 << 18;

    fn float_reference(xs: &[i64], scale: u64) -> Vec<f64> {
        let s = scale as f64;
        let real: Vec<f64> = xs.iter().map(|&x| x as f64 / s).collect();
        let mean = real.iter().sum::<f64>() / real.len() as f64;
        let var = real.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / real.len() as f64;
        real.iter()
            .map(|x| (x - mean) / (var + 1e-5).sqrt() * s)
            .collect()
    }

    #[test]
    fn inv_std_is_largest_value_within_budget() {
        let xs = [-131_072i64, 0, 65_536, 262_144, -40_000];
        let lane = compute_layer_norm_lane(&xs, &[SCALE as i64; 5], &[0; 5], SCALE).unwrap();
        let deviations: Vec<i128> = xs
            .iter()
            .map(|&x| i128::from(x) - i128::from(lane.mean))
            .collect();
        let scale = i128::from(SCALE);
        let budget = 5 * scale * scale;
        let inv_std = i128::from(lane.inv_std);
        assert!(squared_norm_budget_used(&deviations, inv_std, scale).unwrap() <= budget);
        assert!(squared_norm_budget_used(&deviations, inv_std + 1, scale).unwrap() > budget);
    }

    #[test]
    fn outputs_track_float_reference() {
        let xs = [-131_072i64, 0, 65_536, 262_144, -40_000];
        let lane = compute_layer_norm_lane(&xs, &[SCALE as i64; 5], &[0; 5], SCALE).unwrap();
        for (y, expected) in lane.outputs.iter().zip(float_reference(&xs, SCALE)) {
            assert!(
                (*y as f64 - expected).abs() <= 8.0,
                "got {y}, expected {expected}"
            );
        }
    }

    #[test]
    fn wide_spread_inputs_stay_normalised() {
        let xs = [-131_072_000i64, 0, 131_072_000];
        let lane = compute_layer_norm_lane(&xs, &[SCALE as i64; 3], &[0; 3], SCALE).unwrap();
        for (y, expected) in lane.outputs.iter().zip(float_reference(&xs, SCALE)) {
            assert!(
                (*y as f64 - expected).abs() <= expected.abs() / 200.0 + 8.0,
                "got {y}, expected {expected}"
            );
        }
    }

    #[test]
    fn constant_lane_returns_beta() {
        let beta = 3 * (SCALE as i64) * (SCALE as i64);
        let lane =
            compute_layer_norm_lane(&[500; 4], &[SCALE as i64; 4], &[beta; 4], SCALE).unwrap();
        assert_eq!(lane.mean, 500);
        assert_eq!(lane.outputs, vec![3 * SCALE as i64; 4]);
    }

    #[test]
    fn hint_matches_pure_computation() {
        let xs = [-1000i64, 250, 4000];
        let gammas = [SCALE as i64, -(SCALE as i64), 2 * SCALE as i64];
        let betas = [0i64, 77, -9000];
        let mut inputs: Vec<F> = xs
            .iter()
            .chain(&gammas)
            .chain(&betas)
            .map(|&v| i64_to_field(v))
            .collect();
        inputs.push(F::from_u256(U256::from(SCALE)));
        let mut outputs = vec![F::zero(); 5];
        layer_norm_verified_hint::<F>(&inputs, &mut outputs).unwrap();
        let lane = compute_layer_norm_lane(&xs, &gammas, &betas, SCALE).unwrap();
        let decoded: Vec<i64> = outputs.iter().map(|&v| field_to_i64(v)).collect();
        assert_eq!(decoded[..3], lane.outputs[..]);
        assert_eq!(decoded[3], lane.mean);
        assert_eq!(decoded[4], lane.inv_std);
    }

    #[test]
    fn oversized_scale_is_refused() {
        assert!(compute_layer_norm_lane(&[1, -1], &[1, 1], &[0, 0], 1 << 62).is_none());
    }

    #[test]
    fn wrong_arity_and_scale_are_refused() {
        let mut outputs = vec![F::zero(); 3];
        assert!(layer_norm_verified_hint::<F>(&[F::zero(); 3], &mut outputs).is_err());
        let inputs = [
            F::zero(),
            F::zero(),
            F::zero(),
            F::from_u256(U256::from(3u64)),
        ];
        assert!(layer_norm_verified_hint::<F>(&inputs, &mut outputs).is_err());
    }
}
