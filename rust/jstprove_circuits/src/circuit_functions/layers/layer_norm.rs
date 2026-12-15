use std::collections::HashMap;

use ethnum::U256;
use ndarray::{ArrayD, IxDyn};

use expander_compiler::frontend::{CircuitField, Config, FieldArith, RootAPI, Variable};

use crate::circuit_functions::{
    CircuitError,
    gadgets::{
        LogupRangeCheckContext, euclidean_division::div_signed_by_constant, i64_to_field,
        range_check::pow2_u256,
    },
    hints::layer_norm_verified::{
        EPSILON_INVERSE, INV_STD_EXTRA_BITS, LAYER_NORM_VERIFIED_HINT_KEY,
    },
    layers::{LayerError, LayerKind, layer_ops::LayerOp},
    utils::{
        constants::INPUT,
        onnx_model::{extract_params, get_input_name, get_param_or_default, get_w_or_b},
    },
};

#[derive(Debug)]
pub struct LayerNormLayer {
    inputs: Vec<String>,
    outputs: Vec<String>,
    axis: usize,
    scaling: u64,
    scale_exponent: u32,
    n_bits: usize,
    gamma: Vec<i64>,
    beta: Vec<i64>,
    max_abs_gamma: u64,
}

struct LaneWidths {
    budget: U256,
    budget_bits: usize,
    mean_bits: usize,
    inv_std_bits: usize,
    norm_bits: usize,
    norm_next_bits: usize,
    epsilon_bits: usize,
    used_bits: usize,
}

impl LaneWidths {
    fn new<C: Config>(layer: &LayerNormLayer, lane_size: usize) -> Result<Self, CircuitError> {
        let does_not_fit = |what: &str| -> CircuitError {
            LayerError::Other {
                layer: LayerKind::LayerNormalization,
                msg: format!(
                    "{what} does not fit the field: lane_size={lane_size}, n_bits={}, scale_exponent={}",
                    layer.n_bits, layer.scale_exponent
                ),
            }
            .into()
        };
        let bit_len = |value: U256| (U256::BITS - value.leading_zeros()) as usize;
        let modulus = CircuitField::<C>::MODULUS;
        let lane = U256::from(lane_size as u64);
        let scale = U256::from(layer.scaling);
        let scale_exponent = layer.scale_exponent as usize;

        let budget = lane * scale * scale;
        let budget_bits = bit_len(budget);
        let inv_std_bits = scale_exponent + INV_STD_EXTRA_BITS;
        let norm_bits = budget_bits.div_ceil(2) + 1;
        let norm_next_bits = (norm_bits + 2).max(layer.n_bits.saturating_sub(scale_exponent) + 3);
        let epsilon_bits = 2 * inv_std_bits - 15;

        let used_max = lane
            .checked_mul(pow2_u256(2 * (norm_next_bits - 1))? + pow2_u256(epsilon_bits - 1)?)
            .ok_or_else(|| does_not_fit("squared norm sum"))?;
        let used_bits = bit_len(used_max);
        if pow2_u256(used_bits + 1)? > modulus {
            return Err(does_not_fit("squared norm sum"));
        }
        if pow2_u256(layer.n_bits + inv_std_bits + 3)? > modulus {
            return Err(does_not_fit("deviation product"));
        }
        if lane
            .checked_mul(pow2_u256(layer.n_bits + 3)?)
            .is_none_or(|bound| bound > modulus)
        {
            return Err(does_not_fit("lane sum"));
        }
        let max_abs_beta = layer.beta.iter().fold(0u64, |m, b| m.max(b.unsigned_abs()));
        let output_term = pow2_u256(layer.n_bits)?.checked_mul(scale);
        let affine_bound = pow2_u256(norm_bits)?
            .checked_mul(U256::from(layer.max_abs_gamma))
            .and_then(|v| v.checked_add(U256::from(max_abs_beta)))
            .and_then(|v| v.checked_add(output_term?))
            .and_then(|v| v.checked_mul(U256::from(4u64)));
        if affine_bound.is_none_or(|bound| bound > modulus) {
            return Err(does_not_fit("affine output term"));
        }

        Ok(Self {
            budget,
            budget_bits,
            mean_bits: bit_len(lane * U256::from(2u64)),
            inv_std_bits,
            norm_bits,
            norm_next_bits,
            epsilon_bits,
            used_bits,
        })
    }
}

impl LayerNormLayer {
    #[allow(clippy::too_many_arguments, clippy::similar_names)]
    fn constrain_lane<C: Config, Builder: RootAPI<C>>(
        &self,
        api: &mut Builder,
        logup_ctx: &mut LogupRangeCheckContext,
        widths: &LaneWidths,
        lane_inputs: &[Variable],
        (gamma_vars, beta_vars): (&[Variable], &[Variable]),
        y_vars: &[Variable],
        mean_q: Variable,
        inv_std_q: Variable,
    ) -> Result<(), CircuitError> {
        let lane_size = lane_inputs.len();
        let scale_var = api.constant(CircuitField::<C>::from_u256(U256::from(self.scaling)));
        let n_const = api.constant(CircuitField::<C>::from_u256(U256::from(lane_size as u64)));
        let zero_var = api.constant(CircuitField::<C>::from_u256(U256::ZERO));
        let one_var = api.constant(CircuitField::<C>::from_u256(U256::ONE));
        let two_var = api.constant(CircuitField::<C>::from_u256(U256::from(2u64)));
        let budget_var = api.constant(CircuitField::<C>::from_u256(widths.budget));
        let half_scale_var =
            api.constant(CircuitField::<C>::from_u256(U256::from(self.scaling / 2)));
        let scale_bits = self.scale_exponent as usize;

        logup_ctx.range_check::<C, Builder>(api, inv_std_q, widths.inv_std_bits)?;
        let inv_std_next = api.add(inv_std_q, one_var);

        let mut input_sum = zero_var;
        for &x in lane_inputs {
            logup_ctx.range_check_signed::<C, Builder>(api, x, self.n_bits)?;
            input_sum = api.add(input_sum, x);
        }
        let n_times_mean = api.mul(n_const, mean_q);
        let mean_diff = api.sub(input_sum, n_times_mean);
        let twice_mean_diff = api.mul(mean_diff, two_var);
        let mean_low = api.add(twice_mean_diff, n_const);
        logup_ctx.range_check::<C, Builder>(api, mean_low, widths.mean_bits)?;
        let mean_high = api.sub(n_const, twice_mean_diff);
        let mean_high = api.sub(mean_high, one_var);
        logup_ctx.range_check::<C, Builder>(api, mean_high, widths.mean_bits)?;
        logup_ctx.range_check_signed::<C, Builder>(api, mean_q, self.n_bits + 1)?;

        let mut used = zero_var;
        let mut used_next = zero_var;

        for (i, &y) in y_vars.iter().enumerate() {
            logup_ctx.range_check_signed::<C, Builder>(api, y, self.n_bits)?;

            let dev = api.sub(lane_inputs[i], mean_q);
            let scaled_dev = api.mul(dev, inv_std_q);
            let norm_q = div_signed_by_constant::<C, Builder>(
                api,
                logup_ctx,
                scaled_dev,
                self.scaling,
                widths.norm_bits,
            )?;
            let scaled_dev_next = api.mul(dev, inv_std_next);
            let norm_next = div_signed_by_constant::<C, Builder>(
                api,
                logup_ctx,
                scaled_dev_next,
                self.scaling,
                widths.norm_next_bits,
            )?;

            let norm_sq = api.mul(norm_q, norm_q);
            used = api.add(used, norm_sq);
            let norm_next_sq = api.mul(norm_next, norm_next);
            used_next = api.add(used_next, norm_next_sq);

            let lhs = api.mul(y, scale_var);
            let term = api.mul(norm_q, gamma_vars[i]);
            let rhs = api.add(term, beta_vars[i]);
            let elem_diff = api.sub(lhs, rhs);
            if self.scale_exponent == 0 {
                api.assert_is_zero(elem_diff);
            } else {
                let affine_low = api.add(elem_diff, half_scale_var);
                let affine_low = api.sub(affine_low, one_var);
                logup_ctx.range_check::<C, Builder>(api, affine_low, scale_bits)?;
                let affine_high = api.sub(half_scale_var, elem_diff);
                logup_ctx.range_check::<C, Builder>(api, affine_high, scale_bits)?;
            }
        }

        for (inv_std, total) in [(inv_std_q, &mut used), (inv_std_next, &mut used_next)] {
            let inv_std_sq = api.mul(inv_std, inv_std);
            let epsilon_term = div_signed_by_constant::<C, Builder>(
                api,
                logup_ctx,
                inv_std_sq,
                EPSILON_INVERSE,
                widths.epsilon_bits,
            )?;
            let lane_epsilon = api.mul(epsilon_term, n_const);
            *total = api.add(*total, lane_epsilon);
        }

        let slack = api.sub(budget_var, used);
        logup_ctx.range_check::<C, Builder>(api, slack, widths.budget_bits)?;
        let excess = api.sub(used_next, budget_var);
        let excess = api.sub(excess, one_var);
        logup_ctx.range_check::<C, Builder>(api, excess, widths.used_bits)?;
        Ok(())
    }
}

impl<C: Config, Builder: RootAPI<C>> LayerOp<C, Builder> for LayerNormLayer {
    #[allow(
        clippy::cast_sign_loss,
        clippy::cast_possible_truncation,
        clippy::too_many_lines,
        clippy::cast_precision_loss,
        clippy::cast_possible_wrap,
        clippy::similar_names
    )]
    fn apply(
        &self,
        api: &mut Builder,
        logup_ctx: &mut LogupRangeCheckContext,
        input: &HashMap<String, ArrayD<Variable>>,
    ) -> Result<(Vec<String>, ArrayD<Variable>), CircuitError> {
        if self.outputs.len() != 1 {
            return Err(LayerError::MissingParameter {
                layer: LayerKind::LayerNormalization,
                param: format!(
                    "output Y: expected exactly 1 output, got {}",
                    self.outputs.len()
                ),
            }
            .into());
        }

        let x_name = get_input_name(&self.inputs, 0, LayerKind::LayerNormalization, INPUT)?;
        let x_input = input.get(x_name).ok_or_else(|| LayerError::MissingInput {
            layer: LayerKind::LayerNormalization,
            name: x_name.to_string(),
        })?;

        let shape = x_input.shape().to_vec();
        let rank = shape.len();
        let axis = self.axis;

        if axis >= rank {
            return Err(LayerError::InvalidShape {
                layer: LayerKind::LayerNormalization,
                msg: format!("axis {axis} out of range for tensor rank {rank}"),
            }
            .into());
        }

        let lane_size: usize = shape[axis..].iter().product();

        if self.gamma.len() != lane_size || self.beta.len() != lane_size {
            return Err(LayerError::InvalidShape {
                layer: LayerKind::LayerNormalization,
                msg: format!(
                    "gamma/beta length mismatch: gamma={}, beta={}, lane_size={}",
                    self.gamma.len(),
                    self.beta.len(),
                    lane_size
                ),
            }
            .into());
        }

        let gamma_vars: Vec<Variable> = self
            .gamma
            .iter()
            .map(|&g| api.constant(i64_to_field::<C>(g)))
            .collect();

        let beta_vars: Vec<Variable> = self
            .beta
            .iter()
            .map(|&b| api.constant(i64_to_field::<C>(b)))
            .collect();

        let scale_var = api.constant(CircuitField::<C>::from_u256(U256::from(self.scaling)));
        let zero_var = api.constant(CircuitField::<C>::from_u256(U256::ZERO));

        let widths = LaneWidths::new::<C>(self, lane_size)?;

        let outer_size: usize = shape[..axis].iter().product();
        let flat_input: Vec<Variable> = x_input.iter().copied().collect();

        let mut out_array = ArrayD::from_elem(IxDyn(&shape), zero_var);
        let mut flat_output: Vec<Variable> = Vec::with_capacity(flat_input.len());

        for outer_i in 0..outer_size {
            let start = outer_i * lane_size;
            let lane_inputs = &flat_input[start..start + lane_size];

            let mut hint_inputs: Vec<Variable> = lane_inputs.to_vec();
            hint_inputs.extend_from_slice(&gamma_vars);
            hint_inputs.extend_from_slice(&beta_vars);
            hint_inputs.push(scale_var);

            let hint_out = api.new_hint(LAYER_NORM_VERIFIED_HINT_KEY, &hint_inputs, lane_size + 2);
            let y_vars = &hint_out[..lane_size];
            let mean_q = hint_out[lane_size];
            let inv_std_q = hint_out[lane_size + 1];

            self.constrain_lane(
                api,
                logup_ctx,
                &widths,
                lane_inputs,
                (&gamma_vars, &beta_vars),
                y_vars,
                mean_q,
                inv_std_q,
            )?;

            flat_output.extend_from_slice(y_vars);
        }

        let out_flat_ref = out_array
            .as_slice_mut()
            .ok_or_else(|| LayerError::InvalidShape {
                layer: LayerKind::LayerNormalization,
                msg: "output array is not contiguous".to_string(),
            })?;
        out_flat_ref.copy_from_slice(&flat_output);

        Ok((self.outputs.clone(), out_array))
    }

    #[allow(
        clippy::too_many_lines,
        clippy::cast_possible_wrap,
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss
    )]
    fn build(
        layer: &crate::circuit_functions::utils::onnx_types::ONNXLayer,
        circuit_params: &crate::circuit_functions::utils::onnx_model::CircuitParams,
        _optimization_pattern: crate::circuit_functions::utils::graph_pattern_matching::PatternRegistry,
        _is_rescale: bool,
        _index: usize,
        layer_context: &crate::circuit_functions::utils::build_layers::BuildLayerContext,
    ) -> Result<Box<dyn LayerOp<C, Builder>>, CircuitError> {
        if layer.inputs.len() < 2 {
            return Err(LayerError::MissingParameter {
                layer: LayerKind::LayerNormalization,
                param: format!(
                    "expected at least 2 inputs (data, gamma[, beta]), got {}",
                    layer.inputs.len()
                ),
            }
            .into());
        }

        let output_name = layer
            .outputs
            .first()
            .ok_or_else(|| LayerError::MissingParameter {
                layer: LayerKind::LayerNormalization,
                param: "output tensor Y".to_string(),
            })?;

        let output_shape = layer_context
            .shapes_map
            .get(output_name)
            .ok_or_else(|| LayerError::InvalidShape {
                layer: LayerKind::LayerNormalization,
                msg: format!("missing output shape for '{output_name}'"),
            })?
            .clone();

        let scaling: u64 = 1u64
            .checked_shl(circuit_params.scale_exponent)
            .ok_or_else(|| LayerError::Other {
                layer: LayerKind::LayerNormalization,
                msg: format!(
                    "scale_exponent {} is too large to shift u64",
                    circuit_params.scale_exponent
                ),
            })?;

        let default_axis: i64 = -1;
        let raw_axis: i64 = match extract_params(layer).ok() {
            Some(params) => get_param_or_default(&layer.name, "axis", &params, Some(&default_axis))
                .map_err(|e| LayerError::Other {
                    layer: LayerKind::LayerNormalization,
                    msg: format!("failed to read 'axis' attribute: {e}"),
                })?,
            None => default_axis,
        };

        let rank = output_shape.len();
        let axis = if raw_axis < 0 {
            let a = rank as i64 + raw_axis;
            if a < 0 {
                return Err(LayerError::InvalidShape {
                    layer: LayerKind::LayerNormalization,
                    msg: format!("axis {raw_axis} out of range for data rank {rank}"),
                }
                .into());
            }
            a as usize
        } else {
            let a = raw_axis as usize;
            if a >= rank {
                return Err(LayerError::InvalidShape {
                    layer: LayerKind::LayerNormalization,
                    msg: format!("axis {raw_axis} out of range for data rank {rank}"),
                }
                .into());
            }
            a
        };

        let gamma_name = &layer.inputs[1];
        let gamma_array: ndarray::ArrayD<i64> = get_w_or_b(layer_context.w_and_b_map, gamma_name)
            .map_err(|e| LayerError::Other {
            layer: LayerKind::LayerNormalization,
            msg: format!("failed to read gamma tensor '{gamma_name}': {e}"),
        })?;
        let gamma: Vec<i64> = gamma_array
            .as_slice()
            .ok_or_else(|| LayerError::Other {
                layer: LayerKind::LayerNormalization,
                msg: "gamma tensor is not contiguous".to_string(),
            })?
            .to_vec();

        let lane_size: usize = output_shape[axis..].iter().product();
        let beta: Vec<i64> = if let Some(beta_name) = layer.inputs.get(2) {
            let beta_array: ndarray::ArrayD<i64> = get_w_or_b(layer_context.w_and_b_map, beta_name)
                .map_err(|e| LayerError::Other {
                    layer: LayerKind::LayerNormalization,
                    msg: format!("failed to read beta tensor '{beta_name}': {e}"),
                })?;
            beta_array
                .as_slice()
                .ok_or_else(|| LayerError::Other {
                    layer: LayerKind::LayerNormalization,
                    msg: "beta tensor is not contiguous".to_string(),
                })?
                .to_vec()
        } else {
            vec![0i64; lane_size]
        };

        let n_bits = layer_context.n_bits_for(&layer.name);

        let max_abs_gamma: u64 = gamma.iter().map(|g| g.unsigned_abs()).max().unwrap_or(0);

        Ok(Box::new(Self {
            inputs: layer.inputs.clone(),
            outputs: layer.outputs.clone(),
            axis,
            scaling,
            scale_exponent: circuit_params.scale_exponent,
            n_bits,
            gamma,
            beta,
            max_abs_gamma,
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::circuit_functions::gadgets::test_support::{Cfg, Dbg, run_gadget, signed};
    use crate::circuit_functions::hints::layer_norm_verified::compute_layer_norm_lane;

    const SCALE_EXPONENT: u32 = 18;
    const SCALE: u64 = 1 << SCALE_EXPONENT;
    const INPUTS: [i64; 4] = [-131_072, 0, 65_536, 262_144];

    fn run_lane(inputs: &[i64], adjust: impl Fn(&mut Vec<i64>, &mut i64, &mut i64)) {
        run_lane_with(inputs, SCALE as i64, 0, adjust);
    }

    fn run_lane_with(
        inputs: &[i64],
        gamma_value: i64,
        beta_value: i64,
        adjust: impl Fn(&mut Vec<i64>, &mut i64, &mut i64),
    ) {
        let n = inputs.len();
        let gamma = vec![gamma_value; n];
        let beta = vec![beta_value; n];
        let lane = compute_layer_norm_lane(inputs, &gamma, &beta, SCALE).unwrap();
        let (mut ys, mut mean, mut inv_std) = (lane.outputs, lane.mean, lane.inv_std);
        adjust(&mut ys, &mut mean, &mut inv_std);
        run_gadget(|api, ctx| {
            let layer = LayerNormLayer {
                inputs: vec!["x".to_string()],
                outputs: vec!["y".to_string()],
                axis: 0,
                scaling: SCALE,
                scale_exponent: SCALE_EXPONENT,
                n_bits: 29,
                gamma: gamma.clone(),
                beta: beta.clone(),
                max_abs_gamma: gamma_value.unsigned_abs(),
            };
            let widths = LaneWidths::new::<Cfg>(&layer, n).unwrap();
            let to_vars = |api: &mut Dbg, values: &[i64]| -> Vec<Variable> {
                values.iter().map(|&v| signed(api, v)).collect()
            };
            let x_vars = to_vars(api, inputs);
            let gamma_vars = to_vars(api, &gamma);
            let beta_vars = to_vars(api, &beta);
            let y_vars = to_vars(api, &ys);
            let mean_var = signed(api, mean);
            let inv_std_var = signed(api, inv_std);
            layer
                .constrain_lane(
                    api,
                    ctx,
                    &widths,
                    &x_vars,
                    (&gamma_vars, &beta_vars),
                    &y_vars,
                    mean_var,
                    inv_std_var,
                )
                .unwrap();
        });
    }

    #[test]
    fn exact_lane_accepted() {
        run_lane(&INPUTS, |_, _, _| {});
    }

    #[test]
    fn constant_lane_accepted() {
        run_lane(&[700; 4], |_, _, _| {});
    }

    #[test]
    fn wide_spread_lane_accepted() {
        run_lane(&[-131_072_000, 0, 131_072_000], |_, _, _| {});
    }

    #[test]
    #[should_panic]
    fn zero_inv_std_rejected() {
        run_lane(&INPUTS, |ys, _, inv_std| {
            *inv_std = 0;
            ys.fill(0);
        });
    }

    #[test]
    #[should_panic]
    fn inv_std_one_unit_high_rejected() {
        run_lane_with(&INPUTS, 0, 0, |_, _, inv_std| *inv_std += 1);
    }

    #[test]
    #[should_panic]
    fn inv_std_one_unit_low_rejected() {
        run_lane_with(&INPUTS, 0, 0, |_, _, inv_std| *inv_std -= 1);
    }

    #[test]
    fn zero_gamma_lane_accepted() {
        run_lane_with(&INPUTS, 0, 0, |_, _, _| {});
    }

    #[test]
    fn half_up_mean_tie_accepted() {
        run_lane(&[-1, 0], |_, _, _| {});
    }

    #[test]
    #[should_panic]
    fn lower_mean_at_tie_rejected() {
        run_lane_with(&[-1, 0], 0, 0, |_, mean, _| *mean -= 1);
    }

    #[test]
    fn half_up_output_tie_accepted() {
        run_lane_with(&[700; 4], SCALE as i64, (SCALE / 2) as i64, |_, _, _| {});
    }

    #[test]
    #[should_panic]
    fn lower_output_at_tie_rejected() {
        run_lane_with(&[700; 4], SCALE as i64, (SCALE / 2) as i64, |ys, _, _| {
            ys[0] -= 1;
        });
    }

    #[test]
    #[should_panic]
    fn output_one_unit_off_rejected() {
        run_lane(&INPUTS, |ys, _, _| ys[0] += 1);
    }

    #[test]
    #[should_panic]
    fn mean_one_unit_off_rejected() {
        run_lane(&INPUTS, |_, mean, _| *mean += 1);
    }
}
