use std::collections::HashMap;

use ethnum::U256;
use ndarray::{ArrayD, IxDyn};

use expander_compiler::frontend::{CircuitField, Config, FieldArith, RootAPI, Variable};

use crate::circuit_functions::{
    CircuitError,
    gadgets::{
        DecomposedExpLookup,
        euclidean_division::div_signed_by_constant,
        function_lookup_bits,
        range_check::{LogupRangeCheckContext, pow2_u256},
    },
    hints::{exp::compute_exp_quantized, gelu::GELU_HINT_KEY},
    layers::{LayerError, LayerKind, layer_ops::LayerOp},
    utils::{
        constants::INPUT,
        onnx_model::{extract_params, get_input_name, get_param_or_default},
    },
};

const SQRT_2_OVER_PI: f64 = 0.797_884_560_802_865_4;
const GELU_COEF: f64 = 0.044_715;

#[derive(Debug)]
pub struct GeluLayer {
    inputs: Vec<String>,
    outputs: Vec<String>,
    n_bits: usize,
    scaling: u64,
    scale_exponent: u32,
}

impl<C: Config, Builder: RootAPI<C>> LayerOp<C, Builder> for GeluLayer {
    #[allow(
        clippy::too_many_lines,
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        clippy::cast_precision_loss
    )]
    fn apply(
        &self,
        api: &mut Builder,
        logup_ctx: &mut LogupRangeCheckContext,
        input: &HashMap<String, ArrayD<Variable>>,
    ) -> Result<(Vec<String>, ArrayD<Variable>), CircuitError> {
        let x_name = get_input_name(&self.inputs, 0, LayerKind::Gelu, INPUT)?;
        let x_input = input.get(x_name).ok_or_else(|| LayerError::MissingInput {
            layer: LayerKind::Gelu,
            name: x_name.to_string(),
        })?;

        let shape = x_input.shape().to_vec();
        let scale = self.scaling;
        let scale_var = api.constant(CircuitField::<C>::from_u256(U256::from(scale)));
        let zero_var = api.constant(CircuitField::<C>::from_u256(U256::from(0u64)));

        let coef_q = (GELU_COEF * scale as f64).round() as u64;
        let coef_var = api.constant(CircuitField::<C>::from_u256(U256::from(coef_q)));

        let outer_coef_q = (2.0 * SQRT_2_OVER_PI * scale as f64).round() as u64;
        let outer_coef_var = api.constant(CircuitField::<C>::from_u256(U256::from(outer_coef_q)));

        let cross_tolerance = 5u64 * scale;

        let lookup_bits = function_lookup_bits(self.scale_exponent);
        let mut decomposed = DecomposedExpLookup::build::<C, Builder>(
            api,
            lookup_bits,
            scale,
            pow2_u256(self.n_bits - 1)?,
            compute_exp_quantized,
        );

        let signed_bits = |magnitude: u128| (u128::BITS - magnitude.leading_zeros()) as usize + 1;
        let scale_wide = u128::from(scale);
        let x_max = 1u128 << (lookup_bits - 1);
        let x_sq_max = x_max * x_max / scale_wide + 1;
        let coef_x2_max = u128::from(coef_q) * x_sq_max / scale_wide + 1;
        let coef_x3_max = coef_x2_max * x_max / scale_wide + 1;
        let z_max = u128::from(outer_coef_q) * (x_max + coef_x3_max) / scale_wide + 1;

        let mut out_storage: Vec<Variable> = Vec::with_capacity(x_input.len());

        for &x in x_input {
            let hint_out = api.new_hint(GELU_HINT_KEY, &[x, scale_var], 1);
            let y = hint_out[0];

            logup_ctx.range_check_signed::<C, Builder>(api, y, self.n_bits)?;
            logup_ctx.range_check_signed::<C, Builder>(api, x, lookup_bits)?;

            let x_sq = api.mul(x, x);
            let x_sq_div_alpha = div_signed_by_constant::<C, Builder>(
                api,
                logup_ctx,
                x_sq,
                scale,
                signed_bits(x_sq_max),
            )?;

            let coef_x2 = api.mul(coef_var, x_sq_div_alpha);
            let coef_x2_div = div_signed_by_constant::<C, Builder>(
                api,
                logup_ctx,
                coef_x2,
                scale,
                signed_bits(coef_x2_max),
            )?;
            let coef_x3 = api.mul(coef_x2_div, x);
            let coef_x3_div = div_signed_by_constant::<C, Builder>(
                api,
                logup_ctx,
                coef_x3,
                scale,
                signed_bits(coef_x3_max),
            )?;

            let inner = api.add(x, coef_x3_div);
            let z_a2 = api.mul(outer_coef_var, inner);
            let z = div_signed_by_constant::<C, Builder>(
                api,
                logup_ctx,
                z_a2,
                scale,
                signed_bits(z_max),
            )?;

            let neg_z = api.sub(zero_var, z);
            let exp_neg_z = decomposed.verify_exp::<C, Builder>(api, logup_ctx, neg_z)?;

            let denom = api.add(scale_var, exp_neg_z);

            let x_times_scale = api.mul(x, scale_var);
            let lhs = api.mul(y, denom);
            let diff = api.sub(lhs, x_times_scale);
            logup_ctx.range_check_window::<C, Builder>(api, diff, cross_tolerance)?;
            out_storage.push(y);
        }

        if !x_input.is_empty() {
            decomposed.finalize::<C, Builder>(api);
        }

        let result = ArrayD::from_shape_vec(IxDyn(&shape), out_storage).map_err(|_| {
            LayerError::InvalidShape {
                layer: LayerKind::Gelu,
                msg: format!("GeluLayer: cannot reshape result into shape {shape:?}"),
            }
        })?;

        Ok((self.outputs.clone(), result))
    }

    fn build(
        layer: &crate::circuit_functions::utils::onnx_types::ONNXLayer,
        circuit_params: &crate::circuit_functions::utils::onnx_model::CircuitParams,
        _optimization_pattern: crate::circuit_functions::utils::graph_pattern_matching::PatternRegistry,
        _is_rescale: bool,
        _index: usize,
        layer_context: &crate::circuit_functions::utils::build_layers::BuildLayerContext,
    ) -> Result<Box<dyn LayerOp<C, Builder>>, CircuitError> {
        layer
            .inputs
            .first()
            .ok_or_else(|| LayerError::MissingInput {
                layer: LayerKind::Gelu,
                name: "input X".to_string(),
            })?;

        let params = extract_params(layer).ok();
        let default_approximate = "none".to_string();
        let approximate: String = params
            .as_ref()
            .and_then(|p| {
                get_param_or_default(&layer.name, "approximate", p, Some(&default_approximate)).ok()
            })
            .unwrap_or(default_approximate);

        if approximate != "tanh" {
            return Err(LayerError::Other {
                layer: LayerKind::Gelu,
                msg: format!(
                    "Gelu approximate='{approximate}' is not supported in the Expander backend: \
                     only approximate='tanh' is implemented."
                ),
            }
            .into());
        }

        if circuit_params.scale_exponent >= 32 {
            return Err(LayerError::Other {
                layer: LayerKind::Gelu,
                msg: format!(
                    "scale_exponent {} >= 32: scale^2 overflows u64 in GELU polynomial verification",
                    circuit_params.scale_exponent
                ),
            }
            .into());
        }

        let scaling: u64 = 1u64
            .checked_shl(circuit_params.scale_exponent)
            .ok_or_else(|| LayerError::Other {
                layer: LayerKind::Gelu,
                msg: format!(
                    "scale_exponent {} is too large to shift u64",
                    circuit_params.scale_exponent
                ),
            })?;

        Ok(Box::new(Self {
            inputs: layer.inputs.clone(),
            outputs: layer.outputs.clone(),
            n_bits: layer_context.n_bits_for(&layer.name),
            scaling,
            scale_exponent: circuit_params.scale_exponent,
        }))
    }
}
