use std::collections::HashMap;

use ethnum::U256;
use ndarray::{ArrayD, IxDyn};

use expander_compiler::frontend::{CircuitField, Config, FieldArith, RootAPI, Variable};

use crate::circuit_functions::{
    CircuitError,
    gadgets::{
        DecomposedExpLookup,
        function_lookup::decomposed_exp_is_monotone,
        function_lookup_bits,
        range_check::{LogupRangeCheckContext, pow2_u256},
    },
    hints::{exp::compute_exp_quantized, log::LOG_HINT_KEY},
    layers::{LayerError, LayerKind, layer_ops::LayerOp},
    utils::{constants::INPUT, onnx_model::get_input_name},
};

#[derive(Debug)]
pub struct LogLayer {
    inputs: Vec<String>,
    outputs: Vec<String>,
    n_bits: usize,
    scaling: u64,
    scale_exponent: u32,
}

impl LogLayer {
    fn constrain_element<C: Config, Builder: RootAPI<C>>(
        &self,
        api: &mut Builder,
        logup_ctx: &mut LogupRangeCheckContext,
        decomposed: &mut DecomposedExpLookup,
        x: Variable,
        y: Variable,
    ) -> Result<(), CircuitError> {
        let gap_bits = self.n_bits.max(decomposed.output_bits());
        if pow2_u256(gap_bits + 1)? > CircuitField::<C>::MODULUS {
            return Err(LayerError::Other {
                layer: LayerKind::Log,
                msg: format!("bracket width of {gap_bits} bits does not fit the field"),
            }
            .into());
        }
        let one_var = api.constant(CircuitField::<C>::from_u256(U256::ONE));

        logup_ctx.range_check::<C, Builder>(api, x, self.n_bits)?;
        let x_minus_one = api.sub(x, one_var);
        logup_ctx.range_check::<C, Builder>(api, x_minus_one, self.n_bits)?;

        let exp_y = decomposed.verify_exp::<C, Builder>(api, logup_ctx, y)?;
        let y_prev = api.sub(y, one_var);
        let exp_y_prev = decomposed.verify_exp::<C, Builder>(api, logup_ctx, y_prev)?;

        let above = api.sub(exp_y, x);
        logup_ctx.range_check::<C, Builder>(api, above, gap_bits)?;
        let below = api.sub(x_minus_one, exp_y_prev);
        logup_ctx.range_check::<C, Builder>(api, below, gap_bits)?;
        Ok(())
    }
}

impl<C: Config, Builder: RootAPI<C>> LayerOp<C, Builder> for LogLayer {
    #[allow(clippy::cast_possible_truncation)]
    fn apply(
        &self,
        api: &mut Builder,
        logup_ctx: &mut LogupRangeCheckContext,
        input: &HashMap<String, ArrayD<Variable>>,
    ) -> Result<(Vec<String>, ArrayD<Variable>), CircuitError> {
        let x_name = get_input_name(&self.inputs, 0, LayerKind::Log, INPUT)?;
        let x_input = input.get(x_name).ok_or_else(|| LayerError::MissingInput {
            layer: LayerKind::Log,
            name: x_name.to_string(),
        })?;

        let shape = x_input.shape().to_vec();
        let scale_var = api.constant(CircuitField::<C>::from_u256(U256::from(self.scaling)));

        let lookup_bits = function_lookup_bits(self.scale_exponent);
        let mut decomposed = DecomposedExpLookup::build::<C, Builder>(
            api,
            lookup_bits,
            self.scaling,
            U256::from(self.scaling),
            compute_exp_quantized,
        );

        let mut out_storage: Vec<Variable> = Vec::with_capacity(x_input.len());

        for &x in x_input {
            let hint_out = api.new_hint(LOG_HINT_KEY, &[x, scale_var], 1);
            let y = hint_out[0];
            self.constrain_element(api, logup_ctx, &mut decomposed, x, y)?;
            out_storage.push(y);
        }

        if !x_input.is_empty() {
            decomposed.finalize::<C, Builder>(api);
        }

        let result = ArrayD::from_shape_vec(IxDyn(&shape), out_storage).map_err(|_| {
            LayerError::InvalidShape {
                layer: LayerKind::Log,
                msg: format!("LogLayer: cannot reshape result into shape {shape:?}"),
            }
        })?;

        Ok((self.outputs.clone(), result))
    }

    #[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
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
                layer: LayerKind::Log,
                name: "input X".to_string(),
            })?;

        if circuit_params.scale_exponent >= 32 {
            return Err(LayerError::Other {
                layer: LayerKind::Log,
                msg: format!(
                    "scale_exponent {} is too large (must be < 32)",
                    circuit_params.scale_exponent
                ),
            }
            .into());
        }

        let n_bits = layer_context.n_bits_for(&layer.name);
        let scaling: u64 = 1u64
            .checked_shl(circuit_params.scale_exponent)
            .ok_or_else(|| LayerError::Other {
                layer: LayerKind::Log,
                msg: format!(
                    "scale_exponent {} is too large to shift u64",
                    circuit_params.scale_exponent
                ),
            })?;

        let lookup_bits = function_lookup_bits(circuit_params.scale_exponent);
        let max_lookup = 1i64 << (lookup_bits - 1);
        let worst_y = (scaling as f64 * (scaling as f64).ln()).ceil() as i64;
        if worst_y >= max_lookup {
            return Err(LayerError::Other {
                layer: LayerKind::Log,
                msg: format!(
                    "scale_exponent {}: worst-case |y_q| = {worst_y} exceeds \
                     DecomposedExpLookup signed range [-{max_lookup}, {max_lookup})",
                    circuit_params.scale_exponent
                ),
            }
            .into());
        }

        if !decomposed_exp_is_monotone(lookup_bits, scaling, compute_exp_quantized) {
            return Err(LayerError::Other {
                layer: LayerKind::Log,
                msg: format!(
                    "scale_exponent {}: the exp lookup is not monotone, so the log output is not unique",
                    circuit_params.scale_exponent
                ),
            }
            .into());
        }

        Ok(Box::new(Self {
            inputs: layer.inputs.clone(),
            outputs: layer.outputs.clone(),
            n_bits,
            scaling,
            scale_exponent: circuit_params.scale_exponent,
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::circuit_functions::gadgets::test_support::{Cfg, Dbg, run_gadget, signed};
    use crate::circuit_functions::hints::log::compute_log_quantized;

    const SCALE_EXPONENT: u32 = 18;
    const SCALE: u64 = 1 << SCALE_EXPONENT;

    fn run_log(x_q: i64, y_offset: i64) {
        run_gadget(|api, ctx| {
            let layer = LogLayer {
                inputs: vec!["x".to_string()],
                outputs: vec!["y".to_string()],
                n_bits: 31,
                scaling: SCALE,
                scale_exponent: SCALE_EXPONENT,
            };
            let x = signed(api, x_q);
            let y = signed(api, compute_log_quantized(x_q, SCALE) + y_offset);
            let lookup_bits = function_lookup_bits(SCALE_EXPONENT);
            let mut decomposed = DecomposedExpLookup::build::<Cfg, Dbg>(
                api,
                lookup_bits,
                SCALE,
                U256::from(SCALE),
                compute_exp_quantized,
            );
            layer
                .constrain_element(api, ctx, &mut decomposed, x, y)
                .unwrap();
            decomposed.finalize::<Cfg, Dbg>(api);
        });
    }

    #[test]
    fn lookup_monotone_at_default_scale_only() {
        let monotone = |exponent: u32| {
            decomposed_exp_is_monotone(
                function_lookup_bits(exponent),
                1 << exponent,
                compute_exp_quantized,
            )
        };
        assert!(monotone(SCALE_EXPONENT));
        assert!(!monotone(5));
    }

    #[test]
    fn exact_log_accepted() {
        for x_q in [1, 3, 26, 2500, 131_072, 262_144, 1_000_000, 60_000_000] {
            run_log(x_q, 0);
        }
    }

    #[test]
    #[should_panic]
    fn log_one_unit_high_rejected_above_one() {
        run_log(1_000_000, 1);
    }

    #[test]
    #[should_panic]
    fn log_one_unit_low_rejected_above_one() {
        run_log(1_000_000, -1);
    }

    #[test]
    #[should_panic]
    fn far_negative_log_rejected_for_small_input() {
        run_log(2, -2_000_000);
    }

    #[test]
    #[should_panic]
    fn zero_input_rejected() {
        run_log(0, 0);
    }
}
