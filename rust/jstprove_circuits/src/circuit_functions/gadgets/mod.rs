//! Public gadget API for circuit construction.
//!
//! Re-exports all constraint-enforcing gadgets used by layers.

pub mod autotuner;
pub mod chunk_table;
pub mod euclidean_division;
pub mod function_lookup;
pub mod linear_algebra;
pub mod max_min_clip;
pub mod range_check;

pub use function_lookup::{
    DecomposedExpLookup, FunctionLookupTable, function_lookup_bits, i64_to_field,
};
pub use max_min_clip::{
    ShiftRangeContext, constrained_clip, constrained_max, constrained_max_2, constrained_min,
    constrained_min_2, constrained_relu,
};
pub use range_check::{
    DEFAULT_LOGUP_CHUNK_BITS, LogupRangeCheckContext, constrained_reconstruct_from_bits,
    logup_range_check_pow2_unsigned, range_check_pow2_unsigned,
};

#[cfg(test)]
pub(crate) mod test_support {
    use expander_compiler::frontend::{
        BasicAPI, CircuitField, FieldArith, GoldilocksConfig, Variable,
        extra::{DebugBuilder, HintRegistry},
    };

    use super::{LogupRangeCheckContext, function_lookup::i64_to_field};
    use crate::circuit_functions::hints::build_logup_hint_registry;

    pub type Cfg = GoldilocksConfig;
    pub type Dbg = DebugBuilder<Cfg, HintRegistry<CircuitField<Cfg>>>;

    pub fn run_gadget<T>(f: impl FnOnce(&mut Dbg, &mut LogupRangeCheckContext) -> T) -> T {
        let (mut api, _, _) = Dbg::new(
            vec![],
            vec![],
            build_logup_hint_registry::<CircuitField<Cfg>>(),
        );
        let mut ctx = LogupRangeCheckContext::new_default();
        ctx.init::<Cfg, Dbg>(&mut api);
        let out = f(&mut api, &mut ctx);
        ctx.finalize::<Cfg, Dbg>(&mut api);
        out
    }

    pub fn signed(api: &mut Dbg, v: i64) -> Variable {
        api.constant(i64_to_field::<Cfg>(v))
    }

    pub fn read_signed(api: &mut Dbg, v: Variable) -> i64 {
        let value = api
            .constant_value(v)
            .expect("debug builder holds every value");
        let modulus = CircuitField::<Cfg>::MODULUS;
        let raw = value.to_u256();
        if raw > modulus >> 1 {
            -i64::try_from(modulus - raw).expect("negative value fits i64")
        } else {
            i64::try_from(raw).expect("positive value fits i64")
        }
    }
}
