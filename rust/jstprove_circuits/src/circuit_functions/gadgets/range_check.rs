//! Range-check gadgets for fixed-point arithmetic:
//! - generic bit-decomposition-based range check,
//! - LogUp-based range check with sharable context,
//! - helper gadget for reconstructing integers from boolean bitstrings.

/// External crate imports
use circuit_std_rs::logup::LogUpRangeProofTable;
use ethnum::U256;

/// `ExpanderCompilerCollection` imports
use expander_compiler::frontend::{CircuitField, Config, FieldArith, RootAPI, Variable};

/// Internal crate imports
use crate::circuit_functions::CircuitError;
use crate::circuit_functions::utils::UtilsError;

// Unconstrained bit-decomp helper
use crate::circuit_functions::hints::unconstrained_to_bits;

// -----------------------------------------------------------------------------
// FUNCTION: constrained_reconstruct_from_bits
// -----------------------------------------------------------------------------

/// Enforces that each element of a little-endian bitstring is in {0,1} and
/// reconstructs the corresponding integer as a circuit variable.
///
/// # Overview
/// Given a slice of variables:
///     [b_0, b_1, ..., b_{n-1}]
/// representing a bitstring in little-endian order, this gadget:
///
/// 1. Enforces b_i in {0,1} using api.assert_is_bool(b_i).
/// 2. Computes the weighted sum:
///        recon = sum_{i=0}^{n-1} b_i * 2^i
///    inside the circuit.
///
/// This function only validates Booleanity of the bits and reconstructs the
/// implied integer. Callers typically assert value == recon separately to
/// enforce consistency.
///
/// Supports bitstrings up to 256 bits (bit indices 0..=255, since the
/// maximum power-of-two exponent representable in `U256` is 255). Callers
/// are responsible for ensuring that the reconstructed value fits within
/// the circuit field modulus.
///
/// # Arguments
/// - api: mutable reference to a circuit builder implementing RootAPI<C>.
/// - least_significant_bits: slice [b_0, ..., b_{n-1}].
///
/// # Errors
/// - UtilsError::ValueTooLarge if the bitstring length exceeds 256.
///
/// # Returns
/// A Variable encoding sum_{i} b_i * 2^i.
///
/// # Example
/// ```ignore
/// bits = [1, 1, 0, 1]
/// recon = 1*2^0 + 1*2^1 + 0*2^2 + 1*2^3 = 11
/// ```
pub fn constrained_reconstruct_from_bits<C: Config, Builder: RootAPI<C>>(
    api: &mut Builder,
    least_significant_bits: &[Variable],
) -> Result<Variable, CircuitError> {
    if least_significant_bits.len() > 256 {
        return Err(UtilsError::ValueTooLarge {
            value: least_significant_bits.len(),
            max: 256,
        }
        .into());
    }

    let mut reconstructed = api.constant(0u32);

    for (i, &bit) in least_significant_bits.iter().enumerate() {
        api.assert_is_bool(bit);

        #[allow(clippy::cast_possible_truncation)]
        let weight = U256::ONE << (i as u32);
        let weight_const = api.constant(CircuitField::<C>::from_u256(weight));
        let term = api.mul(weight_const, bit);
        reconstructed = api.add(reconstructed, term);
    }

    Ok(reconstructed)
}

// -----------------------------------------------------------------------------
// FUNCTION: range_check_pow2_unsigned
// -----------------------------------------------------------------------------

/// Enforces that `value` lies in the interval [0, 2^{n_bits} - 1], using a
/// bit-decomposition and equality check.
///
/// # Overview
/// This gadget performs:
///
/// 1. bits = unconstrained_to_bits(api, value, n_bits)
/// 2. recon = constrained_reconstruct_from_bits(api, bits)
/// 3. api.assert_is_equal(value, recon)
///
/// If the field modulus is greater than 2^{n_bits}, these constraints enforce
/// that `value` is exactly the integer represented by the bitstring.
///
/// The returned bits may be reused by the caller.
///
/// # Arguments
/// - api: circuit builder.
/// - value: field element to be range constrained.
/// - n_bits: number of unsigned bits.
///
/// # Errors
/// - Propagates errors from unconstrained_to_bits.
/// - Propagates errors from constrained_reconstruct_from_bits.
///
/// # Returns
/// Vector of bits [b_0, ..., b_{n-1}] in little-endian order.
///
/// # Example
/// ```ignore
/// bits = range_check_pow2_unsigned(api, x, 8)
/// lsb = bits[0]
/// msb = bits[7]
/// ```
pub fn range_check_pow2_unsigned<C: Config, Builder: RootAPI<C>>(
    api: &mut Builder,
    value: Variable,
    n_bits: usize,
) -> Result<Vec<Variable>, CircuitError> {
    // 1) Bit-decompose value into n_bits bits
    let bits = unconstrained_to_bits(api, value, n_bits)?;

    // 2) Enforce bits are {0,1} and reconstruct
    let recon = constrained_reconstruct_from_bits(api, &bits)?;

    // 3) Enforce equality value == recon
    api.assert_is_equal(value, recon);

    Ok(bits)
}

// -----------------------------------------------------------------------------
// CONSTANT: DEFAULT_LOGUP_CHUNK_BITS
// -----------------------------------------------------------------------------

/// Default number of bits per LogUp digit.
///
/// In LogUp-based range proofs, an n-bit value is decomposed into digits in
/// base 2^{chunk_bits}. Each digit is looked up in a table of size
/// 2^{chunk_bits}. Increasing chunk_bits reduces the number of digits but
/// increases table size.
///
/// A width of 12 yields a 4096-row table and reduces queries per
/// rescaled element from 11 (at chunk=10) to 10 for BN254 circuits
/// (kappa=18, s=63). The 2^12 row count aligns well with GKR
/// power-of-two layer quantization, producing smaller compiled
/// circuits than both the 10-bit and 11-bit alternatives.
pub const DEFAULT_LOGUP_CHUNK_BITS: usize = 12;

// -----------------------------------------------------------------------------
// STRUCT: LogupRangeCheckContext
// -----------------------------------------------------------------------------

/// Context object for amortized LogUp range checks.
///
/// A single LogUpRangeCheckContext allows many values to be range-checked
/// against a shared LogUp table, which is more efficient than performing
/// separate one-shot checks.
///
/// Fields:
/// - chunk_bits: number of bits per LogUp digit.
/// - table: underlying LogUpRangeProofTable containing 2^{chunk_bits} rows.
///
/// Typical usage:
///
/// ```ignore
/// let mut ctx = LogupRangeCheckContext::new_default();
/// ctx.init(api);
/// ctx.range_check(api, v1, n1)?;
/// ctx.range_check(api, v2, n2)?;
/// ...
/// ctx.finalize(api);
/// ```
pub struct LogupRangeCheckContext {
    pub chunk_bits: usize,
    pub table: LogUpRangeProofTable,
}

/// # Errors
///
/// Returns `CircuitError` if `exponent` is 256 or more.
pub fn pow2_u256(exponent: usize) -> Result<U256, CircuitError> {
    u32::try_from(exponent)
        .ok()
        .filter(|&e| e < U256::BITS)
        .map(|e| U256::ONE << e)
        .ok_or_else(|| CircuitError::Other(format!("2^{exponent} exceeds U256")))
}

impl LogupRangeCheckContext {
    /// Create a context with user-specified `chunk_bits`.
    ///
    /// `chunk_bits` determines the table size (`2^{chunk_bits}`) and the number
    /// of digits used to encode a value. Must satisfy `1 <= chunk_bits <= 128`.
    ///
    /// # Panics
    ///
    /// Panics if `chunk_bits` is 0 or greater than 128.
    #[must_use]
    pub fn new(chunk_bits: usize) -> Self {
        assert!(
            chunk_bits > 0 && chunk_bits <= 128,
            "LogupRangeCheckContext: chunk_bits must be in 1..=128"
        );

        Self {
            chunk_bits,
            table: LogUpRangeProofTable::new(chunk_bits),
        }
    }

    /// Create a context using `DEFAULT_LOGUP_CHUNK_BITS`.
    ///
    /// This is recommended unless you need to adjust `LogUp` performance trade-offs.
    #[must_use]
    pub fn new_default() -> Self {
        Self::new(DEFAULT_LOGUP_CHUNK_BITS)
    }

    /// Initialize the LogUp table with all valid digit values.
    ///
    /// Must be called once before calling range_check.
    pub fn init<C: Config, B: RootAPI<C>>(&mut self, api: &mut B) {
        self.table.initial::<C, B>(api);
    }

    /// Add a `LogUp`-based range check: enforce `value` in
    /// the interval `[0, 2^{n_bits} - 1]`.
    ///
    /// This method:
    /// - splits `value` into base-`2^{chunk_bits}` digits,
    /// - adds those digits as queries into the shared `LogUp` table.
    ///
    /// It does **not** call `finalize`; you must call [`finalize`] once after
    /// all calls to `range_check` to enforce the global consistency constraint.
    ///
    /// # Errors
    ///
    /// - Returns `CircuitError` if `n_bits == 0`.
    /// - Returns `CircuitError` if `n_bits > 128` (current safety bound).
    pub fn range_check<C: Config, B: RootAPI<C>>(
        &mut self,
        api: &mut B,
        value: Variable,
        n_bits: usize,
    ) -> Result<(), CircuitError> {
        if n_bits == 0 {
            return Err(CircuitError::Other(
                "logup_range_check_pow2_unsigned: n_bits must be > 0".into(),
            ));
        }

        if n_bits > 128 {
            return Err(CircuitError::Other(
                "logup_range_check_pow2_unsigned: n_bits > 128 not supported yet".into(),
            ));
        }

        // Delegate to the Expander LogUp implementation.
        // This adds the appropriate digits as queries to the shared table.
        self.table.rangeproof::<C, B>(api, value, n_bits);

        Ok(())
    }

    /// # Errors
    ///
    /// Returns `CircuitError` if `n_bits` is outside `1..=128`.
    pub fn range_check_signed<C: Config, B: RootAPI<C>>(
        &mut self,
        api: &mut B,
        value: Variable,
        n_bits: usize,
    ) -> Result<(), CircuitError> {
        if n_bits == 0 || n_bits > 128 {
            return Err(CircuitError::Other(format!(
                "range_check_signed: n_bits={n_bits} outside 1..=128"
            )));
        }
        let offset = api.constant(CircuitField::<C>::from_u256(pow2_u256(n_bits - 1)?));
        let shifted = api.add(value, offset);
        self.range_check::<C, B>(api, shifted, n_bits)
    }

    /// # Errors
    ///
    /// Returns `CircuitError` if `2 * tolerance` overflows `u64`, the window does
    /// not fit the field, or a range check fails to register.
    pub fn range_check_window<C: Config, B: RootAPI<C>>(
        &mut self,
        api: &mut B,
        diff: Variable,
        tolerance: u64,
    ) -> Result<(), CircuitError> {
        let span = tolerance.checked_mul(2).ok_or_else(|| {
            CircuitError::Other(format!("range_check_window: 2 * {tolerance} overflows u64"))
        })?;
        if span == 0 {
            api.assert_is_zero(diff);
            return Ok(());
        }
        let bits = (u64::BITS - span.leading_zeros()) as usize;
        if pow2_u256(bits + 1)? > CircuitField::<C>::MODULUS {
            return Err(CircuitError::Other(format!(
                "range_check_window: tolerance {tolerance} is too large for the field"
            )));
        }
        let tolerance_var = api.constant(CircuitField::<C>::from_u256(U256::from(tolerance)));
        let lower = api.add(diff, tolerance_var);
        self.range_check::<C, B>(api, lower, bits)?;
        let upper = api.sub(tolerance_var, diff);
        self.range_check::<C, B>(api, upper, bits)
    }

    /// Finalize all accumulated LogUp queries and enforce the global consistency
    /// constraint. Must be called exactly once after all range_check calls.
    pub fn finalize<C: Config, B: RootAPI<C>>(&mut self, api: &mut B) {
        self.table.final_check::<C, B>(api);
    }
}

// -----------------------------------------------------------------------------
// FUNCTION: logup_range_check_pow2_unsigned
// -----------------------------------------------------------------------------

/// One-shot helper that uses a fresh `LogUp` table for a single range-check.
///
/// Internally:
/// - builds a `LogupRangeCheckContext` with the default chunk size,
/// - initializes the table,
/// - adds one range-check for `value` with `n_bits`,
/// - runs `finalize` to enforce the `LogUp` consistency.
///
/// # Errors
///
/// - Propagates any `CircuitError` returned by
///   [`LogupRangeCheckContext::range_check`].
pub fn logup_range_check_pow2_unsigned<C: Config, B: RootAPI<C>>(
    api: &mut B,
    value: Variable,
    n_bits: usize,
) -> Result<(), CircuitError> {
    let mut ctx = LogupRangeCheckContext::new_default();

    ctx.init::<C, B>(api);
    ctx.range_check::<C, B>(api, value, n_bits)?;
    ctx.finalize::<C, B>(api);

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn queries_per_element(
        remainder_bits: usize,
        quotient_bits: usize,
        chunk_bits: usize,
    ) -> usize {
        LogUpRangeProofTable::query_count(remainder_bits, chunk_bits)
            + LogUpRangeProofTable::query_count(quotient_bits, chunk_bits)
    }

    #[test]
    fn default_chunk_bits_is_12() {
        assert_eq!(DEFAULT_LOGUP_CHUNK_BITS, 12);
    }

    #[test]
    fn queries_per_element_decreases_with_larger_chunks() {
        let q10 = queries_per_element(18, 64, 10);
        let q12 = queries_per_element(18, 64, 12);
        let q14 = queries_per_element(18, 64, 14);
        assert!(q10 > q12, "q10={q10} should exceed q12={q12}");
        assert!(q12 > q14, "q12={q12} should exceed q14={q14}");
    }

    #[test]
    fn queries_per_element_bn254_typical() {
        assert_eq!(queries_per_element(18, 64, 10), 11);
        assert_eq!(queries_per_element(18, 64, 12), 10);
        assert_eq!(queries_per_element(18, 64, 14), 9);
    }

    #[test]
    fn chunk_table_bn254_returns_default() {
        assert_eq!(
            super::super::chunk_table::lookup(18, 64, 6_500),
            DEFAULT_LOGUP_CHUNK_BITS
        );
    }

    #[test]
    fn chunk_table_goldilocks_returns_default() {
        assert_eq!(
            super::super::chunk_table::lookup(18, 31, 5_000),
            DEFAULT_LOGUP_CHUNK_BITS
        );
    }

    #[test]
    fn chunk_table_unknown_kappa_returns_default() {
        assert_eq!(
            super::super::chunk_table::lookup(22, 64, 1_000),
            DEFAULT_LOGUP_CHUNK_BITS
        );
    }

    use crate::circuit_functions::gadgets::test_support::{Cfg, Dbg, run_gadget, signed};

    fn window(diff: i64, tolerance: u64) {
        run_gadget(|api, ctx| {
            let d = signed(api, diff);
            ctx.range_check_window::<Cfg, Dbg>(api, d, tolerance)
                .expect("window registers");
        });
    }

    fn signed_range(value: i64, n_bits: usize) {
        run_gadget(|api, ctx| {
            let v = signed(api, value);
            ctx.range_check_signed::<Cfg, Dbg>(api, v, n_bits)
                .expect("signed range registers");
        });
    }

    #[test]
    fn window_accepts_both_edges() {
        for diff in [-1280, -1, 0, 1, 1280] {
            window(diff, 1280);
        }
    }

    #[test]
    #[should_panic]
    fn window_rejects_above_tolerance() {
        window(1281, 1280);
    }

    #[test]
    #[should_panic]
    fn window_rejects_below_tolerance() {
        window(-1281, 1280);
    }

    #[test]
    #[should_panic]
    fn window_rejects_offset_inside_old_one_sided_span() {
        window(9 * 256, 5 * 256);
    }

    #[test]
    #[should_panic]
    fn zero_window_rejects_nonzero() {
        window(1, 0);
    }

    #[test]
    fn signed_range_accepts_both_edges() {
        for value in [-(1 << 15), -1, 0, 1, (1 << 15) - 1] {
            signed_range(value, 16);
        }
    }

    #[test]
    #[should_panic]
    fn signed_range_rejects_above() {
        signed_range(1 << 15, 16);
    }

    #[test]
    #[should_panic]
    fn signed_range_rejects_below() {
        signed_range(-(1 << 15) - 1, 16);
    }
}
