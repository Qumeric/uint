//! Bindings to the OpenVM 256-bit integer instructions.
//!
//! The OpenVM zkVM proves a 256-bit arithmetic operation in a single
//! instruction. Guest code reaches those instructions through `extern "C"`
//! shims taking pointers to 32-byte little-endian operands, which is exactly
//! the layout of `Uint<256, 4>`, so the wrappers below hand the instruction the
//! limbs in place instead of open-coding limb arithmetic.
//!
//! The shims live in the `openvm-bigint-guest` crate; a binary linking this
//! module must depend on it with its intrinsics exported. Only the
//! `riscv64im-unknown-openvm-elf` target provides them, which is why this is
//! gated on the target OS rather than the architecture: a plain RISC-V target
//! would fail to link. The `openvm_intrinsics` cfg opts such a target in
//! anyway, which is how the bindings are compiled and inspected without the
//! OpenVM toolchain.
//!
//! Not every operation with an instruction behind it belongs here. The
//! instructions address memory, while the `Uint` methods take their operands by
//! value, so LLVM has to spill both operands and the result to stack slots that
//! the instruction can point at — about twenty loads and stores that the
//! portable limb code does not pay. That overhead is worth it for a 256-bit
//! multiply or a variable shift, and it is not worth it for addition,
//! subtraction, or the bitwise operations, whose portable form is a handful of
//! register operations. Comparison escapes the overhead entirely, because those
//! operands arrive as references already.

use core::{cmp::Ordering, mem::MaybeUninit};

use crate::Uint;

/// Width of the operands the instructions act on.
const INTRINSIC_BITS: usize = 256;

/// Number of limbs at that width.
const INTRINSIC_LIMBS: usize = 4;

/// Whether the instructions apply to `Uint<BITS, LIMBS>`.
///
/// This is a compile-time constant per instantiation, so a call site guarded by
/// it keeps every other width on the portable path with no branch left behind.
#[inline(always)]
pub(crate) const fn is_u256<const BITS: usize, const LIMBS: usize>() -> bool {
    BITS == INTRINSIC_BITS && LIMBS == INTRINSIC_LIMBS
}

unsafe extern "C" {
    fn zkvm_u256_wrapping_mul_impl(result: *mut u8, a: *const u8, b: *const u8);
    fn zkvm_u256_wrapping_shl_impl(result: *mut u8, a: *const u8, b: *const u8);
    fn zkvm_u256_wrapping_shr_impl(result: *mut u8, a: *const u8, b: *const u8);
    fn zkvm_u256_arithmetic_shr_impl(result: *mut u8, a: *const u8, b: *const u8);
    fn zkvm_u256_cmp_impl(a: *const u8, b: *const u8) -> Ordering;
}

/// Applies a two-operand instruction to the values at `a` and `b`.
///
/// # Safety
///
/// `a` and `b` must each point to 32 readable bytes at 4-byte alignment, and
/// [`is_u256`] must hold for `BITS` and `LIMBS` so that the result is the width
/// the instruction writes.
///
/// `op` is taken by value only because every caller is `#[inline(always)]`,
/// which leaves the callee a direct call rather than an indirect one.
#[inline(always)]
unsafe fn apply<const BITS: usize, const LIMBS: usize>(
    a: *const u64,
    b: *const u64,
    op: unsafe extern "C" fn(*mut u8, *const u8, *const u8),
) -> Uint<BITS, LIMBS> {
    let mut result = MaybeUninit::<[u64; LIMBS]>::uninit();
    // SAFETY: `is_u256` makes the result the 32 bytes the instruction addresses,
    // and `u64` alignment exceeds the 4 bytes it requires. All 256 bits are
    // written, so the result is initialized on return, and at this width every
    // bit pattern is a valid `Uint`.
    unsafe {
        op(result.as_mut_ptr().cast(), a.cast(), b.cast());
        Uint::from_limbs(result.assume_init())
    }
}

/// Computes the low 256 bits of `a * b`.
///
/// # Safety
///
/// [`is_u256`] must hold for `BITS` and `LIMBS`.
#[inline(always)]
pub(crate) unsafe fn wrapping_mul<const BITS: usize, const LIMBS: usize>(
    a: &Uint<BITS, LIMBS>,
    b: &Uint<BITS, LIMBS>,
) -> Uint<BITS, LIMBS> {
    debug_assert!(is_u256::<BITS, LIMBS>());
    // SAFETY: both operands are `Uint`s of the width the caller guarantees.
    unsafe {
        apply(
            a.as_limbs().as_ptr(),
            b.as_limbs().as_ptr(),
            zkvm_u256_wrapping_mul_impl,
        )
    }
}

/// Generates a wrapper per shift instruction.
///
/// A shift instruction consumes only the low byte of its second operand, so
/// amounts of 256 or more would wrap around and have to be resolved before it
/// runs. `$saturated` is the result once every value bit has been shifted out.
macro_rules! shift_ops {
    ($(
        $(#[$attr:meta])*
        fn $name:ident = $sym:ident, saturated = |$a:ident| $saturated:expr;
    )*) => {$(
        $(#[$attr])*
        ///
        /// # Safety
        ///
        /// [`is_u256`] must hold for `BITS` and `LIMBS`.
        #[inline(always)]
        pub(crate) unsafe fn $name<const BITS: usize, const LIMBS: usize>(
            $a: &Uint<BITS, LIMBS>,
            rhs: usize,
        ) -> Uint<BITS, LIMBS> {
            debug_assert!(is_u256::<BITS, LIMBS>());
            if rhs >= INTRINSIC_BITS {
                return $saturated;
            }
            // The instruction loads its whole second operand, so all four limbs of the shift
            // amount have to be initialized even though only the low byte is read.
            let rhs = [rhs as u64, 0, 0, 0];
            // SAFETY: the first operand is a `Uint` of the width the caller guarantees, and the
            // shift amount is 32 bytes of initialized, `u64`-aligned stack.
            unsafe { apply($a.as_limbs().as_ptr(), rhs.as_ptr(), $sym) }
        }
    )*};
}

shift_ops! {
    /// Computes `a << rhs`, discarding the bits shifted past 2^256.
    fn wrapping_shl = zkvm_u256_wrapping_shl_impl, saturated = |a| Uint::ZERO;

    /// Computes `a >> rhs`, filling with zeros.
    fn wrapping_shr = zkvm_u256_wrapping_shr_impl, saturated = |a| Uint::ZERO;

    /// Computes `a >> rhs`, filling with the sign bit.
    fn arithmetic_shr = zkvm_u256_arithmetic_shr_impl, saturated = |a| {
        // Shifting out every value bit extends the sign over the whole width.
        if a.bit(INTRINSIC_BITS - 1) { Uint::MAX } else { Uint::ZERO }
    };
}

/// Compares `a` and `b` as unsigned integers.
///
/// # Safety
///
/// [`is_u256`] must hold for `BITS` and `LIMBS`.
#[inline(always)]
pub(crate) unsafe fn cmp<const BITS: usize, const LIMBS: usize>(
    a: &Uint<BITS, LIMBS>,
    b: &Uint<BITS, LIMBS>,
) -> Ordering {
    debug_assert!(is_u256::<BITS, LIMBS>());
    // SAFETY: both operands are `Uint`s of the width the caller guarantees, so each
    // is the 32 bytes the instruction reads, and `u64` alignment exceeds the 4
    // bytes it requires.
    unsafe { zkvm_u256_cmp_impl(a.as_limbs().as_ptr().cast(), b.as_limbs().as_ptr().cast()) }
}
