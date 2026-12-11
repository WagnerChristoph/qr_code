"""Finite-field and polynomial arithmetic used by Reed–Solomon coding."""

from collections.abc import Sequence
from numbers import Integral
from typing import Iterable, Self

import numpy as np


class GF2n:
    """Class modeling a Galois field GF(2^n), i.e. a field create by the polynomials over
    the Galois field GF(2) modulo a irreducable polynomial of degree n.
    Contains optimized implementation of common field operations.
    """
    def __init__(self, p: int, generator: int) -> None:
        self._p: int = p  # the irreducible polynomial defining this field
        self._n: int = self.deg(p)  # degree of the irreducible polynomial
        # the cardinality of this field is therefore 2^n
        # a generator in this field (used e.g. for inverse calculation),
        # also called a (2^n - 1)-th primitive root of unity/element
        # (the increasing powers g^e generate all 2^n -1 distinct elements of this field)
        self._g: int = generator  # a primitive element (primitive root of unity) of this field that is used for fast multiplication

        self._field_size: int = 1 << self._n
        # lookup tables:
        # exponent lookup table for the generator (g^k = _exp_table[k])
        # note: even though there are only 255 possible non-zero results of g^k for k=1...
        # for conformity, this table is also 256 elements long
        self._exp_table: np.ndarray = np.zeros(self._field_size, dtype=int)
        # discrete logorithm table for the generator (as base) (inverse of the exp table)
        # c = log_g(k) = _log_table[k] =>g^c = k
        self._log_table: np.ndarray = np.zeros(self._field_size, dtype=int)
        # multiplicative inverse lookup table
        self._inv_table: np.ndarray = np.zeros(self._field_size, dtype=int)

        self._generate_tables()

    def __str__(self) -> str:
        return f"GF(2^{self.n}, {self._p})"

    def __repr__(self) -> str:
        return f"GF2n({self._p}, {self._g})"

    def __eq__(self, value: object) -> bool:
        if isinstance(value, GF2n):
            return self._p == value._p and self._g == value._g
        return NotImplemented

    @property
    def n(self) -> int:
        return self._n

    def _generate_tables(self):
        # populate the lookup tables
        max_exp: int = self._field_size - 1


        val: int = 1
        # iterate only up and including 2^n - 2,
        # as g^(2^n - 1) would be again 1 and overwrite log[1] = 0 with log[1] = 2^n - 1
        for e in range(max_exp):
            self._exp_table[e] = val
            self._log_table[val] = e  # simply the inverse of the exp table
            # sanity check for a truly primitive element (is only 1 for exponents mod 2^n-1 = 0)
            if val == 1 and e % max_exp:
                raise ValueError("not a generator")
            val = self.mul(val, self._g)  # increase exponent by 1 by multiplying with the generator
        # fill the last slot (at 2^n - 1) of the exp table manually
        self._exp_table[max_exp] = val


        # calculate the inverses
        # as (Fermat Littles Theorem) g^(2^n - 1) = 1,
        # g^k * g^(2^n -k) - k = 1
        # so the inverse of g^k is at g^(2^n -k)
        for i in range(1, self._field_size):
            # find the inverse of i:
            # using the log table, find out which power k of g is equivalent to i: i = g^k
            # the lookup g^(2^n -1) - k
            self._inv_table[i] = self._exp_table[max_exp - self._log_table[i]]


    def deg(self, v: int) -> int:
        return v.bit_length() -1

    def add(self, a: int, b: int) -> int:
        if not ((0 <= a < self._field_size) and (0 <= b < self._field_size)):
            raise ValueError("invalid field element")
        return a ^ b

    # multiplication using the log/exp lookup tables
    # as every field element can be expressed as a power of the primitive/generator element
    # multiplication is a simple addition of the exponents (mod the field size-1)
    def mul_fast(self, a: int, b: int) -> int:

        if not ((0 <= a < self._field_size) and (0 <= b < self._field_size)):
            raise ValueError("invalid field element")

        if a == 0 or b == 0:
            return 0
        
        return int(self._exp_table[(self._log_table[a] + self._log_table[b]) % (self._field_size - 1)])

    # multiplication through shift-and-add
    def mul(self, a: int, b: int) -> int:

        if not ((0 <= a < self._field_size) and (0 <= b < self._field_size)):
            raise ValueError("invalid field element")

        if a == 0 or b == 0:
            return 0

        msb_mask: int = 1 << (self._n - 1)  # mask for the highest permissible bit of field elements

        # a and b have at all times degree < n

        r: int = 0
        while b > 0:
            # if current LSB of b is set, add the current multiple of a
            if b & 0x01:
                r ^= a

            # check before shifting whether a will exceed the max permissible degree
            msb_set: bool = bool(a & msb_mask)

            # multiply a by 'x' (x2)
            # to calculate its multiple of the next b bit's value (may increase a's degree by 1)
            a <<= 1

            # iterative modulo-p reduction:
            # since the modulo operation is linear, applying it iteratively is equivalent
            # to applying it to the result at the end
            # if the degree of the new multiple of a is n and therefore exceeds the max permissible degree (n-1),
            # reduce it (by at least 1 degree) by calculating a%p
            # XORing with the irreducible polynomial is equivalent as %p, since the n-th bits cancel themselves out
            # and since the modulo operator means in essence to subtract multiples of the irreducible polynomial
            # until the remainder has a degree less than n
            if msb_set:
                a ^= self._p
            b >>= 1  # advance to next bit
        return r
    
    def divmod(self, a: int, b: int) -> tuple[int, int]:
        # calculates a // b, a % b

        q: int = 0
        deg_a: int = self.deg(a)
        deg_b: int = self.deg(b)

        if not b:
            raise ZeroDivisionError("cannot divide by 0")

        if deg_a < deg_b:
            return 0, a

        while deg_a >= deg_b:
            # as opposed to regular polynomial division, in GF(2^n), it is always known
            # how often a divisor 'fits' in the dividend (since therer are no borrows/carries),
            # and so it is sufficient to just simply align the divisor
            #
            # as the highest degree is defined by the position of the highest bit set,
            # we can calculate the amount by which the divisor needs to be shifted
            # from the polynomial's degrees
            shift: int = deg_a - deg_b

            q ^= 1 << shift  # record next quotient's power

            a ^= b << shift  # align divisor and subtract
            deg_a = self.deg(a)  # update degree
        return q, a

    def divmod_p(self, a: int) -> tuple[int, int]:
        return self.divmod(a, self._p)

    def eea(self, a: int, b: int) -> tuple[int, int, int]:
        """
        Bitwise Extended Euclidean Algorithm in GF(2)[x].
        Returns (gcd, s, t) such that (a * s) ^ (b * t) = gcd in GF(2)[x].
        All returned values are members of this field (i.e. max degree less than the irreducible polynomial's)
        """
    
        if a == 0:
            return b, 0, 1
        if b == 0:
            return a, 1, 0

        u, v = a, b
        x0, y0 = 1, 0  # coefficients for u
        x1, y1 = 0, 1  # coefficients for v
        # invariants:
        # (I) x0 * a ⊕ y0 * b = u
        # (II) x1 * a ⊕ y1 * b = v

        # Instead of calculating the full quotient remainder in every iteration, like:
        # q, r = divmod(u, v)
        # followed by the subsequent swap:
        # u, v = v, r
        # 
        # where (as bitwise calculation) r = u % v and quotient q would be implemented as an inner loop (as above),
        # that repeatedly reduces u until deg(u) < deg(v):
        # while u.bit_length() >= v.bit_length():
        #   j = u.bit_length() - v.bit_length()
        #   u ^= v << j
        #   q ^= 1 << j
        # now u hold the remainder r (with deg(r) < deg(v)) and q = u // v
        #
        # we calculate the remainder incrementally (reducing the remainder only by the highest (one) term per iteration),
        # in essence, 'unrolling' the quotient/remainder calculation
        # 
        # for example for a quotient q(x) = x^3 + x + 1, the iterative EEA step of u - q * v is:
        # u ⊕ (x^3 + x + 1) * v
        # which can also be written as (distributive law):
        # ((u ⊕ x^3*v) ⊕ x*v) ⊕ 1*v
        # and therefore we can calculate each term at a time:
        # - find the single highest power x^j needed to cancel out the highest bit of u
        # - subtract x^j * v from u
        # - update coefficients by adding x^j
        # because we are adding/subtracting x^j * invariant II to invariant I
        # u ⊕ (x^j * v) = a * (x^j * x1 ⊕ x0) ⊕ b * (x^j * y1 ⊕ y0)
        # the invariant still holds

        while v != 0:
            j = self.deg(u) - self.deg(v)

            # Ensure u always has the larger or equal degree
            if j < 0:
                # deg(u) < deg(v), therefore u is the remainder r,
                # and we swap the variables as in the 'standard' EEA: a, b = b, a mod b
                u, v = v, u
                x0, x1 = x1, x0  # also swap the coefficients
                y0, y1 = y1, y0
                j = -j

            # cancel the leading bit of u and mirror the shift-XOR on both coefficients
            # each iteration cancels one bit of u by subtracting the matching multiple of v
            # (akin to the bitwise polynomial division above), incrementally calculating u % v 
            # (a single term of the remainder per iteration), while also applying the same
            # step to the coefficients
            u ^= v << j
            x0 ^= x1 << j
            y0 ^= y1 << j

        # reduce coefficients, if needed, to the max permissible degree
        # (=reduce them to members of this field)

        # shortened modulo reduction (see polynomial division above),
        # in essence calculate x0 %= p
        deg_x0: int = self.deg(x0)
        while deg_x0 >= self._n:
            j: int = deg_x0 - self._n
            x0 ^= self._p << j
            deg_x0 = self.deg(x0)

        # same for y0
        deg_y0: int = self.deg(y0)
        while deg_y0 >= self._n:
            j: int = deg_y0 - self._n
            y0 ^= self._p << j
            deg_y0 = self.deg(y0)

        return u, x0, y0

    def inverse_eea(self, a: int):
        """Returns the multiplicative inverse of a in this GF(2^n) (calculation through EEA).
        """
        if not (0 <= a < self._field_size):
            raise ValueError("invalid field element")

        if a == 0:
            raise ZeroDivisionError("0 has no multiplicative inverse in GF(2^n)")
        gcd, s, _ = self.eea(a, self._p)
        if gcd != 1:
            raise ValueError("polynomial p is not irreducible, inverse is not existent")
        return s

    # inverse through lookup
    def inverse(self, a: int) -> int:
        if not (0 <= a < self._field_size):
            raise ValueError("invalid field element")
        if a == 0:
            raise ZeroDivisionError("0 has no multiplicative inverse in GF(2^n)")
        return int(self._inv_table[a])

    # does not work for negative exponents, guard against?
    # (even though % correctly returns only positive remainders here)
    def pow(self, base: int, exponent: int) -> int:
        """Calculate base^exponent (using lookup tables).
        # Note: Does not work for negative exponents
        """
        if exponent == 0:
            return 1
        if base == 0:
            if exponent < 0:
                raise ZeroDivisionError("0 cannot be raised to a negative power")
            return 0
        # base^e = (g^k)^e = g^((k+e) %  2^n - 1)
        base_log: int = self._log_table[base]  # find out k for g^k = base
        new_exp: int = (base_log + exponent) % (self._field_size - 1)
        return self._exp_table[new_exp]

    def g_pow(self, e: int) -> int:
        """Calculate g^e (where g is the in this field used generator)"""
        return int(self._exp_table[e % (self._field_size - 1)])  # simple lookup


    def g_log(self, l: int) -> int:
        """Return the discrete logarithm with base g (the generator used in this field):
        log_g(l)"""
        return int(self._log_table[l % (self._field_size - 1)])  # simple lookup

    def gauss(self, m: np.ndarray) -> np.ndarray | None:
        """Solve a system of linear equations over this field. Input is the augmented matrix representing the linear equations
        with coefficients over this field. If the matrix is non-singular, the solution vector is returned

        :param m: A matrix with elements (representing coefficients of a system of lineare equations) of this field. Must be the augmented matrix, i.e. a
        int-typed (N, N+1)-shaped array (where the last column is the system'Ss right hand side). Matrix should be non-singular.
        :return: The calculated solution vector (1D array of length N) or None, if matrix is singular.
        """
        if m.ndim != 2:
            raise ValueError("matrix must be 2-dimensional")
        M: int = m.shape[0]
        if m.shape[1] != (M+1):
            raise ValueError(f"invalid matrix shape: {m.shape}")
        m = m.copy()

        
        # reduce to a row-echelon form
        for i in range(M):
            # check if current pivot is 0
            if m[i, i] == 0:
                # search for a non-zero element in current column below current row
                nz: np.ndarray = np.nonzero(m[i:, i])[0]
                if len(nz) == 0:
                    # singlar matrix, report as not solvable
                    return None
                swap_idx: int = nz[0] + i
                m[[i, swap_idx]] = m[[swap_idx, i]]  # swap rows

            # normalize pivot row (leading coefficient 1)
            k: int = self.inverse(m[i, i])  # inverse pivot element
            for j in range(i, M + 1):  # include the augmented column
                m[i, j] = self.mul_fast(m[i, j], k)

            # eliminate current pivot column in other rows below the current pivot row
            for r in range(i + 1, M):
                factor: int = m[r, i]
                for c, x in enumerate(m[r, :]):
                    m[r, c] = self.add(int(x), self.mul_fast(factor, m[i, c]))  # subtract the multiple of the pivot row (since pivot row is already normalized)

        # backsubstitution
        x: np.ndarray = np.zeros(M, dtype=int)
        for i in range(M - 1, -1, -1):
            rhs: int = int(m[i, M])
            for j in range(i + 1, M):
                rhs = self.add(rhs, self.mul_fast(int(x[j]), int(m[i, j])))
            x[i] = rhs

        return x
    

class BinPoly(Sequence):
    """Polynomial over a :class:`GF2n` field with arithmetic operations."""

    def __init__(self, field: GF2n, coeff: np.ndarray | Iterable[int]) -> None:
        """A class modeling polynomials over a given GF(2^n) Galois Field (i.e. its coefficients are members of the field)
        with optimized implementations for common arithmetic operators, e.g. polynomial addition/multiplication/division/evaluation.

        :param field: The field of which the coefficients will be members of
        :param coeff: The polynomial's coefficients, in increasing-power order, i.e. the first coefficient is the constant term
        """
        self._f: GF2n = field
        # ensure that the field can handle at least byte-sized integer coefficients
        # (so that all possible coefficients are valid field elements)
        if self._f.n < 8:
            raise ValueError("unsuited field for byte values")
        if isinstance(coeff, Iterable):  # transform to list if needed
            coeff = list(coeff)

        # the coefficients in ascending power order
        self._coeff: np.ndarray = np.asarray(coeff, dtype=int)
        self._coeff = np.trim_zeros(self._coeff, "b")
        # ensure zero polynomial is represented through [0]
        if not len(self._coeff):
            self._coeff = np.zeros(1, dtype=int)


    def __str__(self) -> str:
        return " + ".join(f"{x}{f"x^{i}" if i>0 else ""}" for i, x in reversed(list(enumerate(self._coeff))))
    
    def __repr__(self) -> str:
        return f"ModPoly({self._coeff}, {self._f})"

    def __eq__(self, value: object) -> bool:
        if not isinstance(value, BinPoly):
            return NotImplemented
        if self._f != value._f:
            return NotImplemented
        return np.array_equal(self._coeff, value._coeff)

    def __bool__(self) -> bool:  # return False for the zero polynomial
        return bool(np.any(self._coeff))

    def __getitem__(self, key):  # type: ignore
        return self._coeff.__getitem__(key)

    def __len__(self):
        return self._coeff.__len__()

    def __iter__(self):
        return self._coeff.__iter__()

    def as_g_powers(self) -> list[int]:
        """Return a list of this polynomial's coefficients as exponents
        of the powers of the field's generator/primitive element.
        Intended for verification of polynomials when given as powers of the generator, e.g.
        the error correction generator polynomials of the QR-code standard (Annex A)."""
        return [self._f.g_log(c) for c in self._coeff]

    def _degree(self, coeff: np.ndarray) -> int:
        nz: np.ndarray = np.nonzero(coeff)[0]
        return int(nz[-1]) if nz.size else -1

    @property
    def degree(self) -> int:
        """Returns the degree of this polynomial or -1 for the zero polynomial.
        """
        return self._degree(self._coeff)

    # polynomial evaluation through Horner's method
    def __call__(self, input_value: int) -> int:
        s: int = 0
        x: int = int(input_value)
        for coefficient in reversed(self._coeff):
            # s = s * x + coefficient
            s = self._f.add(self._f.mul_fast(s, x), coefficient)
        return int(s)

    def __neg__(self) -> Self:
        return type(self)(self._f, np.copy(self._coeff))  # identity

    def __iadd__(self, other) -> Self:
        if isinstance(other, Integral):
            # scalar addition: add to constant term
            self._coeff[0] = self._f.add(self._coeff[0], int(other))
            return self
        if isinstance(other, BinPoly):
            # polynomial addition: add matching coefficients
            if other._f != self._f:  # underlying field match
                return NotImplemented
            new_coeff: np.ndarray = np.zeros(max(len(self._coeff), len(other._coeff)), dtype=int)
            new_coeff[:len(self._coeff)] = self._coeff  # copy own coefficients
            # add other's coefficients
            for i, c in enumerate(other._coeff):
                new_coeff[i] = self._f.add(new_coeff[i], c)
            # check for trailing zeros
            new_coeff = np.trim_zeros(new_coeff, "b")
            # maintain [0] for the zero polynomial
            self._coeff =  new_coeff if len(new_coeff) > 0 else np.array([0], dtype=int)
            return self
        return NotImplemented

    def __add__(self, other) -> Self:
        copy: Self = type(self)(self._f, self._coeff)
        return copy.__iadd__(other)

    def __radd__(self, other) -> Self:
        return self.__add__(other)

    # subtraction is identical to addition
    def __isub__(self, other) -> Self:
        return self.__iadd__(other)

    def __sub__(self, other) -> Self:
        copy: Self = type(self)(self._f, self._coeff)
        return copy.__isub__(other)

    def __rsub__(self, other):
        return self.__sub__(other)  # as subtraction is identical to addition, it is commutative

    def __imul__(self, other) -> Self:
        if isinstance(other, Integral):
            # scalar multiplication
            val: int = int(other)
            if val == 0:
                # short-circuit for zero polynomial
                self._coeff = np.zeros(1, dtype=int)
                return self
            # multiply each coefficient
            for i, c in enumerate(self._coeff):
                self._coeff[i] = self._f.mul_fast(c, val)
            return self  # does not change degree
        if isinstance(other, BinPoly):
            # polynomial addition: add matching coefficients
            if other._f != self._f:  # underlying field match
                return NotImplemented
            new_coeff: np.ndarray = np.zeros(len(self._coeff) + len(other._coeff) - 1, dtype=int)
            for i, ci in enumerate(self._coeff):
                for j, cj in enumerate(other._coeff):
                    new_coeff[i + j] = self._f.add(new_coeff[i + j], self._f.mul_fast(ci, cj))
            # check for trailing zeros
            new_coeff = np.trim_zeros(new_coeff, "b")
            self._coeff =  new_coeff if len(new_coeff) > 0 else np.array([0], dtype=int)  # maintain [0] for the zero polynomial
            return self
            
        return NotImplemented

    def __mul__(self, other) -> Self:
        copy: Self = type(self)(self._f, self._coeff)
        return copy.__imul__(other)

    def __rmul__(self, other) -> Self:
        return self.__mul__(other)

    def __itruediv__(self, other) -> Self:
        if isinstance(other, Integral):
            # scalar division: delegate to scalar multiplication with inverse
            val: int = int(other)
            if val == 0:
                raise ZeroDivisionError("cannot divide by 0")
            inv: int = self._f.inverse(val)
            return self.__imul__(inv)
        return NotImplemented

    def __truediv__(self, other) -> Self:
        copy: Self = type(self)(self._f, self._coeff)
        return copy.__itruediv__(other)


    def __divmod__(self, other) -> tuple[Self, Self]:
        if not isinstance(other, BinPoly):
            return NotImplemented
        if other._f != self._f:  # underlying field must match
            return NotImplemented
        f: GF2n = self._f

        dividend: np.ndarray = self._coeff.copy()
        divisor: np.ndarray = other._coeff.copy()
        
        deg_dividend: int = self.degree
        deg_divisor: int = other.degree

        if deg_divisor == -1:
            raise ZeroDivisionError("polynomial division by zero")
        if deg_dividend == -1:
            # for the zero polynomial dividend, return (0, 0)
            return type(self)(f, [0]), type(self)(f, [0])
        if deg_dividend < deg_divisor:
            # if degree of the dividend is less than the divisor's, return (0, dividend)
            return type(self)(f, [0],), type(self)(f, self._coeff)

        # quotients degree is max dividend's - divisor's degree
        quot: np.ndarray = np.zeros(deg_dividend - deg_divisor +1, dtype=int)

        lead_divisor: int = divisor[deg_divisor]
        lead_divisor_inv: int = self._f.inverse(lead_divisor)

        while deg_dividend >= deg_divisor:

            # find quotient's next term: divide the dividend's highest-power coefficient (leading coefficient) by the divisor's leading coefficient
            # (multiplication with the inverse)
            q: int = self._f.mul_fast(dividend[deg_dividend], lead_divisor_inv)
            q_p: int = deg_dividend - deg_divisor  # calculate the power of the quotient's next term
            quot[q_p] = q  # set new quotient's coefficient

            # calculate the new quotient term's multiple with the whole divisor
            # and subtract it from the current remainder (dividend)
            for i in range(deg_divisor + 1):  # iterate over all divisor's terms
                # power of this term is the power of the current quotient's term + the current divisor term's power
                dividend[i + q_p] = self._f.add(dividend[i + q_p], self._f.mul_fast(divisor[i], q))
            
            deg_dividend = self._degree(dividend) # update the dividend's (=remainder polynomial) degree
        # remaining dividend is now the remainder
        return type(self)(f, quot), type(self)(f, dividend)  # return quotient, remainder

    # support k-left-shift of coefficients (=multiplikation with x^k)
    def __ilshift__(self, other) -> Self:
        if not isinstance(other, Integral):
            return NotImplemented
        val: int = int(other)
        if val < 0:
            raise ValueError("")
        
        new_coeff: np.ndarray = np.zeros(len(self._coeff) + val, dtype=int)
        new_coeff[val:] = self._coeff  # shift left
        self._coeff = new_coeff
        return self

    def __lshift__(self, other) -> Self:
        copy: Self = type(self)(self._f, self._coeff)
        return copy.__ilshift__(other)



    @classmethod
    def from_roots(cls, roots: np.ndarray | list[int], field: GF2n) -> Self:
        """Create a polynomial over the provided field from the given sequence of roots.
        The polynomial's coefficients are calculated by treating the roots as linear (irreducible) factors:
        p(x) = (x-r_0) * (x-r_1) * ...(x-r_n)
        The resulting polynomial is the product of all such factors.

        :param roots: A sequence of roots for the resulting polynomial. Must be valid members of the provided field.
        :param field: The GF(2^n) field to use.
        :return: The resulting polynomial with the specified roots over the specified field.
        """
        coeff: np.ndarray = np.ones(1, dtype=int)  # initial polynomial

        for r in roots:
            # multiplication with a new root (=linear factor) in the form (x-x_i) (as coefficients [x_i, 1])
            # is accomplished by multiplying each existing coefficient by x (shifting left by one position)
            # and subtracting the x_i-multiple of every coefficient
            next_coeff: np.ndarray = np.zeros(len(coeff) + 1, dtype=int)  # increase new coefficients by 1 degree
            next_coeff[1:] = coeff  # multiply by x (shift left)
            for i, c in enumerate(coeff):
                # subtract from every coefficient the r-multiple of the coefficient itself
                next_coeff[i] = field.add(next_coeff[i], field.mul_fast(int(c), r))
            coeff = next_coeff

        return cls(field, coeff)

    @classmethod
    def lagrange(cls, points: np.ndarray, field: GF2n) -> Self:
        """Return the unique Langrange interpolation polynomial of degree less than N through N field points.

        :param points: A 2D, (N, 2) shaped array defining the interpolation points, with the rows
        being (x_i, y_i) and distinct x-coordinates.
        :param field: The field over which to construct the polynomial.
        :return: The interpolation polynomial.
        """
        if points.ndim != 2 or points.shape[1] != 2:
            raise ValueError("invalid points array shape")
        if len(points) == 0:
            raise ValueError("points array must not be empty")
        # check for duplicate x values
        if len(set(points[:, 0])) != points.shape[0]:
            raise ValueError("duplicate x values")

        N: int = points.shape[0]

        # Build and sum one Lagrange basis polynomial per point.
        # Every Lagrange polynomial has all but 1 point's x-values as roots, while
        # evaluating to the remaining point; for all different x-values.
        polys: list[Self] = []
        for i in range(N):
            mask: np.ndarray = np.ones(N, dtype=bool)
            mask[i] = False  # mask out the i-th x-value
            p: Self = cls.from_roots(points[mask, 0], field)
            # Scale the basis so its value at x_i is y_i.
            # p_i(x) = p_i(x) * (y_i/p_i(x_i))
            p *= field.mul_fast(points[i, 1], field.inverse(p(points[i, 0])))
            polys.append(p)
        return sum(polys, cls(field, []))
