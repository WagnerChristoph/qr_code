
"""Reed–Solomon block encoding and error correction over GF(2^8)."""

import numpy as np

from qr_code.ec.rs_math import BinPoly, GF2n


class EC_Code:
    """Encode data blocks with Reed–Solomon parity and correct recoverable errors."""

    def __init__(self, n: int, k: int, n_ec: int, r: int) -> None:
        if n <=0 or k <=0 or n_ec <= 0:
            raise ValueError("invalid code specification")
        if k >= n or k + n_ec > n:
            raise ValueError("invalid code specification")
        if r < 0 or 2 * r > n_ec:
            raise ValueError("invalid error correction capacity")
        
        self._n: int = n
        self._k: int = k
        self._f: GF2n = GF2n(285, 2)
        self._n_ec: int = n_ec
        self._r: int = r  # error correction capacity
        self._gen: BinPoly = self.generator_polynomial(self._n_ec)



    def generate_ec_bytes(self, payload: bytes) -> bytes:
        """Generate for some data codewords the error correction codewords according to this error correction code.

        :param payload: The data codewords with a length matching this code's data codeword length (k)
        :rtype: The generated error correction codewords, with a length as specified by this code's error correction codeword length (n_ec)
        """
        if len(payload) != self._k:
            raise ValueError("invalid payload length")

        # data codeword polynomial
        d: BinPoly = BinPoly(self._f, reversed(payload))  # first byte corresponds to the coefficient with highest term
        d <<= self._n_ec  # multiply with x^(n_ec), to 'make room' for the error correction codewords
        # the error correction codewords are calculated as the remainder of the division of the data codewords polynomial with the generator polynomial
        # so that the polynomial of the input data codewords with appended error correction codewords is divisible by the generator polynomial


        ec_bytes: bytes = bytes(reversed(divmod(d, self._gen)[1]))
        # since the ec bytes are the coefficients of the remainder polynomial and leading zero coefficients are trimmed,
        # the resulting bytes may be shorter than required
        ec_bytes = bytes([0]) * (self._n_ec - len(ec_bytes)) + ec_bytes  # pad to required length
        return ec_bytes


    def _build_syndrome_matrix(self, syndromes: np.ndarray, v: int) -> np.ndarray:
        # from the linear list of syndromes build the augmented matrix for solving the error locator polynomial's coefficients
        # creates a (v, v+1)-shaped array

        # create augmented syndrome index matrix of size v (last column is the system's right-hand-side vector)
        # from broadcasting a column vector (of increasing indices) with an increasing addend row vector
        arr_m = np.arange(v)[:, np.newaxis] + np.arange(v+1)
        return syndromes[arr_m]  # index 1D syndrome vector

    def _build_error_matrix(self, error_locs: np.ndarray,  syndromes: np.ndarray) -> np.ndarray:
        # create the augmented matrix representing the system of lineare equations to solve for the error magnitudes (a Vandermonde matrix),
        # which basically is the definitions of the syndromes
        # error_locs are the indices of the error locations (the i_k in α^i_k = X_k) and
        # its length specifies the number of errors (v)
        # returns an (v, v+1)-shaped array, for which the solution-vector components are the error magnitudes


        e_m: np.ndarray = np.zeros((len(error_locs), len(error_locs)), dtype=int)  # empty 2D matrix

        for r in range(len(error_locs)):
            for c, loc in enumerate(error_locs):
                # set each element to the r * loc power of the primitive element,
                # where r is the row index (since for each syndrome, the power of the sum's addends is fixed)
                # and loc is the i-th error location index (since X_k = α^i_k)
                e_m[r, c] = self._f.g_pow(loc * r)
        e_m = np.column_stack((e_m, (syndromes[:len(error_locs), np.newaxis])))  # append first n syndromes (as column vector) as right hand side
        return e_m

    def decode(self, data_codewords: bytes, ec_codewords: bytes) -> bytes:
        """For some data codewords and associated error correction codewords return the error-corrected data codewords if a error-correctable
        error was detected, else returns the data codewords unchanged.

        :param data_codewords: The potentially fault data codewords with a length mathing this code's data codeword length (k)
        :param ec_codewords: The error correction codewords associated with the data codewords, with a length as specified by this code's error correction codeword length (n_ec)
        :return: The data codewords unchanged, if no error was detected, or, for some error-correctable error in the data or error-correction codewords, the error-corrected data codewrods
        """
        if len(data_codewords) + len(ec_codewords) != self._n or len(data_codewords) != self._k:
            raise ValueError("invalid codeword length")

        # build the 'received' polynomial: the data codewords and ec codewords represent the coefficients
        # in descending order of powers
        d: bytearray = bytearray(data_codewords + ec_codewords)
        r: BinPoly = BinPoly(self._f, reversed(d))

        # generate the possible n_ec (number of error correction codewords) syndromes as evaluation
        # of the received polynomial at the i-th powers of the primitive/generator element,
        # as the error-free codeword polynomial has the first n-k powers (of the primitive element) as roots
        # S_j = E(α^i_k) = sum_{k=1}^{v}(Y_i * X_k^j)       (X_k being the error position, Y_k the error magnitude)
        syndromes = np.array([r(self._f.g_pow(i)) for i in range(self._n_ec)])
        if not np.any(syndromes):
            # no errors detected
            return bytes(data_codewords)

        # guess the correct error count:
        for v in range(self._r, 0, -1):
            # for determining the error location we define an error locator polynomial Λ(x), constructed as following:
            # Λ(x) = Π_{k=1}^{v} (1 - X_k * x) = (1 - X_1 * x)(1 - X_1 * x)...(1 - X_v * x)     (X_k =  α^i_k, error locations = the power of the primitive element of the error positions)
            #      = 1 + Λ_1 * x + Λ_2 * x^2 + ... + Λ_v * x^v      (degree v, with v-1 unknown coefficients Λ_k;
            # the constant term is defined to be 1 (as 1 * 1 * 1 * .. = 1) for an unique/canonical definition of the polynomial)
            # which has the inverses of the error locations (X_k^-1) as roots (as one of the parentheses is (1-1) = 0):
            # Λ(X_k^-1) = 1 + Λ_1 * X_k^-1 + Λ_2 * X_k^-2 + ... + Λ_v * xX_k^-v = 0
            # which is, when multiplied with Y_k * X_k^j+v (for some j>=1):
            # Λ(X_k^-1) = Y_k * X_k^(j+v) + Λ_1 * Y_k * X_k^(j+v-1) + Λ_2 * Y_k * X_k^(j+v-2) + ... + Λ_v * Y_k * X_k^j = 0
            # which, if we assume an error count of v=2 and for j=1:
            # k=1: Λ(X_1^-1) = Y_1 * X_1^3 + Λ_1 * Y_1 * X_1^2 + Λ_2 * Y_1 * X_1^1 = 0
            # k=2: Λ(X_2^-1) = Y_2 * X_2^3 + Λ_1 * Y_2 * X_2^2 + Λ_2 * Y_2 * X_2^1 = 0
            # which, if summed columnwise (since they're all 0):
            # Y_1 * X_1^3 + Y_2 * X_2^3 + Λ_1 (Y_1 * X_1^2 + Y_2 * X_2^2) + Λ_2 (Y_1 * X_1^1 + Y_2 * X_2^1) = 0
            # S_3         + Λ_1 * S2                                      + Λ_2 * S1                        = 0
            # and for j = 2:
            # S_4 + Λ_1 * S3 + Λ_2 * S2 = 0
            # we therefore have the following reccurrence:
            # S_j+v + Λ_1 * S_j+v-1 + Λ_2 * S_j+v-2 + ... + Λ_v * S_j = 0,
            # which, create the following system:
            # S_1 S_2   ... S_v         Λ_v         -S_v+1
            # S_2 S_3   ... S_v+1   x   Λ_v-1   =   -S_v+2
            # ...                       ...           ...
            # S_v S_v+1 ... S_2v-1      Λ_1         -S_2v
            #
            # with v equations for the Λ_k variables from the (at least) 2v syndromes
            #
            # we actually use the alternate (reciprocal) error locator polynomial:
            # σ(x) = Π_{k=1}^{v}(x-X_k) = (x-X1)(x-X2)...(x-Xv) = x^v + σ_v-1 * x^(v-1) + σ_v-2 * x^(v-2) + ... + σ_1 * x + σ_0,
            # which has the actual error locations (not their inverses) as roots, is monic (!), but as above is of degree v
            # with σ_k v (unknown) coefficients
            # through multiplication with Y_k * X_k^j we arrive at the same reccurrence:
            # S_v+j + σ_v-1 * S_v+j-1 + σ_v-2 * S_v+j-2 + ... + + σ_1 * S_j+1 + + σ_0 * S_j = 0,
            # where we can observe that Λ_1 = σ_v-1, Λ_2 = σ_v-2, ..., Λ_v = σ_0,
            # so the coefficients are simply reversed
            sm: np.ndarray = self._build_syndrome_matrix(syndromes, v)
            locator_coeffs: np.ndarray | None = self._f.gauss(sm)  # solve the error locator matrix
            if locator_coeffs is None:
                # syndrome matrix was singluar, try with (N-1, N-1) matrix
                continue
            # create the error locator polynomial from the just found coefficients
            # as we use the above described monic variant, to the v variable coefficients the
            # fixed '1' coefficient of the highest degree power is appended
            # (for the 'ususal' error locator polynomial with the inverses of the error locations as roots, with
            # the reverse coefficients, [1] + [coefficients] would be used)
            locator: BinPoly = BinPoly(self._f, np.append(locator_coeffs, 1))

            # Chien search: find roots of Λ(x) by trying (brute force trial-and-error) every non-zero element as the error location
            roots: np.ndarray = np.array([a for a in range(256) if locator(a) == 0])
            # for the error locations X_k = α^i_k find i_k through the discrete logarithm of the generator/primitive element α
            error_locs: np.ndarray = np.array([self._f.g_log(r) for r in roots])

            # calculate the error magnitudes from the following system of equations:
            # S_1 = Y1 * X_1^1 + Y2 * X_2^1 + ... + Y_v * X_v^1 = sum{_k=1}^{v}(Y_k * X_k^j)
            # S_2 = Y1 * X_1^2 + Y2 * X_2^2 + ... + Y_v * X_v^2
            # ...
            # S_v = Y1 * X_1^v + Y2 * X_2^v + ... + Y_v * X_v^v
            # which are the simply definitions of the syndromes 
            # and, as the X_k are now know, are now linear
            em: np.ndarray = self._build_error_matrix(error_locs, syndromes)
            error_mags: np.ndarray |  None = self._f.gauss(em)  # solve for the error magnitudes
            if error_mags is None:
                raise ValueError("error calculating error magnitudes")
            # apply error magnitudes
            for i, x in zip(error_locs, error_mags):
                d[len(d) - 1 - i] ^= x  # count from end

            return bytes(d[:self._k])  # return the now corrected data codewords

            # an alternate error correction strategy would be, after the error locations are known,
            # to calculate the codeword polynomial from the known correct coefficients using Lagrange polynomial
            # interpolation and calculate the faulty position by evaluating the interpolation polynomial at the error positions
        
        raise ValueError("error correction")


    @classmethod
    def generator_polynomial(cls, n_ec: int) -> BinPoly:
        """Returns the error correction generator polynomial for a given number of error-correction words.
        The polynomials are specified in Annex A and are for n number of correction words simply the product of the
        first-degree polynomials (with continuously increasing power of the generator/primitive element 2):
        (x-2^0), (x-2^1), (x-2^2), ..., (x-2^(n-1))

        :param n_ec: The number of error-correction words for which to create the generator polynomial.
        :return: The generator polynomial.
        """
        g: int = 2
        field: GF2n = GF2n(285, g)
        roots: list[int] = []
        val: int = 1  # g^0

        # calculate the roots as increasing powers of the generator through iterative multiplication
        # alternatively: could also just take the first :n values of the exp_table?
        for _ in range(n_ec):
            roots.append(val)
            val = field.mul_fast(val, g)
        return BinPoly.from_roots(roots, field)  # calculate polynomial from roots

