"""
Results of the modal analysis
"""

from dataclasses import dataclass
from typing import TYPE_CHECKING, NamedTuple

import numpy as np
from numpy.typing import NDArray

from ..classes import ImpulseResponse
from ..helpers.modal_estimation import _parallel_fit, _synthesize_modal

if TYPE_CHECKING:
    from ..realtime import ParallelFilter


@dataclass(frozen=True, eq=False)
class ModalModel:
    """Modal model of an FRF matrix with shape (outputs, inputs):

    H(omega) = sum_k [R_k / (j omega - s_k) + R_k* / (j omega - s_k*)]
               + U_0 + U_1 j omega + L_1 / (j omega) + L_2 / (j omega)^2

    The residues R_k refer to the discrete-time FRF (DFT of the IRs), so that
    they do not depend on the sampling rate. The residual terms (U for modes
    above the band, L for modes below it) are only valid within the band.

    Attributes
    ----------
    poles_s : NDArray[np.complex128]
        Continuous poles s = -sigma + j 2 pi f (upper half plane) with shape
        (mode,). The decay rate sigma can be NaN when it is unknown.
    residues : NDArray[np.complex128] or None
        Residues with shape (mode, output, input). Rows of modes without a
        decay rate are NaN.
    upper_residuals : NDArray[np.float64] or None
        Coefficients of 1 and j omega with shape (2, output, input).
    lower_residuals : NDArray[np.float64] or None
        Coefficients of 1/(j omega) and 1/(j omega)^2 with shape (2, output,
        input).
    f_range_hz : tuple[float, float]
        Band of the fit.

    """

    poles_s: NDArray[np.complex128]
    residues: NDArray[np.complex128] | None
    upper_residuals: NDArray[np.float64] | None
    lower_residuals: NDArray[np.float64] | None
    f_range_hz: tuple[float, float]

    @property
    def number_of_modes(self) -> int:
        return len(self.poles_s)

    @property
    def frequency_hz(self) -> NDArray[np.float64]:
        """Damped natural frequencies Im{s} / (2 pi)."""
        return self.poles_s.imag / (2 * np.pi)

    @property
    def decay_rate_1_per_s(self) -> NDArray[np.float64]:
        """Decay rates sigma = -Re{s} (envelope exp(-sigma t))."""
        return -self.poles_s.real

    @property
    def damping_ratio(self) -> NDArray[np.float64]:
        """Damping ratios ``sigma / |s|``."""
        return self.decay_rate_1_per_s / np.abs(self.poles_s)

    @property
    def q_factor(self) -> NDArray[np.float64]:
        """Quality factors ``|s| / (2 sigma)``."""
        return np.abs(self.poles_s) / (2 * self.decay_rate_1_per_s)

    @property
    def t60_s(self) -> NDArray[np.float64]:
        """Modal reverberation times 3 ln(10) / sigma."""
        return 3 * np.log(10) / self.decay_rate_1_per_s

    def _usable(self) -> NDArray[np.bool_]:
        assert self.residues is not None, "The model has no residues"
        return np.all(np.isfinite(self.residues), axis=(1, 2)) & np.isfinite(
            self.poles_s
        )

    def frequency_response(
        self, frequency_hz: NDArray[np.float64], include_residuals: bool = True
    ) -> NDArray[np.complex128]:
        """Frequency response of the model with shape (frequency, output,
        input). Modes without a decay rate are left out.

        Parameters
        ----------
        frequency_hz : NDArray[np.float64]
            Frequencies.
        include_residuals : bool, optional
            Include the residual terms. They are only valid within the band of
            the fit. Default: `True`.

        """
        frequency_hz = np.atleast_1d(np.asarray(frequency_hz, dtype=np.float64))
        assert self.residues is not None, "The model has no residues"
        usable = self._usable()
        _, n_out, n_in = self.residues.shape
        flat = self.residues[usable].reshape(-1, n_out * n_in)
        upper = lower = None
        if include_residuals and self.upper_residuals is not None:
            upper = self.upper_residuals.reshape(2, -1)
        if include_residuals and self.lower_residuals is not None:
            lower = self.lower_residuals.reshape(2, -1)
        response = _synthesize_modal(
            2 * np.pi * frequency_hz, self.poles_s[usable], flat, upper, lower
        )
        return response.reshape(-1, n_out, n_in)

    def to_ir(
        self, sampling_rate_hz: int, length_samples: int
    ) -> ImpulseResponse | list[ImpulseResponse]:
        """Impulse responses of the modes (without residual terms):
        h[n] = (1/fs) sum_k 2 Re{R_k exp(s_k n / fs)}.

        Returns
        -------
        ImpulseResponse or list[ImpulseResponse]
            One IR with a channel per output for a single input, otherwise a
            list with one IR per input.

        """
        assert self.residues is not None, "The model has no residues"
        usable = self._usable()
        t = np.arange(length_samples) / sampling_rate_hz
        decays = np.exp(self.poles_s[usable][:, None] * t[None, :])
        td = (
            2
            * np.real(np.einsum("kt,koi->toi", decays, self.residues[usable]))
            / sampling_rate_hz
        )
        irs = [
            ImpulseResponse(
                None, td[..., i], sampling_rate_hz, constrain_amplitude=False
            )
            for i in range(td.shape[2])
        ]
        return irs[0] if len(irs) == 1 else irs

    def to_parallel_filter(
        self,
        sampling_rate_hz: int,
        output: int = 0,
        input: int = 0,
        impulse_response: ImpulseResponse | None = None,
        n_fir: int = 0,
    ) -> "ParallelFilter":
        """Parallel filter (one second-order section per mode) of one
        response of the model.

        The poles are mapped with z = exp(s / fs). Without an impulse
        response, the numerators follow from the residues by impulse
        invariance, so that the filter's IR equals `to_ir()` (the residual
        terms are not included). With an impulse response, the numerators
        and an FIR part are fitted to it by least squares with the poles
        fixed (vector fitting with fixed poles in the z-domain), which also
        represents what the modes do not, e.g., the direct sound.

        Parameters
        ----------
        sampling_rate_hz : int
            Sampling rate of the filter. All modes must lie below the Nyquist
            frequency.
        output : int, optional
            Output (channel) of the residues. Default: 0.
        input : int, optional
            Input of the residues. Default: 0.
        impulse_response : `ImpulseResponse`, optional
            Single-channel IR to fit the numerators to. `None` uses the
            residues of the model. Default: `None`.
        n_fir : int, optional
            Number of FIR coefficients (only with an impulse response).
            Default: 0.

        Returns
        -------
        `ParallelFilter`
            Real-time parallel filter with the sections in the order of
            `poles_s` (modes without a decay rate are left out).

        """
        from ..realtime import ParallelFilter

        usable = (
            self._usable() if self.residues is not None else np.isfinite(self.poles_s)
        )
        poles_s = self.poles_s[usable]
        assert len(poles_s) > 0, "The model has no usable poles"
        assert np.all(poles_s.imag / (2 * np.pi) < sampling_rate_hz / 2), (
            "All modes must lie below the Nyquist frequency"
        )
        assert n_fir >= 0, "Number of FIR coefficients must not be negative"
        poles_z = np.exp(poles_s / sampling_rate_hz)
        fir = None
        if impulse_response is None:
            assert self.residues is not None, "The model has no residues"
            assert n_fir == 0, "An FIR part needs an impulse response to fit"
            residues_z = self.residues[usable, output, input] / sampling_rate_hz
        else:
            assert impulse_response.number_of_channels == 1, (
                "The impulse response must have a single channel"
            )
            assert impulse_response.sampling_rate_hz == sampling_rate_hz, (
                "Sampling rates do not match"
            )
            residues_z, _, direct = _parallel_fit(
                impulse_response.time_data[:, 0], poles_z, np.array([]), n_fir
            )
            fir = direct if n_fir > 0 else None
        numerators = np.zeros((len(poles_z), 3))
        numerators[:, 0] = 2 * residues_z.real
        numerators[:, 1] = -2 * np.real(residues_z * np.conj(poles_z))
        return ParallelFilter(poles_z, n_fir, sampling_rate_hz).set_coefficients(
            numerators, fir
        )


class OrderPoles(NamedTuple):
    """Poles of one model order, yielded by `iter_poles()`.

    Attributes
    ----------
    order : int
        Model order.
    poles_s : NDArray[np.complex128]
        Continuous poles s = -sigma + j 2 pi f in the upper half plane with a
        positive decay rate and a frequency within the band, sorted by
        frequency.
    reflected : NDArray of bool
        True for the poles that were outside the unit circle (z-plane) and were
        reflected inside.

    """

    order: int
    poles_s: NDArray[np.complex128]
    reflected: NDArray[np.bool_]


class StabilizationOrder(NamedTuple):
    """Poles of one model order of a stabilization diagram.

    Attributes
    ----------
    order : int
        Model order.
    poles_s : NDArray[np.complex128]
        Continuous poles in the band, sorted by frequency.
    reflected : NDArray of bool
        True for the poles that were reflected inside the unit circle.
    stable : NDArray of bool
        True for the poles that are stable with respect to the previous order.

    """

    order: int
    poles_s: NDArray[np.complex128]
    reflected: NDArray[np.bool_]
    stable: NDArray[np.bool_]


@dataclass(frozen=True, eq=False)
class ModeIdentification:
    """Result of `identify_modes()`.

    Attributes
    ----------
    model : ModalModel
        Identified modes (and residues, if fitted).
    stable_orders : NDArray[np.int64]
        Number of model orders over which each mode was stable. Zeros for the
        `CMIF` estimator.
    stabilization : list[StabilizationOrder]
        Stabilization diagram with an entry for every model order. Empty for
        the `CMIF` estimator.
    cmif : tuple[NDArray[np.float64], NDArray[np.float64]] or None
        Frequency vector and CMIF curves (squared singular values) with shape
        (frequency, min(outputs, inputs)), sorted in descending order. Only for
        the `CMIF` estimator.

    """

    model: ModalModel
    stable_orders: NDArray[np.int64]
    stabilization: list[StabilizationOrder]
    cmif: tuple[NDArray[np.float64], NDArray[np.float64]] | None
