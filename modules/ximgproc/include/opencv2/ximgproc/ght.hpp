// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.

#ifndef __OPENCV_XIMGPROC_GHT_HPP__
#define __OPENCV_XIMGPROC_GHT_HPP__

#include "opencv2/core.hpp"
#include "opencv2/imgproc.hpp"

namespace cv { namespace ximgproc {

//! @addtogroup ximgproc
//! @{

/** @brief Computes a global threshold from a histogram with Generalized Histogram Thresholding (GHT).

The function implements the algorithm of @cite Barron2020GHT .

@warning The default parameters (`nu = tau = kappa = 0`, `omega = 0.5`) select the Minimum Error
Thresholding special case, not a tuned GHT. In this case a class that consists of a single non-empty
bin (e.g. many saturated pixels) has zero variance and the split that isolates it is preferred; any
small variance prior (`nu > 0`, `tau > 0`) avoids this.

Parameter settings reported in Table 1 of the paper (256-bin histograms of raw pixel counts):

| Setting                         | nu           | tau         | kappa        | omega        |
|---------------------------------|--------------|-------------|--------------|--------------|
| Minimum Error Thresholding      | 0            | any         | 0            | any          |
| Otsu's method                   | 1e60         | 1e-15       | 0            | any          |
| Weighted percentile             | 0            | any         | 1e60         | \f$2^{-3.75}\f$ |
| GHT without the fraction prior  | \f$2^{50.5}\f$ | \f$2^{0.125}\f$ | 0        | any          |
| GHT (tuned on H-DIBCO 2013)     | \f$2^{29.5}\f$ | \f$2^{3.125}\f$ | \f$2^{22.25}\f$ | \f$2^{-3.25}\f$ |

Otsu's method and the weighted percentile are limits (`nu` to infinity with `tau` to zero, `kappa`
to infinity); they are reached with large finite values, infinite parameters are rejected. The tuned
values are specific to that dataset. `nu` and `kappa` act relative to the total histogram mass
(multiplying all counts, `nu` and `kappa` by the same factor does not change the result) and `tau`
is measured in bins.

Every split of the histogram into "bins 0..i" and "bins i+1..N-1" is scored with the (approximate)
log-likelihood of a mixture of two Gaussians with a scaled inverse chi-squared prior on each
variance and a beta prior on the mixture weight. With the class masses \f$w^{(k)}\f$, class fractions
\f$\pi^{(k)} = w^{(k)} / \sum_j n_j\f$ and class distortions \f$d^{(k)}\f$ (sum of squared deviations
from the class mean) the score is

\f[v^{(k)} = \frac{\pi^{(k)} \nu \tau^2 + d^{(k)}}{\pi^{(k)} \nu + w^{(k)}}\f]
\f[f^{(0)} = -\frac{d^{(0)}}{v^{(0)}} - w^{(0)} \log v^{(0)}
             + 2 \left(w^{(0)} + \kappa \omega\right) \log w^{(0)}\f]
\f[f^{(1)} = -\frac{d^{(1)}}{v^{(1)}} - w^{(1)} \log v^{(1)}
             + 2 \left(w^{(1)} + \kappa (1 - \omega)\right) \log w^{(1)}\f]

and the returned threshold is the bin index \f$i\f$ that maximizes \f$f^{(0)} + f^{(1)}\f$. Values
strictly greater than the returned threshold belong to the upper class.

@note Ties. If several splits share the maximal score, the mean of their indices is returned (the
rule of the paper), so the result can be fractional. Splits that differ only by empty bins (a gap
between two modes) always tie and produce the same binarization, and so does their mean. If splits
that are separated by non-empty bins tie exactly, the mean lies between them and is not a
maximizer itself: for the histogram `[0, 2, 1, 1, 2, 0]` and the default parameters the splits 1
and 3 tie and 2 is returned. This requires an exactly symmetric configuration.

@param hist Histogram: single-channel 1xN or Nx1 array with N >= 2 non-negative finite values
(e.g. the output of cv::calcHist). Bin `i` is assumed to be located at intensity `i`.
@param nu Strength (degrees of freedom) of the variance prior, `nu >= 0`.
@param tau Standard deviation of the variance prior, `tau >= 0`.
@param kappa Concentration of the prior on the fraction of the lower class, `kappa >= 0`.
@param omega Mode of the prior on the fraction of the lower class, `0 <= omega <= 1`.
@return The threshold. It is not rounded: after a tie it can be fractional (e.g. 136.5).

@sa thresholdGHT, threshold
 */
CV_EXPORTS_W double computeThresholdGHT(InputArray hist, double nu = 0, double tau = 0,
                                        double kappa = 0, double omega = 0.5);

/** @brief Applies a global threshold selected with Generalized Histogram Thresholding (GHT).

The function builds the histogram of the image (256 bins for CV_8U, 65536 bins for CV_16U), computes
the threshold with computeThresholdGHT and applies it with cv::threshold. See @cite Barron2020GHT .

@warning The default parameters (`nu = tau = kappa = 0`, `omega = 0.5`) select the Minimum Error
Thresholding special case; see computeThresholdGHT for the parameter settings of the paper and for
the handling of ties.

@param src Source 8-bit or 16-bit unsigned single-channel image.
@param dst Destination image of the same size and the same type as src.
@param maxValue Value used with the THRESH_BINARY and THRESH_BINARY_INV thresholding types.
@param type Thresholding type, see cv::ThresholdTypes. THRESH_OTSU and THRESH_TRIANGLE are not allowed.
@param nu Strength (degrees of freedom) of the variance prior, `nu >= 0`.
@param tau Standard deviation of the variance prior in intensity levels, `tau >= 0`.
@param kappa Concentration of the prior on the fraction of pixels at or below the threshold, `kappa >= 0`.
@param omega Mode of the prior on the fraction of pixels at or below the threshold, `0 <= omega <= 1`.
@return The threshold exactly as computed by computeThresholdGHT for the histogram of src. It is
not rounded and can be fractional after a tie. cv::threshold rounds the threshold of integer
images down, so the threshold that is effectively applied (and that cv::threshold itself would
return) is `cvFloor` of the returned value; for integer pixel values `src > t` and
`src > cvFloor(t)` are the same condition. The unrounded value is returned so that both functions
of this header report the same number.

@sa computeThresholdGHT, threshold, niBlackThreshold
 */
CV_EXPORTS_W double thresholdGHT(InputArray src, OutputArray dst, double maxValue,
                                 int type = THRESH_BINARY, double nu = 0, double tau = 0,
                                 double kappa = 0, double omega = 0.5);

//! @}

}} // namespace cv::ximgproc

#endif // __OPENCV_XIMGPROC_GHT_HPP__
