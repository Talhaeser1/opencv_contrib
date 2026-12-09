// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.

// Generalized Histogram Thresholding.
// J. T. Barron, "A Generalization of Otsu's Method and Minimum Error Thresholding", ECCV 2020.

#include "precomp.hpp"

#include <cmath>
#include <limits>
#include <vector>

namespace cv { namespace ximgproc {

namespace {

// Lower bound for class masses and variances: keeps log() and the divisions finite for
// empty classes and zero variance. Same value as in the reference code of the paper.
const double GHT_EPS = 1e-30;

void checkParams(double nu, double tau, double kappa, double omega)
{
    CV_Assert(!cvIsNaN(nu) && !cvIsInf(nu) && nu >= 0);
    CV_Assert(!cvIsNaN(tau) && !cvIsInf(tau) && tau >= 0);
    CV_Assert(!cvIsNaN(kappa) && !cvIsInf(kappa) && kappa >= 0);
    CV_Assert(omega >= 0 && omega <= 1); // false for NaN as well
}

// n: histogram with N >= 2 non-negative finite counts; bin i is located at x = i.
double thresholdFromHist(const double* n, int N, double nu, double tau, double kappa, double omega)
{
    double totN = 0, totNX = 0, totNXX = 0;
    for (int i = 0; i < N; i++)
    {
        const double x = (double)i;
        totN += n[i];
        totNX += n[i] * x;
        totNXX += n[i] * x * x;
    }

    const double tau2 = tau * tau;
    double cumN = 0, cumNX = 0, cumNXX = 0;
    double bestScore = -std::numeric_limits<double>::infinity();
    double tiedSum = 0;
    int tiedCount = 0;

    // Split i: bins 0..i form class 0, bins i+1..N-1 form class 1.
    for (int i = 0; i < N - 1; i++)
    {
        const double x = (double)i;
        cumN += n[i];
        cumNX += n[i] * x;
        cumNXX += n[i] * x * x;

        const double w0 = std::max(cumN, GHT_EPS);
        const double w1 = std::max(totN - cumN, GHT_EPS);
        const double p0 = w0 / (w0 + w1);
        const double p1 = w1 / (w0 + w1);

        // Distortion is a sum of squares; negative values are rounding noise.
        const double mu0 = cumNX / w0;
        const double mu1 = (totNX - cumNX) / w1;
        const double d0 = std::max(cumNXX - w0 * mu0 * mu0, 0.);
        const double d1 = std::max((totNXX - cumNXX) - w1 * mu1 * mu1, 0.);

        const double v0 = std::max((p0 * nu * tau2 + d0) / (p0 * nu + w0), GHT_EPS);
        const double v1 = std::max((p1 * nu * tau2 + d1) / (p1 * nu + w1), GHT_EPS);

        const double f0 = -d0 / v0 - w0 * std::log(v0) + 2. * (w0 + kappa * omega) * std::log(w0);
        const double f1 = -d1 / v1 - w1 * std::log(v1) + 2. * (w1 + kappa * (1. - omega)) * std::log(w1);
        const double score = f0 + f1;

        if (cvIsNaN(score) || cvIsInf(score))
            CV_Error(Error::StsOutOfRange, "Non-finite GHT score: nu, tau or kappa is too large");

        if (score > bestScore)
        {
            bestScore = score;
            tiedSum = x;
            tiedCount = 1;
        }
        else if (score == bestScore)
        {
            tiedSum += x;
            tiedCount++;
        }
    }

    // Mean of all maximizers (rule of the paper). Maximizers that differ only by empty bins are
    // equivalent thresholds and so is their mean. If maximizers are separated by non-empty bins
    // (exactly symmetric histograms), the mean is not a maximizer itself; see the documentation.
    CV_DbgAssert(tiedCount > 0);
    return tiedSum / tiedCount;
}

} // namespace

double computeThresholdGHT(InputArray _hist, double nu, double tau, double kappa, double omega)
{
    CV_INSTRUMENT_REGION();

    checkParams(nu, tau, kappa, omega);

    Mat hist = _hist.getMat();
    CV_Assert(!hist.empty());
    CV_Assert(hist.dims <= 2 && hist.channels() == 1);
    CV_Assert(hist.rows == 1 || hist.cols == 1);
    CV_Assert(hist.total() >= 2 && hist.total() < (size_t)INT_MAX);

    Mat hist64;
    hist.convertTo(hist64, CV_64F); // newly allocated, hence continuous
    const int N = (int)hist64.total();
    const double* n = hist64.ptr<double>();

    for (int i = 0; i < N; i++)
        CV_Assert(!cvIsNaN(n[i]) && !cvIsInf(n[i]) && n[i] >= 0);

    return thresholdFromHist(n, N, nu, tau, kappa, omega);
}

double thresholdGHT(InputArray _src, OutputArray _dst, double maxValue, int type,
                    double nu, double tau, double kappa, double omega)
{
    CV_INSTRUMENT_REGION();

    checkParams(nu, tau, kappa, omega);

    Mat src = _src.getMat();
    CV_Assert(!src.empty());
    CV_CheckType(src.type(), src.type() == CV_8UC1 || src.type() == CV_16UC1,
                 "thresholdGHT supports CV_8UC1 and CV_16UC1 images");
    CV_Assert((type & (THRESH_OTSU | THRESH_TRIANGLE)) == 0);

    const int N = src.depth() == CV_8U ? 256 : 65536;
    std::vector<double> hist(N, 0.);

    // Row by row (rows are not merged for continuous images, so no width * height in int).
    for (int y = 0; y < src.rows; y++)
    {
        if (src.depth() == CV_8U)
        {
            const uchar* p = src.ptr<uchar>(y);
            for (int x = 0; x < src.cols; x++)
                hist[p[x]] += 1.;
        }
        else
        {
            const ushort* p = src.ptr<ushort>(y);
            for (int x = 0; x < src.cols; x++)
                hist[p[x]] += 1.;
        }
    }

    const double thresh = thresholdFromHist(hist.data(), N, nu, tau, kappa, omega);

    // cv::threshold uses cvFloor(thresh) for CV_8U and CV_16U, and for integer pixel values
    // "src > thresh" and "src > cvFloor(thresh)" are the same condition. The unrounded value
    // is returned to stay consistent with computeThresholdGHT().
    cv::threshold(src, _dst, thresh, maxValue, type);
    return thresh;
}

}} // namespace cv::ximgproc
