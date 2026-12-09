// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.

#include "test_precomp.hpp"

namespace opencv_test { namespace {

// "Otsu case" of Table 1 in the GHT paper.
const double OTSU_NU = 1e60;
const double OTSU_TAU = 1e-15;

// Random image drawn from a mixture of two Gaussians.
// separated == true:  narrow, distant modes (empty bins between them, some clipping).
// separated == false: wide, overlapping modes (every bin between the modes is populated).
static Mat makeMixture(RNG& rng, int depth, bool separated, double& m0, double& m1,
                       bool unsaturated = false)
{
    const double hi = depth == CV_8U ? 255. : 65535.;
    const Size sz(rng.uniform(48, 200), rng.uniform(48, 200));
    double s0, s1;
    if (unsaturated)
    {
        m0 = rng.uniform(0.2, 0.35) * hi;   m1 = rng.uniform(0.65, 0.8) * hi;
        s0 = rng.uniform(0.02, 0.04) * hi;  s1 = rng.uniform(0.02, 0.04) * hi;
    }
    else if (separated)
    {
        m0 = rng.uniform(0.1, 0.4) * hi;    m1 = rng.uniform(0.6, 0.9) * hi;
        s0 = rng.uniform(0.02, 0.08) * hi;  s1 = rng.uniform(0.02, 0.08) * hi;
    }
    else
    {
        m0 = rng.uniform(0.25, 0.45) * hi;  m1 = rng.uniform(0.55, 0.75) * hi;
        s0 = rng.uniform(0.08, 0.15) * hi;  s1 = rng.uniform(0.08, 0.15) * hi;
    }
    const double frac = rng.uniform(0.2, 0.8);

    Mat lo(sz, CV_64F), up(sz, CV_64F), sel(sz, CV_64F);
    rng.fill(lo, RNG::NORMAL, m0, s0);
    rng.fill(up, RNG::NORMAL, m1, s1);
    rng.fill(sel, RNG::UNIFORM, 0., 1.);
    Mat pickLow = sel < frac;
    lo.copyTo(up, pickLow);

    Mat img;
    up.convertTo(img, depth); // rounds and saturates
    return img;
}

static Mat histOf(const Mat& img)
{
    const int N = img.depth() == CV_8U ? 256 : 65536;
    Mat hist = Mat::zeros(1, N, CV_64F);
    for (int y = 0; y < img.rows; y++)
        for (int x = 0; x < img.cols; x++)
            hist.at<double>(img.depth() == CV_8U ? (int)img.at<uchar>(y, x) : (int)img.at<ushort>(y, x)) += 1.;
    return hist;
}

// Deterministic 256-bin histograms; the expected values below were produced by the NumPy
// reference implementation that accompanies this patch.
static Mat fixedHist(int kind)
{
    Mat h = Mat::zeros(1, 256, CV_64F);
    double* n = h.ptr<double>();
    for (int i = 0; i < 256; i++)
    {
        if (kind == 0)       // dense
            n[i] = (i * 37 + 11) % 101 + 1;
        else if (kind == 1)  // sparse
            n[i] = (i * i) % 7 == 0 ? (i * 13) % 50 : 0;
        else                 // two modes and a saturated bin
        {
            if (i >= 40 && i < 70) n[i] = (i - 40) * 3 + 5;
            if (i >= 150 && i < 200) n[i] = 200 - std::abs(i - 150 - 25) * 4;
            if (i == 255) n[i] = 400;
        }
    }
    return h;
}

TEST(ximgproc_GHT, regression_fixed_histograms)
{
    const double params[6][4] = {
        { 0, 0, 0, 0.5 },                 // MET case
        { OTSU_NU, OTSU_TAU, 0, 0.5 },    // Otsu case
        { 200, 2, 0, 0.5 },
        { 50, 1, 1000, 0.1 },
        { 0, 0, 1e60, 0.3 },              // weighted percentile case
        { 759250124.9940125, 8.724061861322062, 4987896.159284373, 0.10511205190671431 } // Table 1
    };
    const double expected[3][6] = {
        { 254.0, 127.0,   7.0,  26.0,  76.0, 32.0 },
        {  10.0, 129.0,  10.0,  10.0,  80.0, 24.0 },
        { 226.5, 109.0, 109.0, 109.0, 160.0, 65.0 }
    };
    for (int k = 0; k < 3; k++)
    {
        Mat hist = fixedHist(k);
        for (int p = 0; p < 6; p++)
        {
            SCOPED_TRACE(cv::format("histogram %d, parameter set %d", k, p));
            EXPECT_EQ(expected[k][p], cv::ximgproc::computeThresholdGHT(
                hist, params[p][0], params[p][1], params[p][2], params[p][3]));
        }
    }
}

TEST(ximgproc_GHT, histogram_layouts_and_depths)
{
    Mat hist = fixedHist(2);
    const double ref = cv::ximgproc::computeThresholdGHT(hist, 200, 2);
    Mat col = hist.t(), h32, h32s;
    hist.convertTo(h32, CV_32F);
    hist.convertTo(h32s, CV_32S);
    EXPECT_EQ(ref, cv::ximgproc::computeThresholdGHT(col, 200, 2));
    EXPECT_EQ(ref, cv::ximgproc::computeThresholdGHT(h32, 200, 2));
    EXPECT_EQ(ref, cv::ximgproc::computeThresholdGHT(h32s, 200, 2));
}

// Overlapping modes: the Otsu optimum is a single split, thresholds must be identical.
TEST(ximgproc_GHT, otsu_case_unique_optimum)
{
    RNG rng(5);
    for (int iter = 0; iter < 100; iter++)
    {
        double m0, m1;
        Mat img = makeMixture(rng, CV_8U, false, m0, m1);
        Mat dstOtsu, dstGht;
        const double tOtsu = cv::threshold(img, dstOtsu, 0, 255, THRESH_BINARY | THRESH_OTSU);
        const double tGht = cv::ximgproc::thresholdGHT(img, dstGht, 255, THRESH_BINARY, OTSU_NU, OTSU_TAU);
        EXPECT_EQ(tOtsu, tGht) << "iteration " << iter;
        EXPECT_EQ(0, cvtest::norm(dstOtsu, dstGht, NORM_INF));
    }
}

// Separated modes: the splits inside the empty gap between the modes tie (they differ only by
// empty bins). cv::threshold returns the first one, GHT their mean; for such contiguous ties the
// binarization must be identical.
static void checkOtsuCaseWithGap(int depth, int count)
{
    RNG rng(7);
    const double maxValue = depth == CV_8U ? 255. : 65535.;
    for (int iter = 0; iter < count; iter++)
    {
        double m0, m1;
        Mat img = makeMixture(rng, depth, true, m0, m1);
        Mat dstOtsu, dstGht;
        const double tOtsu = cv::threshold(img, dstOtsu, 0, maxValue, THRESH_BINARY | THRESH_OTSU);
        const double tGht = cv::ximgproc::thresholdGHT(img, dstGht, maxValue, THRESH_BINARY, OTSU_NU, OTSU_TAU);
        EXPECT_GE(tGht, tOtsu) << "iteration " << iter;
        EXPECT_EQ(img.type(), dstGht.type());
        EXPECT_EQ(0, cvtest::norm(dstOtsu, dstGht, NORM_INF)) << "iteration " << iter;
    }
}

TEST(ximgproc_GHT, otsu_case_with_gap_8u) { checkOtsuCaseWithGap(CV_8U, 100); }
TEST(ximgproc_GHT, otsu_case_with_gap_16u) { checkOtsuCaseWithGap(CV_16U, 20); }

TEST(ximgproc_GHT, threshold_between_mixture_means)
{
    RNG rng(21);
    for (int iter = 0; iter < 50; iter++)
    {
        for (int depth : { CV_8U, CV_16U })
        {
            double m0, m1;
            Mat img = makeMixture(rng, depth, true, m0, m1, true);
            const double scale = depth == CV_8U ? 1. : 257.; // tau is in intensity levels
            const double maxValue = depth == CV_8U ? 255. : 65535.;
            Mat dst;
            double t = cv::ximgproc::thresholdGHT(img, dst, maxValue); // MET case
            EXPECT_TRUE(m0 < t && t < m1) << "MET: " << m0 << " " << t << " " << m1;
            t = cv::ximgproc::thresholdGHT(img, dst, maxValue, THRESH_BINARY, OTSU_NU, OTSU_TAU);
            EXPECT_TRUE(m0 < t && t < m1) << "Otsu: " << m0 << " " << t << " " << m1;
            t = cv::ximgproc::thresholdGHT(img, dst, maxValue, THRESH_BINARY, 200, 2 * scale);
            EXPECT_TRUE(m0 < t && t < m1) << "GHT: " << m0 << " " << t << " " << m1;
            t = cv::ximgproc::thresholdGHT(img, dst, maxValue, THRESH_BINARY, 200, 2 * scale, 50, 0.5);
            EXPECT_TRUE(m0 < t && t < m1) << "GHT+beta: " << m0 << " " << t << " " << m1;
        }
    }
}

// nu = 0: a class made of one saturated bin has zero variance and is split off; a small
// variance prior restores the threshold between the two modes.
TEST(ximgproc_GHT, met_case_saturated_bin)
{
    RNG rng(23);
    Mat lo(100, 100, CV_64F), up(100, 100, CV_64F), sel(100, 100, CV_64F);
    rng.fill(lo, RNG::NORMAL, 70., 10.);
    rng.fill(up, RNG::NORMAL, 180., 10.);
    rng.fill(sel, RNG::UNIFORM, 0., 1.);
    lo.copyTo(up, sel < 0.5);
    Mat img;
    up.convertTo(img, CV_8U);
    img.rowRange(0, 5).setTo(255);

    Mat dst;
    const double tMet = cv::ximgproc::thresholdGHT(img, dst, 255);
    EXPECT_GT(tMet, 180.);
    EXPECT_EQ(0, cvtest::norm(dst, img == 255, NORM_INF));
    const double t = cv::ximgproc::thresholdGHT(img, dst, 255, THRESH_BINARY, 1., 1.);
    EXPECT_TRUE(70. < t && t < 180.) << t;
}

// kappa -> infinity: the split maximizes omega * log(p0) + (1 - omega) * log(1 - p0).
TEST(ximgproc_GHT, weighted_percentile_case)
{
    RNG rng(31);
    const double omegas[] = { 0.05, 0.25, 0.5, 0.7, 0.93 };
    for (int iter = 0; iter < 20; iter++)
    {
        Mat hist(1, 256, CV_64F);
        double total = 0, maxCount = 0;
        for (int i = 0; i < 256; i++)
        {
            hist.at<double>(i) = rng.uniform(1, 1000);
            total += hist.at<double>(i);
            maxCount = std::max(maxCount, hist.at<double>(i));
        }
        for (double omega : omegas)
        {
            int best = -1;
            double bestCrit = -std::numeric_limits<double>::max(), cum = 0, p0AtBest = 0;
            for (int i = 0; i < 255; i++)
            {
                cum += hist.at<double>(i);
                const double p0 = cum / total;
                const double crit = omega * std::log(p0) + (1 - omega) * std::log(1 - p0);
                if (crit > bestCrit) { bestCrit = crit; best = i; p0AtBest = p0; }
            }
            const double t = cv::ximgproc::computeThresholdGHT(hist, 0, 0, 1e60, omega);
            EXPECT_EQ((double)best, t) << "omega=" << omega;
            EXPECT_LE(std::abs(p0AtBest - omega), maxCount / total);
        }
    }
}

TEST(ximgproc_GHT, single_color_and_two_valued_images)
{
    const int depths[] = { CV_8U, CV_16U };
    for (int depth : depths)
    {
        const double maxValue = depth == CV_8U ? 255. : 65535.;
        const double values[] = { 0., depth == CV_8U ? 77. : 40000., maxValue };
        for (double v : values)
        {
            Mat img(16, 16, depth, Scalar(v)), dst;
            double t = cv::ximgproc::thresholdGHT(img, dst, maxValue);
            EXPECT_FALSE(cvIsNaN(t) || cvIsInf(t));
            int nz = countNonZero(dst);
            EXPECT_TRUE(nz == 0 || nz == (int)dst.total());
            t = cv::ximgproc::thresholdGHT(img, dst, maxValue, THRESH_BINARY, 10, 1, 5, 0.3);
            EXPECT_FALSE(cvIsNaN(t) || cvIsInf(t));
            nz = countNonZero(dst);
            EXPECT_TRUE(nz == 0 || nz == (int)dst.total());
        }

        const double lo = depth == CV_8U ? 50. : 1000., hi = depth == CV_8U ? 200. : 60000.;
        Mat img(20, 20, depth, Scalar(lo)), dst;
        img.colRange(7, 20).setTo(hi);
        const double prm[3][2] = { { 0, 0 }, { OTSU_NU, OTSU_TAU }, { 50, 1 } };
        for (int p = 0; p < 3; p++)
        {
            const double t = cv::ximgproc::thresholdGHT(img, dst, maxValue, THRESH_BINARY, prm[p][0], prm[p][1]);
            EXPECT_TRUE(lo <= t && t < hi) << t;
            EXPECT_EQ(13 * 20, countNonZero(dst));
            EXPECT_EQ(0, countNonZero(dst.colRange(0, 7)));
        }
    }
}

// Ties between splits that are separated by non-empty bins: the mean (rule of the paper) is
// returned although it is not a maximizer itself. Documented behaviour, see ght.hpp.
TEST(ximgproc_GHT, non_contiguous_tie_returns_mean)
{
    // MET case: splits 1 and 3 share the maximal score, split 2 scores lower.
    Mat hist = Mat_<double>({1, 6}, {0, 2, 1, 1, 2, 0});
    EXPECT_EQ(2., cv::ximgproc::computeThresholdGHT(hist));

    // Otsu case: all six splits tie, but "0 | 3, 6" and "0, 3 | 6" are different binarizations.
    Mat hist3 = Mat_<double>({1, 7}, {5, 0, 0, 5, 0, 0, 5});
    EXPECT_EQ(2.5, cv::ximgproc::computeThresholdGHT(hist3, OTSU_NU, OTSU_TAU));
}

TEST(ximgproc_GHT, all_zero_histogram)
{
    // Every split has the same score: the mean of the candidate bins 0..254 is returned.
    EXPECT_EQ(127., cv::ximgproc::computeThresholdGHT(Mat::zeros(1, 256, CV_32F)));
}

TEST(ximgproc_GHT, threshold_types_and_non_continuous_input)
{
    RNG rng(61);
    double m0, m1;
    Mat big = makeMixture(rng, CV_8U, false, m0, m1);
    Mat roi = big(Rect(3, 5, big.cols - 7, big.rows - 9)); // not continuous
    Mat roiCopy = roi.clone();
    const int types[] = { THRESH_BINARY, THRESH_BINARY_INV, THRESH_TRUNC, THRESH_TOZERO, THRESH_TOZERO_INV };
    for (int type : types)
    {
        Mat dst, ref;
        const double t = cv::ximgproc::thresholdGHT(roi, dst, 200, type, 100, 3);
        EXPECT_EQ(t, cv::ximgproc::computeThresholdGHT(histOf(roiCopy), 100, 3));
        cv::threshold(roiCopy, ref, t, 200, type);
        EXPECT_EQ(0, cvtest::norm(ref, dst, NORM_INF)) << "type " << type;
    }
}

TEST(ximgproc_GHT, invalid_arguments)
{
    Mat hist = fixedHist(0), dst;
    EXPECT_THROW(cv::ximgproc::computeThresholdGHT(hist, -1), cv::Exception);
    EXPECT_THROW(cv::ximgproc::computeThresholdGHT(hist, 0, -1), cv::Exception);
    EXPECT_THROW(cv::ximgproc::computeThresholdGHT(hist, 0, 0, -1), cv::Exception);
    EXPECT_THROW(cv::ximgproc::computeThresholdGHT(hist, 0, 0, 0, -0.1), cv::Exception);
    EXPECT_THROW(cv::ximgproc::computeThresholdGHT(hist, 0, 0, 0, 1.1), cv::Exception);
    EXPECT_THROW(cv::ximgproc::computeThresholdGHT(hist, std::numeric_limits<double>::infinity()), cv::Exception);
    EXPECT_THROW(cv::ximgproc::computeThresholdGHT(hist, 0, 0, std::numeric_limits<double>::quiet_NaN()), cv::Exception);
    EXPECT_THROW(cv::ximgproc::computeThresholdGHT(Mat()), cv::Exception);
    EXPECT_THROW(cv::ximgproc::computeThresholdGHT(Mat::ones(1, 1, CV_32F)), cv::Exception);
    EXPECT_THROW(cv::ximgproc::computeThresholdGHT(Mat::ones(4, 4, CV_32F)), cv::Exception);
    Mat negative = hist.clone();
    negative.at<double>(3) = -1;
    EXPECT_THROW(cv::ximgproc::computeThresholdGHT(negative), cv::Exception);

    EXPECT_THROW(cv::ximgproc::thresholdGHT(Mat(), dst, 255), cv::Exception);
    EXPECT_THROW(cv::ximgproc::thresholdGHT(Mat::zeros(4, 4, CV_32F), dst, 255), cv::Exception);
    EXPECT_THROW(cv::ximgproc::thresholdGHT(Mat::zeros(4, 4, CV_8UC3), dst, 255), cv::Exception);
    EXPECT_THROW(cv::ximgproc::thresholdGHT(Mat::zeros(4, 4, CV_8U), dst, 255, THRESH_BINARY | THRESH_OTSU), cv::Exception);
}

}} // namespace
