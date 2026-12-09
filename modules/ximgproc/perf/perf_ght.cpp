// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.

#include "perf_precomp.hpp"

namespace opencv_test { namespace {

typedef tuple<Size, MatType> ThresholdGHTPerfTestParam;
typedef perf::TestBaseWithParam<ThresholdGHTPerfTestParam> ThresholdGHTPerfTest;

PERF_TEST_P(ThresholdGHTPerfTest, perf,
    testing::Combine(
        testing::Values(TYPICAL_MAT_SIZES),
        testing::Values(CV_8UC1, CV_16UC1)
    )
)
{
    Size srcSize = get<0>(GetParam());
    int  srcType = get<1>(GetParam());

    Mat src(srcSize, srcType);
    Mat dst(srcSize, srcType);

    declare.in(src, WARMUP_RNG).out(dst);

    const double maxValue = srcType == CV_8UC1 ? 255. : 65535.;
    const double nu = 0.05 * (double)src.total();

    TEST_CYCLE()
    {
        thresholdGHT(src, dst, maxValue, THRESH_BINARY, nu, 4.0, 0.0, 0.5);
    }

    SANITY_CHECK_NOTHING();
}

typedef perf::TestBaseWithParam<int> ComputeThresholdGHTPerfTest;

PERF_TEST_P(ComputeThresholdGHTPerfTest, perf, testing::Values(256, 65536))
{
    const int bins = GetParam();

    Mat hist(1, bins, CV_32F);
    cv::randu(hist, 0, 1000); // counts must be non-negative, so WARMUP_RNG is not used
    declare.in(hist);

    double thresh = 0;
    TEST_CYCLE()
    {
        thresh = computeThresholdGHT(hist, 100.0, 4.0, 10.0, 0.3);
    }
    CV_UNUSED(thresh);

    SANITY_CHECK_NOTHING();
}

} }
