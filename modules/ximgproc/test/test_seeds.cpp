// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.
#include "test_precomp.hpp"

namespace opencv_test { namespace {

TEST(ximgproc_SuperpixelSEEDS, small_image)
{
    RNG rng(0);
    const Size sizes[] = { Size(16, 16), Size(10, 10), Size(8, 8), Size(5, 5) };
    for (size_t i = 0; i < sizeof(sizes) / sizeof(sizes[0]); i++)
    {
        Mat img(sizes[i], CV_8UC3);
        rng.fill(img, RNG::UNIFORM, 0, 256);
        Ptr<SuperpixelSEEDS> seeds = createSuperpixelSEEDS(img.cols, img.rows, img.channels(), 100, 4);
        seeds->iterate(img, 4);
        Mat labels;
        seeds->getLabels(labels);
        ASSERT_EQ(img.size(), labels.size());
        const int numSuperpixels = seeds->getNumberOfSuperpixels();
        double minVal = 0, maxVal = 0;
        minMaxLoc(labels, &minVal, &maxVal);
        EXPECT_GE(minVal, 0) << sizes[i];
        EXPECT_LT(maxVal, numSuperpixels) << sizes[i];
    }
}

TEST(ximgproc_SuperpixelSEEDS, thin_image)
{
    // 4 levels do not fit, fewer levels must be used
    Mat img(64, 10, CV_8UC3);
    RNG rng(0);
    rng.fill(img, RNG::UNIFORM, 0, 256);
    Ptr<SuperpixelSEEDS> seeds = createSuperpixelSEEDS(img.cols, img.rows, img.channels(), 10, 4);
    seeds->iterate(img, 4);
    Mat labels;
    seeds->getLabels(labels);
    ASSERT_EQ(img.size(), labels.size());
    double minVal = 0, maxVal = 0;
    minMaxLoc(labels, &minVal, &maxVal);
    EXPECT_GE(minVal, 0);
    EXPECT_LT(maxVal, seeds->getNumberOfSuperpixels());
}

TEST(ximgproc_SuperpixelSEEDS, too_small_image)
{
    EXPECT_THROW(createSuperpixelSEEDS(1, 1, 3, 10, 2), cv::Exception);
}

}} // namespace
