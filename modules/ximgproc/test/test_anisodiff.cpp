// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.
#include "test_precomp.hpp"

namespace opencv_test { namespace {

TEST(ximgproc_AnisotropicDiffusion, regression)
{
    string folder = string(cvtest::TS::ptr()->get_data_path()) + "cv/shared/";
    string original_path = folder + "fruits.png";

    Mat original = imread(original_path, IMREAD_COLOR);

    ASSERT_FALSE(original.empty()) << "Could not load input image " << original_path;
    ASSERT_EQ(3, original.channels()) << "Load color input image " << original_path;

    Mat result;
    float alpha = 1.0f;
    float K = 0.02f;
    int niters = 10;
    ximgproc::anisotropicDiffusion(original, result, alpha, K, niters);

    double adiff_psnr = cvtest::PSNR(original, result);
    //printf("psnr=%.2f\n", adiff_psnr);
    ASSERT_GT(adiff_psnr, 25.0);
}

TEST(ximgproc_AnisotropicDiffusion, max_gradient_weight)
{
    // Black and white neighbours give |dB| + |dG| + |dR| = 3*255,
    // which addresses the last entry of the weights table.
    Mat src(32, 40, CV_8UC3);
    for (int y = 0; y < src.rows; y++)
        for (int x = 0; x < src.cols; x++)
            src.at<Vec3b>(y, x) = Vec3b::all(((x + y) & 1) ? 255 : 0);

    const float alpha = 0.125f;
    const float K = 1.0f;
    Mat result;
    ximgproc::anisotropicDiffusion(src, result, alpha, K, 1);

    // 4 of 8 neighbours differ by 255 in each channel, their weight is exp(-1/K^2)
    const int delta = cvRound(alpha * 4 * 255 * std::exp(-1.0 / (K * K)));
    Mat expected(src.size(), src.type());
    for (int y = 0; y < src.rows; y++)
        for (int x = 0; x < src.cols; x++)
            expected.at<Vec3b>(y, x) = Vec3b::all(saturate_cast<uchar>(((x + y) & 1) ? 255 - delta : delta));

    // skip the outermost pixels: the replicated border breaks the checkerboard there
    Rect inner(1, 1, src.cols - 2, src.rows - 2);
    EXPECT_LE(cvtest::norm(result(inner), expected(inner), NORM_INF), 1);
}

TEST(ximgproc_AnisotropicDiffusion, border_is_updated_on_each_iteration)
{
    RNG rng(1573);
    Mat src(40, 53, CV_8UC3);
    rng.fill(src, RNG::UNIFORM, 0, 256);

    const float alpha = 0.1f;
    const float K = 1.0f;
    const int niters = 4;
    Mat result;
    ximgproc::anisotropicDiffusion(src, result, alpha, K, niters);

    // niters iterations in a single call must be the same as niters calls with a single iteration
    Mat expected = src.clone();
    for (int i = 0; i < niters; i++)
    {
        Mat temp;
        ximgproc::anisotropicDiffusion(expected, temp, alpha, K, 1);
        expected = temp;
    }
    EXPECT_EQ(0, cvtest::norm(result, expected, NORM_INF));

    // and the result must be reproducible
    Mat result2;
    ximgproc::anisotropicDiffusion(src, result2, alpha, K, niters);
    EXPECT_EQ(0, cvtest::norm(result, result2, NORM_INF));
}

}} // namespace
