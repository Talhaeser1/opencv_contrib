/*
 * C++ sample to demonstrate Generalized Histogram Thresholding (GHT).
 */

#include <iostream>
#include "opencv2/core.hpp"
#include "opencv2/highgui.hpp"
#include "opencv2/imgcodecs.hpp"
#include "opencv2/imgproc.hpp"
#include "opencv2/ximgproc.hpp"

using namespace std;
using namespace cv;
using namespace cv::ximgproc;

int main(int argc, char** argv)
{
    if (argc != 2)
    {
        cout << "Usage: ./ght_thresholding [IMAGE]\n";
        return 1;
    }
    Mat src = imread(argv[1], IMREAD_GRAYSCALE);
    if (src.empty())
    {
        cout << "Could not read " << argv[1] << endl;
        return 1;
    }

    Mat met, otsu, ght;
    // Default parameters: Minimum Error Thresholding.
    double tMet = thresholdGHT(src, met, 255, THRESH_BINARY);
    // Very strong variance prior with a tiny tau: Otsu's method.
    double tOtsu = thresholdGHT(src, otsu, 255, THRESH_BINARY, 1e60, 1e-15);
    // In between: nu is relative to the number of pixels, tau is in intensity levels.
    double nu = 0.05 * (double)src.total();
    double tGht = thresholdGHT(src, ght, 255, THRESH_BINARY, nu, 4.0);

    cout << "MET case:  " << tMet << "\nOtsu case: " << tOtsu << "\nGHT:       " << tGht << endl;

    imshow("Source", src);
    imshow("GHT (MET case)", met);
    imshow("GHT (Otsu case)", otsu);
    imshow("GHT", ght);
    waitKey();
    return 0;
}
