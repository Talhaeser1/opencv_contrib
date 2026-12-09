# This file is part of OpenCV project.
# It is subject to the license terms in the LICENSE file found in the top-level directory
# of this distribution and at http://opencv.org/license.html.

import sys

import cv2 as cv

if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: ght_thresholding.py IMAGE")
        sys.exit(1)
    src = cv.imread(sys.argv[1], cv.IMREAD_GRAYSCALE)
    if src is None:
        print("Could not read", sys.argv[1])
        sys.exit(1)

    # Python signature: thresholdGHT(src, maxValue[, dst[, type[, nu[, tau[, kappa[, omega]]]]]])
    # -> retval, dst.  dst comes before type, so type is passed by name.
    # Default parameters: Minimum Error Thresholding.
    t_met, met = cv.ximgproc.thresholdGHT(src, 255, type=cv.THRESH_BINARY)
    # Very strong variance prior with a tiny tau: Otsu's method.
    t_otsu, otsu = cv.ximgproc.thresholdGHT(src, 255, type=cv.THRESH_BINARY, nu=1e60, tau=1e-15)
    # In between: nu is relative to the number of pixels, tau is in intensity levels.
    t_ght, ght = cv.ximgproc.thresholdGHT(src, 255, type=cv.THRESH_BINARY, nu=0.05 * src.size, tau=4.0)

    # The threshold can also be computed from a histogram.
    hist = cv.calcHist([src], [0], None, [256], [0, 256])
    assert cv.ximgproc.computeThresholdGHT(hist, nu=0.05 * src.size, tau=4.0) == t_ght

    print("MET case: ", t_met)
    print("Otsu case:", t_otsu)
    print("GHT:      ", t_ght)
    cv.imshow("Source", src)
    cv.imshow("GHT (MET case)", met)
    cv.imshow("GHT (Otsu case)", otsu)
    cv.imshow("GHT", ght)
    cv.waitKey()
