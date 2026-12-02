'''
Package: IDIFF
--------------
IDIFF = functions to Improve DIFFraction patterns.

* idiff.bkg2d     = background subtraction for 2D-arrays/images
* idiff.deconv    = advanced deconvolution methods (beyond RL)
* idiff.peaks     = functions to detect peaks on 2D diffraction patterns
* idiff.psf       = functions to estimate 2D-PSF = 2D point spread function
* idiff.sim2ddiff = simulate 2D monocrystal diffraction patterns
* idiff.sim4dstem = simulate 4D-STEM datasets with defined SNR ratio       

The modules/functions are employed in our diffraction-related packages:

* STEMDIFF = convert 4D-STEM datasets to 2D-powder diffractograms
* EDIFF    = compare 2D-diffratograms with theoretically calculated. 
'''

__version__ = "0.1.5"

import idiff.bkg2d
import idiff.deconv
import idiff.peaks
import idiff.psf
import idiff.sim2ddiff
import idiff.sim4dstem
