IDIFF :: Improve electron diffraction patterns
----------------------------------------------

* IDIFF = improvement/processing of electron diffraction patterns.
* The improvements include:
	- bkg2d = background subtraction for 2D-arrays/images
	- deconv = advanced deconvolution methods (beyond RL)
	- peaks = functions to detect peaks on 2D diffraction patterns
	- psf = functions to estimate 2D-PSF = 2D point spread function
	- sim2ddiff = simulate 2D monocrystal diffraction patterns
	- sim4dstem = simulate 4D-STEM datasets with defined SNR ratio


Quick start
-----------

* The IDIFF library is usually not used directly.
* Instead, it is employed in our diffraction-related packages:
	- [STEMDIFF](https://pypi.org/project/stemdiff/) =
	  convert 4D-STEM-in-SEM data to 2D powder diffraction pattern
	- [EDIFF](https://pypi.org/project/ediff/) =
	  compare experimental ED diffractograms with theoretically calculated


Installation
------------

* Installation of idiff:
	- `pip install idiff`
* Additional packages (auto-installed with idiff if not present):
	- Standard sci-libraries: `numpy`, `matplotlib`, `scipy`,
	- Additional libs: `stemdiff`, `scikit-image`, `opencv-python`, `tqdm`
	- Library to run ML models: `onnxruntime` (possible conflicts with PyQt!)


Documentation, help and examples
--------------------------------

* TODO = to be finalized, but the basics are available:
	- All IDIFF modules, classes, and functions should have docstrings.
	- Auto-generated HTML documentation is available on
	  [www](https://mirekslouf.github.io/idiff/docs/pdoc.html/idiff.html).
	

Versions of IDIFF
-----------------

* Version 0.1 = modules with basic functions {bkg2d, psf, deconv}
* Version 0.2 = TODO: fixes in v.0.1 + simulations of 4D-STEM datasets
