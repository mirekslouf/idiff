'''
Module : idiff.sim4dstem
------------------------
Simulate 4D-STEM datasets with defined signal-to-noise ratio.

The simulated diffration pattern have the following features:

* Based on real crystal structures (crystals described by CIF-files).
* Diffs are spheres, not points => important for random directions/sections.
* Defined ratio among diffraction intensity, amorphous background, and noise. 
 
Technical notes:

* CIF = Crystallographic Information File = description of crystal structure.
    - CIF-files can be generated or obtained from crystallographic databases.
    - Crystallography Open Database: https://www.crystallography.net/cod
* Multiple functions generating 2D monocrystal diffraction patterns:
    - taken from sister module sim2ddiff
    - the functions in sim2ddiff with multiple levels clean, with bkg, noise...
'''

pass