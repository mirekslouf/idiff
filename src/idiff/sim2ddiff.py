'''
Module : idiff.sim2ddiff
------------------------
Simulate 2D monocrystal difractograms with defined signal-to-noise ratio.

The simulated diffration pattern have the following features:

* Based on real crystal structures (crystals described by CIF-files).
* Diffs are spheres, not points => important for random directions/sections.
* Defined ratio among diffraction intensity, amorphous background, and noise. 
 
Technical notes:

* CIF = Crystallographic Information File = description of crystal structure.
    - CIF-files can be generated or obtained from crystallographic databases.
    - Crystallography Open Database: https://www.crystallography.net/cod
* Multiple functions generating 2D monocrystal diffraction patterns:
    - level 1: point diffractions without background and noise
    - level 2: circle diffractions without backgound and noise
    - level 3: circle diffractions with background
    - level 4: circle diffractions with background and noise
'''

pass