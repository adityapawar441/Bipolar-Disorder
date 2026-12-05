MindScreen held-out MRI samples

Choose one PNG or JPG from this folder in the local Brain imaging page. Record the model assignment before opening answer-key.csv. Each pair of file formats contains the same slice from one participant. The key gives the original study group. Use these four examples for manual testing and the full benchmark for performance estimates.

Selection
Start with the 174 unique bipolar-group and control-group participants in metadata_all_t1.csv, sorted by public participant ID. Recreate the original stratified holdout with scikit-learn train_test_split, test_size=0.25 and random_state=42. Walk the 44 entries in their returned order and take the first two from each group. Assign scan-01 through scan-04 in that order. The selection was fixed before checking model outputs.

Conversion
Reorient the original T1-weighted NIfTI volume to canonical RAS. Take the central axial slice at floor(z/2) in the benchmark array order. Clip to the first and 98th intensity percentiles, scale to 8-bit grayscale, and resize to 180 by 180 with bilinear interpolation. The PNG preserves these pixels. The JPG encodes the same slice at quality 85. The exported files have neutral names and technical encoding headers only.

Source
UCLA Consortium for Neuropsychiatric Phenomics LA5c Study. OpenNeuro accession ds000030, originally distributed by OpenfMRI. The study declares a CC0 license.
Dataset: https://doi.org/10.18112/openneuro.ds000030.v1.0.0
Study description: Poldrack et al. (2016), A phenome-wide examination of neural and cognitive function. https://doi.org/10.1038/sdata.2016.110
