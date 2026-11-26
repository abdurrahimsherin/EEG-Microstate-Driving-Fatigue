# EEG Microstate Analysis of Driving Fatigue

This repository contains extracted EEG features, preprocessing quality-control files, and Python scripts for a simulated driving fatigue study involving 19 selected participants. The analysis dataset comprises 2,658 EEG epochs (1,592 Alert and 1,066 Fatigue).

## Repository contents

| Folder or file | Description |
| --- | --- |
| `Extracted_Features_Files.zip` | Extracted EEG microstate, power spectral density (PSD), statistical, and entropy features for the Alert and Fatigue conditions. |
| `Preprocessed_Selected_19_Files.zip` | Preprocessing metadata, bad-channel detection reports, channel interpolation records, ICA component maps, ICLabel probabilities, original event annotations, and technical verification reports for the 19 selected participants. Continuous EEG and ICA decomposition FIF files are not included. |
| `Preprocessing.py` | EEG preprocessing, including channel selection, resampling, filtering, bad-channel detection, ICA, channel interpolation, and average referencing. |
| `Microstate_Feature_Extraction.py` | EEG microstate analysis and extraction of 42 microstate features. |
| `PSD_Features_Extraction.py` | Extraction of five PSD features. |
| `Statistical_Features_Extraction.py` | Extraction of five time-domain statistical features. |
| `Entropy_Features_Extraction.py` | Extraction of five EEG entropy features. |

## Data source

The original EEG recordings are from the publicly available sustained-attention driving dataset published by Cao et al. (2019). The original recordings are not included in this repository and are required to reproduce preprocessing. Local input and output paths in the scripts may need to be adjusted before execution.
