# GRL-2026-paper-figures

Notebooks and Python scripts for data analysis and plotting main figures. This repository makes extensive use of the functions defined in notebooks within [Kd-sensitivity-analysis](https://github.com/knlowman/Kd-sensitivity-analysis).

- `export_OHC_SST_data.ipynb` was used for obtaining the data from model output and exporting the necessary data to netCDF files (available in the accompanying data repository for this paper).

- `OHC_SST_main_figures.ipynb` and `SSL_main_figures.ipynb` are for analysis of the ocean heat content (OHC) and mean sea surface temperature (SST) anomalies and steric sea level (SSL) anomalies, respectively.

- `compute_SLA.py` and the other two .py files were used for computing SSL anomalies for ensemble members and ensemble means and exporting the computed anomalies to netCDF files (available in the data repository). `submit_SLA.sh` and the other two .sh files are required to submit the corresponding Python scripts as batch jobs.
