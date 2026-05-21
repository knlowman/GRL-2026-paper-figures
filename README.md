# GRL-2026-paper-figures

Notebooks for plotting main figures. The notebooks rely on analysis and plotting functions found in the repository Kd-sensitivity-analysis, found at https://github.com/knlowman/Kd-sensitivity-analysis.

export_OHC_SST_data.ipynb was used for obtaining the data from model output and exporting the necessary data to netcdf files (which are all available in the data repository).
OHC_SST_main_figures.ipynb and SSL_main_figures.ipynb are for analysis of the ocean heat content (OHC) and mean sea surface temperature (SST) anomalies and steric sea level (SSL) anomalies, respectively.
compute_SLA.py and the other two .py files were used for computing SSL anomalies for ensemble members and ensemble means and exporting the computed anomalies to netcdf files (available in the data repository). submit_SLA.sh and the other two .sh files are required to submit the corresponding Python scripts as batch jobs.
