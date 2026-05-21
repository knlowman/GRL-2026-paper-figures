#!/usr/bin/env python

import sys
from pathlib import Path
import warnings
warnings.filterwarnings("ignore")

import xarray as xr

import matplotlib
matplotlib.use("Agg")

from dask.distributed import Client
import argparse

# ---------------------------------------------------------------------
# Global notebook-style namespace
# ---------------------------------------------------------------------
myVars = globals()

# ---------------------------------------------------------------------
# Import converted notebook modules
# ---------------------------------------------------------------------
NOTEBOOK_DIR = Path("/home/Kiera.Lowman/Kd-sensitivity-analysis/py_scripts")
sys.path.insert(0, str(NOTEBOOK_DIR))

from read_and_calculate import *
from plotting_functions import *
from compute_ensemble_means import *
from sea_level_plot_functions import *
from time_series_plotting import *

# ---------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------
# Only the requested P10 experiment/profile combinations:
#   const_surf_0p018TW_1_200  - const_ctrl_1_200
#   const_therm_0p08TW_1_200  - const_ctrl_1_200
TARGETS = [
    {"profile": "surf",  "power": "0p018TW", "power_label": "0.018TW"},
    {"profile": "therm", "power": "0p08TW",  "power_label": "0.08TW"},
]

start = 1
end = 200

time_chunk = 25
level_variables = ["temp", "salt", "volcello"]
variant_list = ["steric"]

num_ens_mem_total = 6
omit_mem1 = True
num_members_to_save = num_ens_mem_total - (1 if omit_mem1 else 0)

SLA_DIR = Path("/work/Kiera.Lowman/SLA_output/")


# ---------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------
def _get_member_ds(name, ens_idx):
    list_name = f"{name}_mem_list"

    if list_name not in myVars:
        raise KeyError(f"Could not find {list_name} in myVars.")

    if ens_idx >= len(myVars[list_name]):
        raise IndexError(
            f"{list_name} only has {len(myVars[list_name])} members, "
            f"but ens_idx={ens_idx} was requested."
        )

    return myVars[list_name][ens_idx]


def calculate_p10_const_1860ctrl_member(
    start_year,
    end_year,
    ens_idx,
    targets=TARGETS,
    variant_list=("steric",),
    z_vals_ds=None,
    verbose=True,
):
    """
    Compute only const-1860ctrl steric sea-level anomalies for selected
    P10 experiment/profile combinations.

    Reads, for each target:
        const_ctrl_{start}_{end}_mem_list[ens_idx]
        const_{profile}_{power}_{start}_{end}_mem_list[ens_idx]

    Writes into myVars:
        const_{profile}_{power}_{start}_{end}_SLA_mem_list[ens_idx]
    """
    n_yrs = end_year - start_year + 1
    new_chunk = max(1, int(n_yrs / 5))

    ref_ds_name = f"const_ctrl_{start_year}_{end_year}"
    exp_ds_names = [
        f"const_{t['profile']}_{t['power']}_{start_year}_{end_year}"
        for t in targets
    ]

    all_needed_names = sorted(set([ref_ds_name] + exp_ds_names))

    if verbose:
        print("Datasets needed:", flush=True)
        for name in all_needed_names:
            print(f"  {name}_mem_list[{ens_idx}]", flush=True)

    prepped = {}
    for name in all_needed_names:
        if verbose:
            print(f"Preprocessing {name}_mem_list[{ens_idx}]...", flush=True)

        ds = _get_member_ds(name, ens_idx)
        prepped[name] = preprocess(ds, new_chunk, z_vals_ds=z_vals_ds)

        if verbose:
            print(f"Finished {name}_mem_list[{ens_idx}]", flush=True)

    ref_ds = prepped[ref_ds_name]
    abs_ref_state = momlevel.reference.setup_reference_state(ref_ds)

    for target in targets:
        prof = target["profile"]
        power = target["power"]
        exp_ds_name = f"const_{prof}_{power}_{start_year}_{end_year}"
        sla_name = f"const_{prof}_{power}_{start_year}_{end_year}_SLA"
        sla_list_name = f"{sla_name}_mem_list"

        if sla_list_name not in myVars:
            myVars[sla_list_name] = [None] * num_members_to_save

        exp_ds = prepped[exp_ds_name]

        if verbose:
            print(
                f"[const-1860ctrl] member={ens_idx} prof={prof} "
                f"power={power} EXP={exp_ds_name} REF={ref_ds_name}",
                flush=True,
            )

        out_ds = xr.Dataset()

        for variant in variant_list:
            slr_exp = momlevel.steric(
                exp_ds,
                reference=abs_ref_state,
                variant=variant,
                domain="global",
            )[0][variant]

            slr_ref = momlevel.steric(
                ref_ds,
                reference=abs_ref_state,
                variant=variant,
                domain="global",
            )[0][variant]

            out_ds[variant] = slr_exp - slr_ref

            if verbose:
                print(f"  Done {sla_list_name}[{ens_idx}] {variant}", flush=True)

        myVars[sla_list_name][ens_idx] = out_ds


def get_member_sla_filename_const(power, start, end, ens_idx):
    original_mem_num = ens_idx + 2 if omit_mem1 else ens_idx + 1
    return f"const_45deg_70yr_{power}_SLA_{start}_{end}_mem{original_mem_num}.nc"


def write_p10_const_sla_groups(
    start,
    end,
    ens_idx,
    targets,
    sla_dir,
):
    """
    Write one grouped NetCDF file per power level.

    Because only one profile is requested for each power, the outputs will be:
        const_45deg_70yr_0p018TW_SLA_1_200_memN.nc, group=surf
        const_45deg_70yr_0p08TW_SLA_1_200_memN.nc, group=therm
    """
    sla_dir = Path(sla_dir)
    sla_dir.mkdir(parents=True, exist_ok=True)

    original_mem_num = ens_idx + 2 if omit_mem1 else ens_idx + 1

    for target in targets:
        prof = target["profile"]
        power = target["power"]

        full_path = sla_dir / get_member_sla_filename_const(
            power, start, end, ens_idx
        )

        base_name = f"const_{prof}_{power}_{start}_{end}_SLA"
        list_name = f"{base_name}_mem_list"

        print(
            f"Writing {list_name}[{ens_idx}] "
            f"(original member {original_mem_num}) "
            f"to {full_path}, group={prof}",
            flush=True,
        )

        ds = myVars[list_name][ens_idx]
        if ds is None:
            raise ValueError(f"{list_name}[{ens_idx}] is None")

        ds_mem = ds.load()
        encoding = {
            v: {"zlib": False, "chunksizes": None}
            for v in ds_mem.data_vars
        }

        ds_mem.to_netcdf(
            full_path,
            mode="w",
            format="NETCDF4",
            engine="netcdf4",
            group=prof,
            encoding=encoding,
        )


# ---------------------------------------------------------------------
# Main workflow
# ---------------------------------------------------------------------
def main():
    SLA_DIR.mkdir(parents=True, exist_ok=True)

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--ens-idx",
        type=int,
        required=True,
        help=f"mem_list index to process: 0 through {num_members_to_save - 1}",
    )
    args = parser.parse_args()

    ens_idx = args.ens_idx

    if ens_idx < 0 or ens_idx >= num_members_to_save:
        raise ValueError(f"ens_idx must be between 0 and {num_members_to_save - 1}")

    original_mem_num = ens_idx + 2 if omit_mem1 else ens_idx + 1

    client = Client(
        n_workers=1,
        threads_per_worker=4,
        processes=False,
    )
    print(client, flush=True)

    print("Reading ensemble-member data with get_ens_means()", flush=True)

    for target in TARGETS:
        prof = target["profile"]
        power_input = target["power_label"]
        power_var_suff = target["power"]

        get_ens_means(
            "const",
            time_chunk,
            start,
            end,
            level_variables,
            profiles=[prof],
            power_inputs=[power_input],
            power_var_suff=[power_var_suff],
            pp_type="ts-annual",
            lat_bound=45,
            ramp_exp=True,
            num_ens_mem=num_ens_mem_total,
            omit_mem1=omit_mem1,
            verbose=True,
        )

    print("\n" + "=" * 80, flush=True)
    print(
        f"Calculating P10 const-1860ctrl SLA for original ensemble member "
        f"{original_mem_num} (mem_list index {ens_idx})",
        flush=True,
    )
    print("=" * 80, flush=True)

    calculate_p10_const_1860ctrl_member(
        start_year=start,
        end_year=end,
        ens_idx=ens_idx,
        targets=TARGETS,
        variant_list=variant_list,
        verbose=True,
    )

    print("\nWriting requested P10 const SLA files...", flush=True)

    write_p10_const_sla_groups(
        start=start,
        end=end,
        ens_idx=ens_idx,
        targets=TARGETS,
        sla_dir=SLA_DIR,
    )

    print("Done.", flush=True)


if __name__ == "__main__":
    main()
