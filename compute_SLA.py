#!/usr/bin/env python

import sys
import time as time_module
from pathlib import Path
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import xarray as xr
import xesmf as xe

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

import dask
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
profiles = ["surf", "therm", "mid", "bot"]

power_inputs = ["0.1TW", "0.2TW", "0.3TW"]
power_var_suff = ["0p1TW", "0p2TW", "0p3TW"]
power_strings = ["0.1 TW", "0.2 TW", "0.3 TW"]

p10_power_inputs = ["0.019TW", "0.036TW"]
p10_power_var_suff = ["0p019TW", "0p036TW"]
p10_power_strings = ["0.019 TW", "0.036 TW"]

time_chunk = 25
level_variables = ["temp", "salt", "volcello"]

variant_list = ["steric"]

start = 1
end = 200

num_ens_mem_total = 6
omit_mem1 = True
num_members_to_save = num_ens_mem_total - (1 if omit_mem1 else 0)

SLA_DIR = Path("/work/Kiera.Lowman/SLA_output/")


# ---------------------------------------------------------------------
# Member-aware GMSLR/SLA calculation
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


def calculate_GMSLR_member(
    diff_types,
    start_year,
    end_year,
    ens_idx,
    variant_list=("steric",),
    profiles=("surf", "therm", "mid", "bot"),
    power_var_suff=("0p1TW", "0p2TW", "0p3TW"),
    z_vals_ds=None,
    abs_ref_name=None,
    compute_ctrl_diag=True,
    verbose=True,
):
    """
    Member-aware version of calculate_GMSLR().

    Reads:
        {dataset_name}_mem_list[ens_idx]

    Writes:
        {SLA_name}_mem_list[ens_idx]

    For example:
        doub_ctrl_1_200_mem_list[0]
    becomes:
        doub_ctrl_1_200_SLA_mem_list[0]
    """

    if isinstance(diff_types, str):
        diff_types = [diff_types]

    diff_set = set(diff_types)

    n_yrs = end_year - start_year + 1
    new_chunk = max(1, int(n_yrs / 5))

    if abs_ref_name is None:
        abs_ref_name = f"const_ctrl_{start_year}_{end_year}"

    def resolve_names(diff_type, prof, ds_root):
        if diff_type == "const-1860ctrl":
            ref_ds_name = f"const_ctrl_{start_year}_{end_year}"
            exp_ds_name = f"const_{prof}_{ds_root}"
            sla_name = f"const_{prof}_{ds_root}_SLA"

        elif diff_type == "doub-2xctrl":
            ref_ds_name = f"doub_ctrl_{start_year}_{end_year}"
            exp_ds_name = f"doub_{prof}_{ds_root}"
            sla_name = f"doub_{prof}_{ds_root}_2xctrl_SLA"

        elif diff_type == "doub-1860ctrl":
            ref_ds_name = f"const_ctrl_{start_year}_{end_year}"
            exp_ds_name = f"doub_{prof}_{ds_root}"
            sla_name = f"doub_{prof}_{ds_root}_const_ctrl_SLA"

        elif diff_type == "doub-1860exp":
            ref_ds_name = f"const_{prof}_{ds_root}"
            exp_ds_name = f"doub_{prof}_{ds_root}"
            sla_name = f"doub_{prof}_{ds_root}_1860_SLA"

        elif diff_type == "quad-4xctrl":
            ref_ds_name = f"quad_ctrl_{start_year}_{end_year}"
            exp_ds_name = f"quad_{prof}_{ds_root}"
            sla_name = f"quad_{prof}_{ds_root}_4xctrl_SLA"

        elif diff_type == "quad-1860ctrl":
            ref_ds_name = f"const_ctrl_{start_year}_{end_year}"
            exp_ds_name = f"quad_{prof}_{ds_root}"
            sla_name = f"quad_{prof}_{ds_root}_const_ctrl_SLA"

        elif diff_type == "quad-1860exp":
            ref_ds_name = f"const_{prof}_{ds_root}"
            exp_ds_name = f"quad_{prof}_{ds_root}"
            sla_name = f"quad_{prof}_{ds_root}_1860_SLA"

        else:
            raise ValueError(f"Unknown diff_type: {diff_type}")

        return ref_ds_name, exp_ds_name, sla_name

    all_needed_names = generate_all_needed_names(
        diff_types,
        start_year,
        end_year,
        list(profiles),
        list(power_var_suff),
    )

    all_needed_names = sorted(set(all_needed_names) | {abs_ref_name})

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

    abs_ref_ds = prepped[abs_ref_name]
    abs_ref_state = momlevel.reference.setup_reference_state(abs_ref_ds)

    for diff_type in diff_types:
        if verbose:
            print(f"Starting {diff_type}, ens_idx={ens_idx}", flush=True)

        for power in power_var_suff:
            ds_root = f"{power}_{start_year}_{end_year}"

            for prof in profiles:
                ref_ds_name, exp_ds_name, sla_name = resolve_names(
                    diff_type,
                    prof,
                    ds_root,
                )

                sla_list_name = f"{sla_name}_mem_list"

                if sla_list_name not in myVars:
                    myVars[sla_list_name] = [None] * num_members_to_save

                ref_ds = prepped[ref_ds_name]
                exp_ds = prepped[exp_ds_name]

                if verbose:
                    print(
                        f"[{diff_type}] member={ens_idx} prof={prof} "
                        f"EXP={exp_ds_name} REF={ref_ds_name} ABS={abs_ref_name}",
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
                        print(
                            f"  Done {sla_list_name}[{ens_idx}] {variant}",
                            flush=True,
                        )

                myVars[sla_list_name][ens_idx] = out_ds

    if compute_ctrl_diag and (
        {"doub-1860exp", "doub-1860ctrl", "doub-2xctrl"} & diff_set
    ):
        diag_name = f"doub_ctrl_{start_year}_{end_year}_SLA"
        diag_list_name = f"{diag_name}_mem_list"

        if diag_list_name not in myVars:
            myVars[diag_list_name] = [None] * num_members_to_save

        ref_ds_name = f"const_ctrl_{start_year}_{end_year}"
        exp_ds_name = f"doub_ctrl_{start_year}_{end_year}"

        ref_ds = prepped[ref_ds_name]
        exp_ds = prepped[exp_ds_name]

        if verbose:
            print(
                f"[ctrl-diagnostic] member={ens_idx} "
                f"EXP={exp_ds_name} REF={ref_ds_name} ABS={abs_ref_name}",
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
                print(
                    f"  Done {diag_list_name}[{ens_idx}] {variant}",
                    flush=True,
                )

        myVars[diag_list_name][ens_idx] = out_ds


# ---------------------------------------------------------------------
# Output helpers
# ---------------------------------------------------------------------
def get_sla_dataset_name(diff_type, prof, power, start, end):
    if diff_type == "const-1860ctrl":
        return f"const_{prof}_{power}_{start}_{end}_SLA"
    elif diff_type == "doub-2xctrl":
        return f"doub_{prof}_{power}_{start}_{end}_2xctrl_SLA"
    elif diff_type == "doub-1860ctrl":
        return f"doub_{prof}_{power}_{start}_{end}_const_ctrl_SLA"
    elif diff_type == "doub-1860exp":
        return f"doub_{prof}_{power}_{start}_{end}_1860_SLA"
    else:
        raise ValueError(f"Unknown diff_type: {diff_type}")


def get_member_sla_filename(diff_type, power, start, end, ens_idx):
    original_mem_num = ens_idx + 2 if omit_mem1 else ens_idx + 1

    if diff_type == "const-1860ctrl":
        return f"const_45deg_70yr_{power}_SLA_{start}_{end}_mem{original_mem_num}.nc"
    else:
        return f"{diff_type}_45deg_70yr_{power}_SLA_{start}_{end}_mem{original_mem_num}.nc"


def write_member_experiment_sla_groups(
    start,
    end,
    ens_idx,
    power_var_suff,
    sla_dir,
):
    sla_dir = Path(sla_dir)
    sla_dir.mkdir(parents=True, exist_ok=True)

    original_mem_num = ens_idx + 2 if omit_mem1 else ens_idx + 1

    diff_types = [
        "doub-2xctrl",
        "doub-1860exp",
        "doub-1860ctrl",
        "const-1860ctrl",
    ]

    for diff_type in diff_types:
        for power in power_var_suff:
            full_path = sla_dir / get_member_sla_filename(
                diff_type, power, start, end, ens_idx
            )

            for i, prof in enumerate(profiles):
                base_name = get_sla_dataset_name(diff_type, prof, power, start, end)
                list_name = f"{base_name}_mem_list"

                print(
                    f"Writing {list_name}[{ens_idx}] "
                    f"(original member {original_mem_num}) "
                    f"to {full_path}, group={prof}",
                    flush=True,
                )

                ds = myVars[list_name][ens_idx]
                mode = "w" if i == 0 else "a"

                if ds is None:
                    raise ValueError(f"{list_name}[{ens_idx}] is None")
                ds_mem = ds.load()

                encoding = {
                    v: {"zlib": False, "chunksizes": None}
                    for v in ds_mem.data_vars
                }

                ds_mem.to_netcdf(
                    full_path,
                    mode=mode,
                    format="NETCDF4",
                    engine="netcdf4",
                    group=prof,
                    encoding=encoding,
                )


def write_doub_ctrl_sla_member(start, end, ens_idx, sla_dir):
    sla_dir = Path(sla_dir)
    sla_dir.mkdir(parents=True, exist_ok=True)

    list_name = f"doub_ctrl_{start}_{end}_SLA_mem_list"
    original_mem_num = ens_idx + 2 if omit_mem1 else ens_idx + 1

    out_file = sla_dir / f"doub_ctrl_{start}_{end}_SLA_mem{original_mem_num}.nc"

    print(f"Saving {list_name}[{ens_idx}] to {out_file}", flush=True)

    ds = myVars[list_name][ens_idx]
    if ds is None:
        raise ValueError(f"{list_name}[{ens_idx}] is None")
    ds_mem = ds.load()

    encoding = {
        v: {"zlib": False, "chunksizes": None}
        for v in ds_mem.data_vars
    }

    ds_mem.to_netcdf(
        out_file,
        mode="w",
        format="NETCDF4",
        engine="netcdf4",
        encoding=encoding,
    )

# ---------------------------------------------------------------------
# Main workflow
# ---------------------------------------------------------------------
def main():
    SLA_DIR.mkdir(parents=True, exist_ok=True)

    client = Client()
    print(client, flush=True)

    print("Reading ensemble-member data with get_ens_means()", flush=True)

    get_ens_means(
        "const+doub",
        time_chunk,
        start,
        end,
        level_variables,
        pp_type="ts-annual",
        lat_bound=45,
        ramp_exp=True,
        num_ens_mem=num_ens_mem_total,
        omit_mem1=omit_mem1,
        verbose=True,
    )

    diff_types = [
        "const-1860ctrl",
        "doub-2xctrl",
        "doub-1860exp",
        "doub-1860ctrl",
    ]

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--ens-idx",
        type=int,
        required=True,
        help="mem_list index to process: 0, 1, 2, 3, or 4",
    )
    args = parser.parse_args()

    ens_idx = args.ens_idx

    if ens_idx < 0 or ens_idx >= num_members_to_save:
        raise ValueError(f"ens_idx must be between 0 and {num_members_to_save - 1}")

    original_mem_num = ens_idx + 2 if omit_mem1 else ens_idx + 1

    print("\n" + "=" * 80, flush=True)
    print(
        f"Calculating SLA for original ensemble member {original_mem_num} "
        f"(mem_list index {ens_idx})",
        flush=True,
    )
    print("=" * 80, flush=True)

    calculate_GMSLR_member(
        diff_types,
        start,
        end,
        ens_idx=ens_idx,
        variant_list=variant_list,
        profiles=profiles,
        power_var_suff=power_var_suff,
        compute_ctrl_diag=True,
        verbose=True,
    )

    print("\nWriting experiment SLA files...", flush=True)

    write_member_experiment_sla_groups(
        start=start,
        end=end,
        ens_idx=ens_idx,
        power_var_suff=power_var_suff,
        sla_dir=SLA_DIR,
    )

    write_doub_ctrl_sla_member(
        start=start,
        end=end,
        ens_idx=ens_idx,
        sla_dir=SLA_DIR,
    )

    print("Done.", flush=True)


if __name__ == "__main__":
    main()