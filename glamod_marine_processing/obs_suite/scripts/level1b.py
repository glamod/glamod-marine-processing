"""
Created on Mon Jun 17 14:24:10 2019

Script to generate the C3S CDM Marine level1b data:

    - read linkage and duplicate identification output (previously pre-processed)
    - merge with CDM tables on record_id
    - re-assign dates
    - save tables to ascii

Uses modules cdm and pandas_operations to read CDM tables and handle corrections

The processing unit is the source-deck monthly set of CDM observation tables (header + observations-...).

Outputs data to /<data_path>/<release>/<dataset>/level1b/<sid-dck>/table[i]-fileID.psv
Outputs quicklook info to:  /<data_path>/<release>/<dataset>/level1b/quicklooks/<sid-dck>/fileID.json
where fileID is yyyy-mm-release_tag-update_tag

If any data in dataset yyyy-mm is identified to be in a different yyyy-mm (mainly after datetime corrections):
Outputs data to /<data_path>/<release>/<dataset>/level1b/<sid-dck>/table[i]-fileLeakID.psv
where fileLeakID is yyyy-mm(real)-release_tag-update_tag-yyyy-mm(dataset)

Before processing starts:
    - checks the existence of all io subdirectories in level1a|b -> exits if fails
    - checks the existence of the dataset table to be converted (header only) -> exits if fails
    - removes all level1b products on input file resulting from previous runs

Inargs:
-------
data_path: marine data path in file system
release: release tag
update: update tag
dataset: dataset tag
config_path: configuration file path
sid_dck: source-deck data partition (optional, from config_file otherwise)
year: data file year (yyyy) (optional, from config_file otherwise)
month: data file month (mm) (optional, from config_file otherwise)


configfile includes:
--------------------
- NOC_corrections version
- CDM tables elements with subdirectory prefix where corrections are in release/NOC_corrections/version
- subdirectory prefix with history event to append to history field

.....

@author: iregon
"""

from __future__ import annotations

import datetime
import logging
import os
import sys
from importlib import reload

import numpy as np
import pandas as pd
from _utilities import (
    FFS,
    date_handler,
    delimiter,
    paths_exist,
    read_cdm_tables,
    save_quicklook,
    script_setup,
    write_cdm_tables,
)
from marine_qc import duplicate_check, flag_duplicates, get_duplicates

reload(logging)  # This is to override potential previous config of logging


def drop_qualities(df, drop_dict):
    """Drop rows with bad quality flags."""
    for column, values in drop_dict.items():
        if not isinstance(values, list):
            values = [values]
        df = df[~df[column].isin(values)]

    return df


def rename_keys(data, rename):
    """Rename keys recursively in a python dictionary."""
    if isinstance(data, dict):
        return {
            rename.get(key, key): rename_keys(value, rename)
            for key, value in data.items()
        }

    elif isinstance(data, list):
        return [rename_keys(item, rename) for item in data]

    if data in rename.keys():
        return rename[data]
    return data


def delete_no_obs():
    """Delete header information without any observations."""
    report_ids = pd.Series()
    for table in obs_tables:
        table_db = read_cdm_tables(params, table)
        if not table_db.empty:
            table_db.data = table_db[table]
            report_ids = pd.concat(
                [report_ids, table_db["report_id"]], ignore_index=True
            )
    report_ids = report_ids.drop_duplicates().reset_index(drop=True)
    table_header = read_cdm_tables(params, "header")
    table_header.data = table_header[table_header.index.isin(report_ids)]
    write_cdm_tables(params, table_header, tables="header")


def track_duplicate_status(table_header):
    """Track duplicate status."""
    ql_dict["duplicates"] = {}
    contains_info = table_header["duplicate_status"].astype(str) != dupNotEval
    logging.info("Logging duplicate status info")
    if len(np.where(contains_info)[0]) > 0:
        counts = table_header["duplicate_status"].value_counts()
        for k in counts.index:
            ql_dict["duplicates"][k] = int(
                counts.loc[k]
            )  # otherwise prints null to json!!!
    else:
        ql_dict["duplicates"][dupNotEval] = ql_dict["header"]["read"]


def adjust_noc_corrections(table_db, table, ql_dict_table, L1b_main_corrections):
    """Adjust NOC corrections."""
    ql_dict_table["read"] = len(table_db)

    if table_db.empty:
        return table_db

    table_db.data = table_db[table]
    table_db.set_index("report_id", inplace=True, drop=False)

    if "observations" in table and "observations" in params.corrections.keys():
        table_corrections = params.corrections.get("observations")
    else:
        table_corrections = params.corrections.get("header")

    if len(table_corrections) == 0:
        logging.warning("No corrections defined for this table")
        return table_db

    ql_dict_table["corrections"] = {}

    for column, elements in table_corrections.items():
        directories = elements.get("dir")
        position = elements.get("pos")
        changed = elements.get("changed")

        ql_dict_table["corrections"][column] = {"applied": 1, "number": 0}
        logging.info(f"Applying corrections for element {column}")
        columns = ["report_id", column]
        usecols = [0, position]
        if isinstance(changed, int):
            columns.append("changed")
            usecols.append(changed)

        if isinstance(directories, str):
            directories = [directories]

        correction_df = pd.DataFrame()
        for directory in directories:
            cor_path = os.path.join(
                L1b_main_corrections, directory, params.fileID_date + cor_ext
            )
            if not os.path.isfile(cor_path):
                logging.warning(f"Correction file {cor_path} not found")
                continue

            cor_df = pd.read_csv(
                cor_path,
                delimiter=delimiter,
                dtype="object",
                header=None,
                usecols=usecols,
                names=columns,
                quotechar=None,
                quoting=3,
            )
            correction_df = pd.concat([correction_df, cor_df], ignore_index=True)

        if correction_df.empty:
            logging.warning(f"No {column} corrections found.")
            continue

        if changed is None:
            correction_df["changed"] = isChange

        correction_df.set_index("report_id", inplace=True, drop=False)
        correction_df = correction_df[correction_df.index.isin(table_db.index)]
        correction_df = correction_df.drop_duplicates()
        correction_df = correction_df[correction_df["changed"] == isChange]
        change_indexes = correction_df.index

        if correction_df.empty:
            logging.warning(f"No {column} corrections found.")
            continue

        correction_df = correction_df.replace("{}", None)
        ql_dict_table["corrections"][column]["applied"] = 0
        table_db[column].loc[change_indexes] = correction_df[column]

        number = len(correction_df)
        ql_dict_table["corrections"][column]["number"] = number
        logging.info(f"No. of corrections applied {number}")
        # THIS IS A DIRTY THING TO DO, BUT WILL LEAVE IT AS IT IS FOR THIS RUN:
        # we only keep a lineage of the changes applied to the header
        # (some of these are shared with obs tables like position and datetime, although the name for the cdm element might not be the same....)
        hist_add = params.histories.get(column)
        if table == "header" and hist_add:
            table_db["history"].loc[change_indexes] = (
                table_db["history"].loc[change_indexes]
                + f"; {history_tstmp}. {hist_add}"
            )

    return table_db


def extract_leaks_of_data(table_db, table, ql_dict_table):
    """Extract leaks of data."""
    datetime_col = "report_timestamp" if table == "header" else "date_time"
    table_db.data["monthly_period"] = pd.to_datetime(
        table_db[datetime_col], errors="coerce", utc=True
    ).dt.to_period("M")
    monthly_periods = list(table_db["monthly_period"].dropna().unique())
    source_mon_period = pd.Period(
        year=int(params.year), month=int(params.month), freq="M"
    )

    # This is to account for files with no datetime and no datetime correction: we have to assume it pertains to
    # the date in the file
    if len(monthly_periods) == 0:
        monthly_periods.append(source_mon_period)
    table_db["monthly_period"].fillna(source_mon_period, inplace=True)
    table_db.set_index("monthly_period", inplace=True, drop=True)
    len_db = len(table_db)

    if source_mon_period in monthly_periods:
        logging.info(
            "Writing {} data to {} table file".format(
                source_mon_period.strftime("%Y-%m"), table
            )
        )
        write_cdm_tables(params, table_db.loc[[source_mon_period]], tables=table)

        table_db.drop(source_mon_period, inplace=True)
        len_db_i = len_db
        len_db = len(table_db)
        ql_dict_table["total"] = len_db_i - len_db
    else:
        ql_dict_table["total"] = 0
        logging.warning(
            "No original period ({}) data found in table {} after datetime reordering".format(
                source_mon_period.strftime("%Y-%m"), table
            )
        )

    datetime_leaks = [m for m in monthly_periods if m != source_mon_period]
    if len(datetime_leaks) > 0:
        logging.info("Datetime leaks found:")
        for leak in datetime_leaks:
            logging.info(
                "Writing {} data to {} table file".format(leak.strftime("%Y-%m"), table)
            )
            L1b_idl = FFS.join(
                [
                    table,
                    leak.strftime("%Y-%m"),
                    params.release_id,
                    source_mon_period.strftime("%Y-%m"),
                ]
            )
            filename = os.path.join(params.level_path, L1b_idl + ".psv")
            write_cdm_tables(
                params, table_db.loc[[leak]], tables=table, outname=filename
            )
            table_db.drop(leak, inplace=True)
            len_db_i = len_db
            len_db = len(table_db)
            ql_dict_table["date leak out"][leak.strftime("%Y-%m")] = len_db_i - len_db
        ql_dict_table["date leak out"]["total"] = sum(
            [v for k, v in ql_dict_table["date leak out"].items()]
        )
    else:
        ql_dict_table["date leak out"]["total"] = 0


# MAIN ------------------------------------------------------------------------
# Process input and set up some things ----------------------------------------
logging.basicConfig(
    format="%(levelname)s\t[%(asctime)s](%(filename)s)\t%(message)s",
    level=logging.INFO,
    datefmt="%Y%m%d %H:%M:%S",
    filename=None,
)

process_options = [
    "correction_version",
    "corrections",
    "histories",
    "duplicates",
    "additional",
    "drop_qualities",
    "delete_no_obs",
]
params = script_setup(process_options, sys.argv)
cor_ext = ".txt.gz"

ql_dict = {table: {} for table in params.cdm_tables}

# Do the data processing ------------------------------------------------------
isChange = "1"
dupNotEval = "4"
renames_for_dupdetection = {
    "primary_station_id": "station_id",
    "longitude": "lon",
    "latitude": "lat",
    "report_timestamp": "date",
    "station_speed": "vsi",
    "station_course": "dsi",
}

params.duplicates = rename_keys(params.duplicates, renames_for_dupdetection)
try:
    history_tstmp = datetime.datetime.now(datetime.UTC).strftime("%Y-%m-%d %H:%M:%S")
except AttributeError:  # for python < 3.11
    history_tstmp = datetime.datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S")

tables = params.cdm_tables
obs_tables = [table for table in tables if table != "header"]

# 1. Delete header information without any information if necessary....
if params.delete_no_obs is True:
    logging.info("Delete header information without any observations.")
    delete_no_obs()

# 2. Adjust NOC corrections if necessary; extract leaks of data to a different monthly table...
if params.corrections is not None:
    logging.info("Adjust NOC corrections.")
    L1b_main_corrections = os.path.join(
        params.data_path, "datasets", "NOC_corrections", params.correction_version
    )
    logging.info(f"Setting corrections path to {L1b_main_corrections}")
    paths_exist(L1b_main_corrections)
    for table in tables:
        logging.info(params.prev_level_path)
        logging.info(params.prev_fileID)
        logging.info(table)
        table_db = read_cdm_tables(params, table)
        table_db = adjust_noc_corrections(
            table_db, table, ql_dict[table], L1b_main_corrections
        )

        if table_db.empty:
            logging.warning(f"Empty or non-existing table {table}")

        if table == "header":
            track_duplicate_status(table_db)

        extract_leaks_of_data(table_db, table, ql_dict[table])
        del table_db


# 3. Do duplicate check...
elif params.correction_version == "null":
    logging.info("Do duplicate check...")
    table_header = read_cdm_tables(params, "header")
    table_header.data = table_header["header"]
    if params.drop_qualities:
        table_header.data = drop_qualities(table_header, params.drop_qualities)

    data = table_header.data.copy()
    data = data.rename(columns=renames_for_dupdetection)

    kwargs_duplicate = params.duplicates.copy()

    for table in obs_tables:
        table_db = read_cdm_tables(params, table)
        if params.additional:
            if table in params.additional:
                for column, offset in params.additional[table].items():
                    new_column = f"{table}_{column}"
                    data[new_column] = table_db[(table, column)]
                    if "offsets" in kwargs_duplicate:
                        kwargs_duplicate["offsets"][new_column] = offset
                    else:
                        kwargs_duplicate["offsets"] = {new_column: offset}

        write_cdm_tables(params, table_db, tables=table)
        del table_db

    detected = duplicate_check(data=data, **kwargs_duplicate)
    dups = get_duplicates(detected=detected)
    flags = flag_duplicates(detected=detected)
    table_header["duplicate_status"] = flags
    table_header["duplicates"] = dups

    track_duplicate_status(table_header)

    write_cdm_tables(params, table_header, tables="header")

# 4. Track duplicate status...

logging.info("Saving json quicklook")
save_quicklook(params, ql_dict, date_handler)
