import os
import re
import pandas as pd
import util


################ LOADING DATA ################

pmid34404849_cytotox_raw = pd.read_excel(
  os.path.join(util.cache_root, "etc", "41598_2021_96033_MOESM2_ESM.xlsx"),
  skiprows=3,
)
print(pmid34404849_cytotox_raw.columns.to_list())

invitrodb_cytotox_raw = pd.read_csv(
  os.path.join(util.invitrodb_root, "mc5-6_winning_model_fits-flags_invitrodbv4_3_AUG2024.csv"),
  low_memory=True,
)
invitrodb_cytotox_raw_annot = pd.read_excel(
  os.path.join(util.invitrodb_root, "assay_annotations_invitrodb_v4_3_AUG2024.xlsx"),
)

print(invitrodb_cytotox_raw.columns.tolist())
print(invitrodb_cytotox_raw_annot.columns.tolist())

################ PRIMARY SEARCHING OF DATA ################

search_cols = [
  "assay_name",
  "assay_desc",
  "assay_component_name",
  "assay_component_desc",
  "assay_component_endpoint_name",
  "assay_component_endpoint_desc",
  "biological_process_target",
  "assay_title",
  "assay_objectives",
  "biological_responses",
]
search_pattern = re.compile(
  # r"beat.?period|quiescen|cardio|cardiomyocyte|contractility|beating",
  # r"TAMU",
  r"(?i)(?=.*cardi)(?=.*(?:cytotox|viabil))",
  re.IGNORECASE,
)

for search_col in search_cols:
  filtered = invitrodb_cytotox_raw_annot[invitrodb_cytotox_raw_annot[search_col].astype("str").str.contains(
    search_pattern,
    na=False,
  )]

  print("=" * 50)
  print(f"{search_col}: {len(filtered)} matching rows")

  if len(filtered) <= 0:
    continue

  print(filtered[[
    "aeid",
    "assay_component_name",
    "assay_component_endpoint_name",
  ]].drop_duplicates().to_string(index=False))

################ SECONDARY SEARCHING OF DATA ################

# target_aeids = [2731, 2760, 2767, 3086]
# target_assays = assays[assays["aeid"].isin(target_aeids)].copy()

# print(target_assays[
#   [
#     "aeid",
#     "assay_component_name",
#     "assay_component_endpoint_desc",
#     "assay_component_target_desc",
#     "parameter_readout_type",
#     "normalized_data_type",
#     "signal_direction",
#     "assay_function_type",
#   ]
# ].drop_duplicates().to_string(index=False))

################ TERTIARY SEARCHING OF DATA ################

# target_aeids = [2731, 2760, 2767, 3086]

# filtered_bioactivity = bioactivity[
#   bioactivity["aeid"].isin(target_aeids)
# ].copy()

# print(f"N: {len(filtered_bioactivity)}")
# print(f"N unique sid: {filtered_bioactivity['spid'].nunique()}")

# print("N unique sid per aeid:")
# print(
#   filtered_bioactivity.groupby("aeid")
#   .agg(
#     observations=("spid", "count"),
#     unique_samples=("spid", "nunique"),
#   )
# )

# print(filtered_bioactivity.groupby("aeid")["hitcall"]
#   .agg(["count", "mean", "min", "max"]))

# print(filtered_bioactivity[
#   [
#     "aeid",
#     "spid",
#     "ac50",
#     "bmd",
#     "acc",
#     "hitcall",
#     "fitc",
#   ]
# ].head(20).to_string(index=False))
