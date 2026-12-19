import json
import math
import os
import re
import time
import urllib.parse
from dataclasses import dataclass, field
from enum import Enum

import numpy as np
import pandas as pd
import requests
from rdkit import Chem, RDLogger

import util


################ PATHS ################

# Heliste et al., Sci Rep 11:16661 (2021), PMID 34404849, Supplementary Table S1.
# HL-1 mouse cardiomyocytes, 689 FDA-approved drugs, raw relative viability.
_PMID34404849_FILE = os.path.join(
  util.cache_root,
  "etc", "41598_2021_96033_MOESM2_ESM.xlsx",
)

_INVITRODB_ANNOT_FILE = os.path.join(
  util.invitrodb_root,
  "assay_annotations_invitrodb_v4_3_AUG2024.xlsx",
)
_INVITRODB_MC5_FILE = os.path.join(
  util.invitrodb_root,
  "mc5-6_winning_model_fits-flags_invitrodbv4_3_AUG2024.csv",
)

# Pulling the cardiac endpoints out of mc5 means a full pass over a 2.6 GB csv
# for ~400 rows, so the extract is kept on disk. Delete it to force a rescan.
_MC5_SLICE_CACHE = os.path.join(
  util.cache_root,
  "etc", "invitrodb_cardiomyocyte_mc5_slice.csv",
)

# Resolved SMILES, so repeat runs make no network calls. Set to None to keep
# the cache in memory only.
_SMILES_DISK_CACHE = os.path.join(
  util.cache_root,
  "etc", "smiles_cache.json",
)


################ CHEMICAL IDENTIFIERS ################

class ChemicalIdType(Enum):
  # How to look a chemical up to get its structure. Each value is the PubChem
  # PUG-REST input domain that resolves that kind of identifier.
  NAME = "name"
  CASRN = "casrn"
  DSSTOX = "dsstox_substance_id"
  PUBCHEM_CID = "pubchem_cid"


################ THE RECORD TYPE ################

@dataclass
class Entry:
  name: str | None

  # Every identifier known for this chemical, best lookup handle first. The
  # chemical has exactly one structure; the list is only a set of routes to it,
  # tried in order until one resolves.
  ids: list[tuple[ChemicalIdType, str]]

  log_dose_M: float  # log10(mol/L); -6.0 is 1 uM
  exposure_hr: float  # hours of drug exposure

  # Cell viability as a percent of DMSO vehicle control. 100 = untreated,
  # 0 = no viable cells. Can exceed 100, and can go negative where a fitted
  # curve overshoots.
  viability_pct: float | None = None

  _smiles: str | None = field(default=None, init=False, repr=False)
  _smiles_resolved: bool = field(default=False, init=False, repr=False)

  @property
  def dose_M(self) -> float:  # M, mol/L
    return 10.0 ** self.log_dose_M

  @property
  def dose_uM(self) -> float:  # uM, micromolar: invitroDB's native unit
    return self.dose_M * 1e6

  def smiles(self, refresh: bool = False) -> str | None:
    if self._smiles_resolved and not refresh:
      return self._smiles
    self._smiles = resolve_smiles(self.ids, refresh=refresh)
    self._smiles_resolved = True
    return self._smiles


################ SMILES RESOLUTION (PubChem PUG-REST) ################

_PUBCHEM = "https://pubchem.ncbi.nlm.nih.gov/rest/pug"
_PUBCHEM_PROPS = "SMILES,ConnectivitySMILES,MolecularFormula,MolecularWeight,Title"
_REQUEST_INTERVAL_S = 0.22  # PubChem asks for <= 5 requests/second

# Silence RDKit's stderr parse warnings. Called through getattr because
# DisableLog is absent from RDKit's type stubs.
getattr(RDLogger, "DisableLog")("rdApp.*")

_SMILES_CACHE: dict[str, str | None] | None = None


def _load_smiles_cache() -> dict[str, str | None]:
  global _SMILES_CACHE
  if _SMILES_CACHE is not None:
    return _SMILES_CACHE
  cache: dict[str, str | None] = {}
  if _SMILES_DISK_CACHE and os.path.exists(_SMILES_DISK_CACHE):
    try:
      with open(_SMILES_DISK_CACHE) as f:
        cache = json.load(f)
    except (OSError, ValueError):
      cache = {}
  _SMILES_CACHE = cache
  return cache


def _save_smiles_cache() -> None:
  if not _SMILES_DISK_CACHE or _SMILES_CACHE is None:
    return
  os.makedirs(os.path.dirname(_SMILES_DISK_CACHE), exist_ok=True)
  with open(_SMILES_DISK_CACHE, "w") as f:
    json.dump(_SMILES_CACHE, f, indent=1, sort_keys=True)


_SALT_TOKENS = [
  "hydrochloride", "dihydrochloride", "hydrobromide", "hydroiodide", "hcl",
  "hbr", "mesylate", "besylate", "tosylate", "maleate", "fumarate", "tartrate",
  "bitartrate", "citrate", "succinate", "acetate", "oxalate", "lactate",
  "nitrate", "sulfate", "sulphate", "bisulfate", "phosphate", "diphosphate",
  "sodium", "disodium", "potassium", "calcium", "magnesium", "chloride",
  "bromide", "iodide", "monohydrate", "dihydrate", "trihydrate", "hydrate",
  "anhydrous", "free base", "salt",
]


def _name_lookup_variants(name: str) -> list[str]:
  # Source names look like "Sulindac (Clinoril)", "Esmolol HCl" or
  # "Irinotecan HCl Trihydrate (Campto)": a generic name, sometimes a brand
  # name in parentheses, sometimes a salt or hydrate suffix. PubChem resolves
  # the bare generic name far more reliably than the decorated string, so this
  # returns progressively stripped-down spellings, most faithful first.
  name = str(name).strip()
  variants: list[str] = []
  seen: set[str] = set()

  def add(variant: str) -> None:
    variant = re.sub(r"\s+", " ", variant).strip(" ,;-")
    if variant and variant.lower() not in seen:
      seen.add(variant.lower())
      variants.append(variant)

  add(name)
  without_parens = re.sub(r"\([^)]*\)", " ", name)
  add(without_parens)  # "Sulindac (Clinoril)" -> "Sulindac"
  for parenthetical in re.findall(r"\(([^)]*)\)", name):
    add(parenthetical)  # ... then the brand name on its own
  desalted = without_parens
  for token in _SALT_TOKENS:
    desalted = re.sub(rf"(?i)\b{re.escape(token)}\b", " ", desalted)
  add(desalted)  # "Esmolol HCl" -> "Esmolol"
  first_word = desalted.strip().split(" ")[0] if desalted.strip() else ""
  if len(first_word) > 3:
    add(first_word)
  return variants


def _pubchem_urls(id_type: ChemicalIdType, id_value: str) -> list[str]:
  # PUG-REST URLs that could resolve one chemical identifier.
  id_value = str(id_value).strip()
  if not id_value:
    return []
  quoted = urllib.parse.quote(id_value, safe="")
  if id_type is ChemicalIdType.PUBCHEM_CID:
    return [f"{_PUBCHEM}/compound/cid/{quoted}/property/{_PUBCHEM_PROPS}/JSON"]
  # CASRNs and DSSTox ids are both indexed as PubChem synonyms, so the /name/
  # domain resolves them; plain names go through the same endpoint.
  return [f"{_PUBCHEM}/compound/name/{quoted}/property/{_PUBCHEM_PROPS}/JSON"]


def _fetch_smiles(url: str) -> str | None:
  # One PubChem request, retried on throttling and transient failure.
  for attempt in range(3):
    try:
      response = requests.get(url, timeout=30, headers={"Accept": "application/json"},)
      if response.status_code == 404:  # PubChem does not know this identifier
        return None
      if response.status_code in (429, 503):
        time.sleep(1.5 * (attempt + 1))
        continue
      response.raise_for_status()
      props = response.json()["PropertyTable"]["Properties"][0]
      return props.get("SMILES") or props.get("ConnectivitySMILES")
    except (requests.RequestException, KeyError, IndexError, ValueError):
      time.sleep(1.0 * (attempt + 1))
    finally:
      time.sleep(_REQUEST_INTERVAL_S)
  return None


def _cache_key(id_type: ChemicalIdType, id_value: str) -> str:
  return f"{id_type.value}:{str(id_value).strip()}"


def resolve_smiles(
  ids: list[tuple[ChemicalIdType, str]],
  refresh: bool = False,
) -> str | None:
  # Walk the chemical's identifiers in order and return the structure of the
  # first one PubChem recognizes. Misses are cached too, so a chemical PubChem
  # has no entry for (a polymer, a dye mixture) is not re-queried every run.
  cache = _load_smiles_cache()

  keys: list[str] = []
  for id_type, id_value in ids:
    if id_value is None or (isinstance(id_value, float) and math.isnan(id_value)):
      continue
    if id_type is ChemicalIdType.NAME:
      # One name expands to several spellings, which is where duplicate keys
      # come from: the same name listed twice, or two names that strip down to
      # the same variant.
      keys.extend(
        _cache_key(id_type, variant)
        for variant in _name_lookup_variants(id_value)
      )
    else:
      keys.append(_cache_key(id_type, id_value))

  for key in dict.fromkeys(keys):
    if key in cache and not refresh:
      if cache[key]:
        return cache[key]
      continue  # known miss, try the next identifier
    id_type_value, id_value = key.split(":", 1)
    smiles = None
    for url in _pubchem_urls(ChemicalIdType(id_type_value), id_value):
      smiles = _fetch_smiles(url)
      if smiles:
        break
    cache[key] = canonicalize_smiles(smiles) if smiles else None
    if cache[key]:
      return cache[key]
  return None


def canonicalize_smiles(smiles: str | None) -> str | None:
  # The same molecule has many valid SMILES spellings, so round-trip through
  # RDKit to get its one canonical form. Two chemicals then compare equal iff
  # their structures match. Unparseable input is handed back untouched.
  if not smiles:
    return None
  mol = Chem.MolFromSmiles(smiles)
  return Chem.MolToSmiles(mol) if mol is not None else smiles


def desalt_smiles(smiles: str | None) -> str | None:
  # A salt's SMILES holds several disconnected fragments ("CCN.Cl" is an
  # ethylamine cation and a chloride). Keep only the largest one, which is the
  # parent drug; the counter-ion is not what acts on the cell.
  if not smiles:
    return None
  mol = Chem.MolFromSmiles(smiles)
  if mol is None:
    return smiles
  frags = Chem.GetMolFrags(mol, asMols=True, sanitizeFrags=False)
  if not frags:
    return smiles
  return Chem.MolToSmiles(max(frags, key=lambda frag: frag.GetNumHeavyAtoms()))


def prefetch_smiles(entries: list[Entry]) -> int:
  # Resolve every distinct chemical in `entries` and persist the cache, sharing
  # one lookup across all doses of the same chemical. Returns how many of the
  # distinct chemicals resolved.
  by_chemical: dict[tuple, list[Entry]] = {}
  for entry in entries:
    by_chemical.setdefault(tuple(entry.ids), []).append(entry)
  n_resolved = 0
  for group in by_chemical.values():
    smiles = group[0].smiles()
    for entry in group:
      entry._smiles = smiles
      entry._smiles_resolved = True
    if smiles:
      n_resolved += 1
  _save_smiles_cache()
  return n_resolved


################ SOURCE 1: PMID 34404849 (HL-1 MOUSE CARDIOMYOCYTES) ################

# Methods, "Drug library screening": 1000 cells/well in 384-well plates, drugs
# added at plating at 40/200/1000/5000 nM in 0.01% DMSO, one day in normoxia,
# then 48 h hypoxia and 24 h reoxygenation, with normoxic controls held for the
# same total time. Viability by CellTiter-Glo, normalized to DMSO controls.
# Only the normoxic arm is loaded, so total drug exposure is 24 + 48 + 24 h.
_PMID34404849_EXPOSURE_HR = 24.0 + 48.0 + 24.0

# CTRL_* is the normoxic arm; the HYP_* columns are hypoxia-reoxygenation and
# are skipped, so viability reflects the drug alone and not ischemic stress.
_PMID34404849_NORMOXIA_COL = re.compile(r"CTRL_(\d+)nM")


def load_pmid34404849_entries() -> list[Entry]:
  # Supplementary Table S1 is wide: one row per drug, one column per
  # (condition, dose in nM). Row 0 is the table title, row 2 spans the two
  # condition blocks, row 3 is the real header.
  raw = pd.read_excel(_PMID34404849_FILE, skiprows=3)

  dose_cols: dict[str, float] = {}
  for col in raw.columns:
    match = _PMID34404849_NORMOXIA_COL.fullmatch(str(col))
    if match:
      dose_cols[str(col)] = float(match.group(1))  # nM

  entries: list[Entry] = []
  for _, row in raw.iterrows():
    name = row["Drug"]
    if pd.isna(name):
      continue
    name = str(name).strip()
    for col, dose_nM in dose_cols.items():
      viability = row[col]
      if pd.isna(viability):
        continue
      entries.append(Entry(
        name=name,
        ids=[(ChemicalIdType.NAME, name)],  # the table gives no CAS or DTXSID
        log_dose_M=math.log10(dose_nM * 1e-9),
        exposure_hr=_PMID34404849_EXPOSURE_HR,
        viability_pct=float(viability),
      ))
  return entries


################ SOURCE 2: invitroDB v4.3 (HUMAN iPSC-CARDIOMYOCYTES) ################

# aeid 2731, TAMU_HCS_1.5hr_SingleDonor1434_Cytotoxicity, is the only
# cardiomyocyte viability endpoint in invitroDB v4.3: human iPSC-derived
# cardiomyocytes (iCell, single donor 1434), 1.5 h exposure, 94 chemicals at 4
# concentrations from 0.1 to 100 uM. Derived by find_cardiomyocyte_assays();
# pinned so a load need not read the 1647-row annotation table. Public because
# it is passed to load_invitrodb_entries().
INVITRODB_VIABILITY_AEIDS = [2731]

# The same TAMU experiment on the same 94 chemicals, but cardiac *function*
# rather than viability (QT, chronotropy, cessation of beating). Not loaded by
# default, since viability_pct would not mean viability for them.
INVITRODB_FUNCTION_AEIDS = [2760, 2767, 3086]

# Columns read out of the mc5 csv: chemical identity, the winning model and its
# parameters, the tested concentration range, and the activity call.
_MC5_USECOLS = [
  "spid", "chid", "casn", "chnm", "dsstox_substance_id", "aeid", "aenm",
  "hitc", "hitcall", "fitc", "modl", "coff", "top", "rmse",
  "ac50", "acc", "bmd", "bmdl", "bmdu",
  "a", "b", "p", "q", "tp", "ga", "la",
  "conc_min", "conc_max", "nconc", "nrep", "conc_unit", "resp_unit", "bmad",
]

# Free-text annotation columns searched for a mention of cardiomyocytes.
_ANNOT_SEARCH_COLS = [
  "assay_name", "assay_component_name", "assay_component_endpoint_name",
  "assay_component_endpoint_desc", "assay_objectives",
]


def _find_cardiomyocyte_assays() -> pd.DataFrame:
  # Every cardiomyocyte assay endpoint in the invitroDB annotations. Leans on
  # the curated fields (tissue, cell line, intended target family, assay
  # function type), because free-text search alone pulls in every assay whose
  # blurb merely mentions cardiovascular disease. The returned
  # cell_viability_assay column then marks which are viability readouts.
  annot = pd.read_excel(_INVITRODB_ANNOT_FILE)

  def contains(column: str, pattern: str) -> pd.Series:
    return annot[column].astype("str").str.contains(pattern, case=False, na=False)

  is_cardiomyocyte = (
    contains("tissue", "heart|cardi|myocard")
    | contains("cell_short_name", "cardiomyocyt|H9c2|HL-1|iCell Cardio")
    | contains("intended_target_family", "cardio")
    | contains("assay_function_type", "cardiac")
    | annot[_ANNOT_SEARCH_COLS].astype("str").agg(" ".join, axis=1).str.contains(
      "cardiomyocyt|cardiac myocyte|myocardi",
      case=False, na=False,
    )
  )
  return annot[is_cardiomyocyte].copy()


def _load_mc5_slice(aeids: list[int]) -> pd.DataFrame:
  # Winning-model fits for `aeids`, chunk-scanned out of the 2.6 GB mc5 csv.
  if os.path.exists(_MC5_SLICE_CACHE):
    cached = pd.read_csv(_MC5_SLICE_CACHE, low_memory=False)
    if set(aeids) <= set(cached["aeid"].unique()):
      return cached[cached["aeid"].isin(aeids)].copy()

  # Scanning costs minutes, so grab every cardiac endpoint while in there.
  want = sorted(set(aeids) | set(INVITRODB_VIABILITY_AEIDS) | set(INVITRODB_FUNCTION_AEIDS))
  print(f"scanning {os.path.basename(_INVITRODB_MC5_FILE)} for aeids {want} ...")
  parts = []
  for chunk in pd.read_csv(
    _INVITRODB_MC5_FILE,
    usecols=_MC5_USECOLS,
    chunksize=1_000_000,
    low_memory=False,
  ):
    hit = chunk[chunk["aeid"].isin(want)]
    if len(hit):
      parts.append(hit)
  sliced = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=_MC5_USECOLS)
  os.makedirs(os.path.dirname(_MC5_SLICE_CACHE), exist_ok=True)
  sliced.to_csv(_MC5_SLICE_CACHE, index=False)
  print(f"cached {len(sliced)} rows -> {_MC5_SLICE_CACHE}")
  return sliced[sliced["aeid"].isin(aeids)].copy()


def _eval_tcplfit2(modl, conc_uM, a, b, p, q, tp, ga, la) -> float | None:
  # Response of a tcplfit2 winning model at `conc_uM` micromolar. invitroDB's
  # summary release stores the fitted curve, not per-well responses, so this is
  # the only route back to a dose -> response table. ga and la are
  # concentrations in uM. Verified against the stored ac50, which invitroDB
  # defines as the concentration where the curve reaches top/2.
  if modl is None or (isinstance(modl, float) and pd.isna(modl)):
    return None
  x = float(conc_uM)
  try:
    if modl == "cnst":
      return 0.0
    if modl == "poly1":
      return a * x
    if modl == "poly2":
      return a * (x / b + x * x / (b * b))
    if modl == "pow":
      return a * (x ** p)
    if modl == "exp2":
      return a * (np.exp(x / b) - 1.0)
    if modl == "exp3":
      return a * (np.exp((x / b) ** p) - 1.0)
    if modl == "exp4":
      return tp * (1.0 - 2.0 ** (-x / ga))
    if modl == "exp5":
      return tp * (1.0 - 2.0 ** (-((x / ga) ** p)))
    if modl == "hill":
      return tp / (1.0 + (ga / x) ** p)
    if modl == "gnls":
      return tp / ((1.0 + (ga / x) ** p) * (1.0 + (x / la) ** q))
  except (TypeError, ZeroDivisionError, OverflowError, ValueError):
    return None
  return None


def _tested_concs_uM(conc_min, conc_max, nconc) -> list[float]:
  # Reconstruct the dilution series; mc5 stores only its endpoints and n.
  if pd.isna(conc_min) or pd.isna(conc_max) or pd.isna(nconc) or nconc < 1:
    return []
  nconc = int(nconc)
  if nconc == 1 or conc_min == conc_max:
    return [float(conc_min)]
  if conc_min <= 0:
    return []
  return list(np.logspace(np.log10(conc_min), np.log10(conc_max), nconc))


def load_invitrodb_entries(aeids: list[int] | None = None) -> list[Entry]:
  # Human iPSC-cardiomyocyte viability. Defaults to aeid 2731, the only
  # cardiomyocyte viability endpoint. Viability is re-evaluated from each
  # sample's winning curve at every tested concentration.
  aeids = list(INVITRODB_VIABILITY_AEIDS if aeids is None else aeids)
  mc5 = _load_mc5_slice(aeids)
  mc5 = mc5[mc5["dsstox_substance_id"].notna()]  # drop control wells

  annot = _find_cardiomyocyte_assays().set_index("aeid")

  entries: list[Entry] = []
  for _, row in mc5.iterrows():
    aeid = int(row["aeid"])
    meta = annot.loc[aeid] if aeid in annot.index else None
    if isinstance(meta, pd.DataFrame):
      meta = meta.iloc[0]

    unit = row.get("conc_unit")
    if not pd.isna(unit) and unit != "uM":
      raise ValueError(f"unexpected concentration unit {unit!r} for aeid {aeid}")

    name = None if pd.isna(row["chnm"]) else str(row["chnm"])
    casrn = None if pd.isna(row["casn"]) else str(row["casn"]).strip()
    dtxsid = str(row["dsstox_substance_id"]).strip()

    # CASRN resolves in PubChem far more reliably than a DSSTox id, so it leads;
    # the rest are fallbacks to the same single structure.
    ids: list[tuple[ChemicalIdType, str]] = []
    if casrn:
      ids.append((ChemicalIdType.CASRN, casrn))
    ids.append((ChemicalIdType.DSSTOX, dtxsid))
    if name:
      ids.append((ChemicalIdType.NAME, name))

    exposure_hr = (
      float(meta["timepoint_hr"])
      if meta is not None and not pd.isna(meta["timepoint_hr"]) else float("nan")
    )

    for conc_uM in _tested_concs_uM(row["conc_min"], row["conc_max"], row["nconc"]):
      response = _eval_tcplfit2(
        row["modl"], conc_uM,
        row["a"], row["b"], row["p"], row["q"], row["tp"], row["ga"], row["la"],
      )
      # normalized_data_type is percent_activity with 0 == DMSO control and
      # negative == signal loss for these loss-direction endpoints, so
      # viability as a percent of control is 100 + response.
      viability = None if response is None else 100.0 + float(response)
      entries.append(Entry(
        name=name,
        ids=ids,
        log_dose_M=math.log10(conc_uM * 1e-6),
        exposure_hr=exposure_hr,
        viability_pct=viability,
      ))
  return entries


################ CLI ################

if __name__ == "__main__":
  heliste = load_pmid34404849_entries()
  invitrodb = load_invitrodb_entries()

  for label, entries in (("pmid34404849", heliste), ("invitrodb", invitrodb)):
    chemicals = {tuple(e.ids) for e in entries}
    doses = sorted({round(e.log_dose_M, 3) for e in entries})
    print(
      f"{label}: {len(entries)} entries, {len(chemicals)} chemicals, "
      f"log10(M) doses {doses}, exposure "
      f"{sorted({e.exposure_hr for e in entries})} h",
    )

  sample = invitrodb[0]
  print(f"\nexample: {sample}")
  print(f"  dose     = {sample.dose_uM:g} uM")
  print(f"  smiles   = {sample.smiles()}")
  print(f"  desalted = {desalt_smiles(sample.smiles())}")
