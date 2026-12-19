# Acid Dissociation Constants in Selected Dipolar non-Hydrogen-Bond-Donor Solvents

## General Information

This repository includes datasets containing more than 9500 pKa values determined in seven dipolar non-hydrogen-bond-donor solvents {dimethyl sulfoxide, acetonitrile, N,N-dimethylformamide, pyridine, acetone, propylene carbonate (4-methyl-1,3-dioxolan-2-one), tetrahydrofuran (oxolane)} for close to 5000 acids collected from around 800 original works. The data have been critically evaluated on the basis of defined quality criteria and depending on situation, kept as they were originally published, marked as doubtful/unreliable (around 2700 values) or corrected (around 2400 values).

The collection includes data dating back to the beginning of nonaqueous pKa measurements (the earliest article is from 1941). The initial version contains data up to 2023. The intention of the authors is to keep the data collection updated also in the future.

The data were curated in the framework of the IUPAC project 2015-020-2-500 "Critical compilation of acid pKa values in polar aprotic solvents" (<https://iupac.org/project/2015-020-2-500/>)

## Author Information

**Ivo Leito** | ivo.leito@ut.ee | <https://orcid.org/0000-0002-3000-4964>

Institute of Chemistry, University of Tartu, Estonia

**Ivari Kaljurand** | ivari.kaljurand@ut.ee | <https://orcid.org/0000-0001-6033-7842>

Institute of Chemistry, University of Tartu, Estonia

**Mare Piirsalu** | (deceased)

Institute of Chemistry, University of Tartu, Estonia

**Sofja Tshepelevitsh** | sofja.tsepelevits@ut.ee | <https://orcid.org/0000-0002-7734-9310>

Institute of Chemistry, University of Tartu, Estonia

**Jonathan Zheng** | jonathan.zheng@tuwien.ac.at | <https://orcid.org/0000-0002-4863-1325>

TU Wien, Faculty of Technical Chemistry, AT

**Martí Rosés** | marti.roses@ub.edu | <https://orcid.org/0000-0001-5303-3242>

Departament de Química Analítica, Universitat de Barcelona, Spain

**Jean-François Gal** | Jean-Francois.GAL@univ-cotedazur.fr | <https://orcid.org/0000-0002-5500-5461>

Université Côte d'Azur, CNRS, Institut de Chimie de Nice, France

## License

Copyright 2024 International Union of Pure and Applied Chemistry. This material is available for reuse under a [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) license with the following attribution: Reproduced by permission of International Union of Pure and Applied Chemistry.

## Recommended Citation

This collection is part of the following article in the IUPAC's journal Pure and Applied Chemistry together with data in the Zenodo repository:

> Ivo Leito, Ivari Kaljurand, Mare Piirsalu, Sofja Tshepelevitsh, Jonathan Wenyuan Zheng, Martí Rosés, Jean-François Gal. Acid Dissociation Constants in Selected Dipolar non-Hydrogen-Bond-Donor Solvents. Pure Appl Chem. 2025, 97, 973. <https://doi.org/10.1515/pac-2024-0276>

Regarding citing this database, there are three situations:

1. If you use values that have not been corrected in this collection:
   1. Please certainly cite the original article.
   2. If you use numerous values from this collection please cite also this collection, as above. You can decide yourself, how many values are "numerous".
2. If you use values that have been corrected in this collection:

   Please cite the original article and this collection (as above) and mention that the corrected values are from this collection.

3. If you use the whole dataset or a significant part of it, please cite the article (as above), include the link to the dataset in Zenodo (<https://doi.org/10.5281/zenodo.12608876>) and indicate the version number. You can decide yourself, how large part is a "significant part".

## Data & File Overview

### File List

- `pKa_Data_Table.xlsx` : pKa dataset.
- `pKa_Dictionary.xlsx` : dictionary of compounds present in the dataset.
- `Changelog.txt` : log of changes made in updated versions of the dataset.

Please email ivo.leito@ut.ee if any errors are discovered.

## Methodological Information

SMILES strings were obtained by translating the common names using rules-based algorithms (OPSIN, ChemAxon Molconvert) and database lookup (PubChem, CIR), and checked those against CAS number translation. If the translated SMILES agreed across 2+ methods, then we accepted the SMILES string. If there was any disagreement, or if fewer than 2 methods provided a SMILES result, then we manually checked the SMILES string for accuracy.

From the validated SMILES strings, we constructed all other digital chemical identifier information (InChI, InChIKey, etc) using the RDKit Python package.

## Quality Assurance

Quality assurance was twofold:

1. Quality of the pKa values: The data have been critically evaluated on the basis of defined quality criteria and depending on situation, kept as they were originally published, marked as doubtful/unreliable (around 2700 values) or corrected (around 2400 values). The criteria for evaluation are described in detail in the above-mentioned accompanying publication in Pure and Applied Chemistry.
2. Quality of the data collection, related to errors in handling the data. Before publication, several programmed checks were performed on the dataset:
   - comparison of sums of the original values and corrections to the final values
   - comparison of different file versions to check for accidental moves/deletions of data
   - check for match of names, CAS RN and structural identifiers

To validate the SMILES strings, which were encoded from the IUPAC names and the CAS numbers, we double-checked that each structure matched multiple translation sources (e.g., at least two of CAS SciFinder-n, PubChem, OPSIN, ChemAxon Molconvert). At the moment, we have excluded CAS numbers and structural information that are not found in publicly-available, trusted repositories of CAS numbers (i.e., PubChem, CAS Common Chemistry).

## Data-specific information

### File `pKa_Data_Table.xlsx`

The Excel file has the following Sheets:

#### pKa Data

This sheet contains the pKa data, presented in the following columns:

- `Number`: Line numbers.
- `Compound`: The names of the acids. The used names were typically those proposed by SciFinder Scholar. If the main name given in SciFinder Scholar according to the CAS RN was too long or sophisticated, then one of the alternative names was used.
- `CAS`: CAS registry number (RN), Chemical Abstracts Service registry number for the acids. The ultimate basis of identifying the compounds was the CAS RN, whenever possible.
- `Canonical_SMILES`: SMILES strings standardized according to the cheminformatics package RDKit.
- `Isomeric_SMILES`: Same as Canonical SMILES but include stereochemical information if applicable.
- `Atom-mapped_SMILES`: Variants of Canonical SMILES strings that also include numerical labels for all non-hydrogen atoms.
- `Acid_center_index`: Number of the acidity center in the atom-mapped SMILES.
- `InChI`: InChI strings. Encode chemical structures in a unique searchable format.
- `InChIKey`: Compact alternatives to InChI strings.
- `Internal_ID`: Unique ID for the compound that will not change even if other metadata is updated
- `Main`, `L1`, `L2`, `L3`: Class and subclass identifiers.
- `<solvent>_pKa`: pKa value for the acid in `<solvent>`.
- `<solvent>_Ref`: Literature source for the pKa value of the acid in `<solvent>`.
- `<solvent>_Comments`: Conditions, comments: method, temperature °C, water content, ionic strength used for pKa measurement, possibly corrections, possibly reliability/doubtfulness. In many cases not all these data are available.

There are currently 6952 rows corresponding to 5101 unique chemical species.

#### Comments

Used abbreviations, units, labels; description of data table columns; classification of compounds.

#### References

List of original works.

#### Measurement uncertainty

Estimated uncertainties by solvent and label.

#### How to cite

Citing instructions.

#### Statistics

Numbers of data points by solvent, technique and reliability; list of individual acids.

### File `pKa_Dictionary.xlsx`

This file contains chemical metadata for all compounds in the pKa_Data_Table. Each row contains information for a unique acid dissociation.

- `Compound`, `CAS`, `Canonical_SMILES`, `Isomeric_SMILES`, `Atom-mapped_SMILES`, `Acid_center_index`, `InChI`: as above.
- `InChI_(fixed-H)`: A variant of the InChI string which enables a mobile hydrogen layer. This encodes tautomeric information (which standard InChI strings by default fail to compensate for).
- `InChIKey`: as above.
- `Internal_ID`: a unique, internal descriptor that can be used to reference an entry in case its chemical metadata changes between versions.
- `Charge`: charge of the acid.
- `Neutral_Parent_CAS_Reg_No`: for charged acids, this is the CAS number corresponding to the charge 0 species (as CAS numbers for charged species are sometimes unavailable)
- `Rows_in_Data_Table`: the rows indicated in column "Number" in the pKa_Data_Table on which this species appears.
- `Image`: an image of the species and its corresponding acid center index (if applicable/determinable). Image drawn by the RDKit.

### File `Changelog.txt`

This file details the important changes between versions of the dataset.

## Acknowledgement

This research was initiated and supported by IUPAC in the framework of the project 2015-020-2-500. It was additionally funded from the EMPIR programme (project 17FUN09 "UnipHied", [www.uniphied.eu](https://www.uniphied.eu)) co-financed by the Participating States and from the European Union s Horizon 2020 research and innovation programme, by the Estonian Research Council grant (PRG690) and by the Estonian Ministry of Education and Research (TK210). This work was carried out using the instrumentation at the Estonian Center of Analytical Chemistry ([www.akki.ee](https://www.akki.ee)). JFG acknowledges the Université Côte d'Azur and CNRS for continuous support. JWZ acknowledges financial support from a Takeda Fellowship. MR acknowledges continuous support during the project by grants CTQ2014-56253-P, CTQ2017-88179-P, PID2020-115374GB-I00, PID2023-150245NB-I00 funded by MICIU/AEI/10.13039/501100011033 and by "ERDF A way of making Europe". We acknowledge ChemAxon for providing a free academic license to their molconvert software. We are deeply indebted to an outstanding chemist, who did not wish to be included among the authors or be named in Acknowledgments, for his significant contributions to this collection. We thank Prof. Glenn T. Hefter for his numerous suggestions regarding the manuscript, Dr. Leah R. McEwen for her help with data management issues and Ivika Pall for her help with finding some literature references.
